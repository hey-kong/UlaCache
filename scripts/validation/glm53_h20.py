"""Repeatable prompts, end-to-end timing, trace comparison and TP4/PD evidence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time
from urllib.request import Request, urlopen


def dataset(length, count, stagger):
    rng = random.Random(0)
    for i in range(count):
        n = length - (0, 1, 63, 65)[i % 4] if stagger else length
        if n < 1:
            raise ValueError("Staggered prompts require a longer context")
        yield dict(
            key=f"glm53-{i}-{n}",
            input_ids=[rng.randrange(1000, 20000) for _ in range(n)],
        )


def generate(url, row, count):
    payload = dict(
        input_ids=row["input_ids"],
        stream=False,
        sampling_params=dict(temperature=0, max_new_tokens=count, ignore_eos=True),
    )
    request = Request(
        url.rstrip("/") + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=86400) as response:
        body = json.load(response)
    meta = body["meta_info"]
    tokens = body["output_ids"]
    if (
        len(tokens) != count
        or meta["completion_tokens"] != count
        or meta.get("spec_num_proposed_drafts", 0)
        or meta.get("spec_num_correct_drafts", 0)
    ):
        raise RuntimeError(
            f"Unexpected output or speculative decoding for {row['key']}"
        )
    return dict(
        key=row["key"], rid=meta["id"], ids=tokens, retracts=meta["num_retractions"]
    )


def benchmark(args):
    rows = [
        json.loads(line)
        for line in args.dataset.read_text().splitlines()
        if line.strip()
    ]
    if len(rows) < args.batch:
        raise ValueError("Dataset smaller than batch")
    warmup = generate(args.url, rows[0], args.warmup) if args.warmup else None
    results = []
    with ThreadPoolExecutor(max_workers=args.batch) as pool:
        start = time.monotonic()
        for _ in range(args.rounds):
            futures = [
                pool.submit(generate, args.url, row, args.output)
                for row in rows[: args.batch]
            ]
            results.extend(f.result() for f in futures)
        elapsed = time.monotonic() - start
    total = sum(len(r["ids"]) for r in results)
    return dict(
        warmup_tokens=args.warmup,
        warmup_result=warmup,
        elapsed_seconds=elapsed,
        output_tokens=total,
        output_tokens_per_second=total / elapsed,
        batch=args.batch,
        rounds=args.rounds,
        retracts=sum(r["retracts"] for r in results),
        boundary="After warmup, before first POST through last response including prefill",
        inputs=rows[: args.batch],
        results=results,
    )


def churn(url, rows):
    """Exercise client disconnect, short completions, draining and reuse on a live endpoint."""
    if len(rows) < 3:
        raise ValueError("Use at least three prompts for churn")

    def disconnect():
        post = Request(
            url.rstrip("/") + "/generate",
            data=json.dumps(
                dict(
                    input_ids=rows[0]["input_ids"],
                    stream=True,
                    sampling_params=dict(
                        temperature=0, max_new_tokens=128, ignore_eos=True
                    ),
                )
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(post, timeout=3600) as stream:
            for line in stream:
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    if json.loads(line[6:]).get("output_ids"):
                        return True
        raise RuntimeError("No streaming token before disconnect")

    with ThreadPoolExecutor(max_workers=3) as pool:
        closing = pool.submit(disconnect)
        short = pool.submit(generate, url, rows[1], 1)
        regular = pool.submit(generate, url, rows[2], 65)
        closed = closing.result()
        short.result()
        first = regular.result()
    for row in rows[:3]:
        generate(url, row, 3)
    again = generate(url, rows[2], 65)
    if first["ids"] != again["ids"]:
        raise ValueError("Greedy IDs changed after request reuse")
    return dict(
        client_disconnected=closed,
        reentry_ids=again["ids"],
        server_retirement_requires_transport_logs=True,
    )


def compare(reference, candidate, *, atol, rtol, graph=True, prefill=None):
    """Use one fresh, single-request run per directory, with no warmup."""
    import torch

    def read(path, sender=None):
        report = json.loads((path / "result.json").read_text())
        if len(report["results"]) != 1 or report["warmup_tokens"] or report["retracts"]:
            raise ValueError(
                "Compare one diagnostic request without warmup or retraction"
            )
        ids = report["results"][0]["ids"]
        prefix = report["inputs"][0]["input_ids"]
        traces = {}
        files = sorted((path / "trace").glob("step*.pt"))
        if sender is not None:
            files += sorted((sender / "trace").glob("step*.pt"))
        for file in files:
            step = torch.load(file, map_location="cpu", weights_only=True)
            i = step["length"] - len(prefix)
            if i >= 0:
                if sender is not None and (file.parent.parent == sender) != (i == 0):
                    raise ValueError(
                        "PD trace must contain P first logits followed by D decode steps"
                    )
                if i in traces:
                    raise ValueError(f"Duplicate decode step {i}")
                traces[i] = step
        if set(traces) != set(range(len(ids))) or len(ids) < 2:
            raise ValueError("Expected full first-step and continuous Decode logits")
        return prefix, ids, traces

    prefix, ids, left = read(reference)
    other_prefix, other_ids, right = read(candidate, prefill)
    if prefix != other_prefix or len(ids) != len(other_ids):
        raise ValueError("Different input IDs or output budgets")
    worst = 0.0
    for i, token in enumerate(ids):
        a, b = left[i], right[i]
        x, y = a["logits"], b["logits"]
        if (
            x.shape != y.shape
            or not torch.isfinite(x).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError(f"Non-finite or incompatible logits at step {i}")
        delta = (x - y).abs().max().item()
        worst = max(worst, delta)
        if token != other_ids[i] or not torch.allclose(x, y, atol=atol, rtol=rtol):
            raise ValueError(
                f"First mismatch at step {i} after {len(prefix) + i} common tokens, "
                f"IDs {token}/{other_ids[i]}, max_abs={delta}"
            )
        if i:
            if graph and not b["graph"]:
                raise ValueError(f"Missing Decode graph replay at step {i}")
            if a["topk"] is None or b["topk"] is None:
                raise ValueError(f"Missing logical TopK at step {i}")
            if not torch.equal(a["topk"].sort().values, b["topk"].sort().values):
                raise ValueError(f"Different logical TopK sets at step {i}")
    return dict(
        steps=len(ids),
        logical_topk_steps=len(ids) - 1,
        max_abs=worst,
        atol=atol,
        rtol=rtol,
    )


def pd_publications(path, *, require_recompute=False):
    """Group by original client room, checking fresh wire rooms across TP."""
    wire_rooms = {}
    rooms = {}
    for rank in range(4):
        attempts = {}
        for line in (
            (path / "pd" / f"receive.rank{rank}.jsonl").read_text().splitlines()
        ):
            item = json.loads(line)
            room = item["room"]
            attempt = item.get("retraction_count", 0)
            records = item["received_records"]
            last, previous = attempts.get(room, (-1, 0))
            if (
                type(room) is not int
                or room <= 0
                or item["rank"] != rank
                or item["owners"] != 4
                or item["draft"]
                or not item["published_before_commit"]
                or item["source"] != "mooncake_owner_window"
                or type(attempt) is not int
                or attempt != last + 1
                or item.get("rebootstrap", False) is not (attempt > 0)
                or records <= 0
                or records < previous
            ):
                raise ValueError("Unexpected PD publication or retraction order")
            attempts[room] = attempt, records
            key = str(room) if not attempt else f"{room}/recompute/{attempt}"
            if "wire_room" in item:
                wire = item["wire_room"]
                if (
                    type(wire) is not int
                    or wire <= 0
                    or (wire == room) != (attempt == 0)
                    or wire_rooms.setdefault(wire, key) != key
                ):
                    raise ValueError("Invalid or reused TP4 transfer room")
                key += f"/wire/{wire}"
            rooms.setdefault(key, {})[rank] = records
    if not rooms or any(
        len(r) != 4 or len(set(r.values())) != 1 for r in rooms.values()
    ):
        raise ValueError(
            "Expected matching completed Mooncake rooms on all four Decode ranks"
        )
    if require_recompute and not any("/recompute/" in key for key in rooms):
        raise ValueError("No four-rank recompute publication observed")
    return rooms


def evidence(path, *, pd, require_recompute=False):
    if require_recompute and not pd:
        raise ValueError("--require-recompute requires --pd")
    ranks = []
    for rank in range(4):
        audit = path / "audit"
        worker = json.loads((audit / f"worker.rank{rank}.json").read_text())
        target = json.loads((audit / f"target.rank{rank}.json").read_text())
        replay = json.loads((audit / f"replay.rank{rank}.json").read_text())
        index = target["index_distribution"]
        kv = target["record_distribution"]
        if (
            any(r["rank"] != rank for r in (worker, target, replay))
            or worker["attention_ranks"] != list(range(4))
            or worker["moe_tp"] != 4
            or worker["algorithm"] is not None
            or worker["decode"] != "flashmla_kv"
            or index["mode"] != "owner_sharded"
            or kv["kind"] != "owner_striped_records"
            or any(
                item["owner_rank"] != rank or item["owner_count"] != 4
                for item in (index, kv)
            )
            or not kv["cpu_cold_record_capacity_per_owner"]
            or kv["allocator_records_per_page"] != 256
        ):
            raise ValueError(f"Unexpected TP4 execution or placement on rank {rank}")
        ranks.append(
            dict(
                worker=worker,
                index=index,
                kv=kv,
                replay=replay,
                model_bytes=target["model_storage_bytes"],
            )
        )
    if len({r["worker"]["revision"] for r in ranks}) != 1:
        raise ValueError("Workers disagree about checkpoint revision")
    rooms = pd_publications(path, require_recompute=require_recompute) if pd else {}
    return dict(ranks=ranks, published_rooms=rooms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    data = actions.add_parser("dataset")
    data.add_argument("--input", type=int, default=4096)
    data.add_argument("--count", type=int, default=4)
    data.add_argument("--stagger", action="store_true")
    bench = actions.add_parser("bench")
    bench.add_argument("--dataset", type=Path, required=True)
    bench.add_argument("--url", default="http://127.0.0.1:30000")
    bench.add_argument("--output", type=int, default=128)
    bench.add_argument("--batch", type=int, default=1)
    bench.add_argument("--rounds", type=int, default=1)
    bench.add_argument("--warmup", type=int, default=16)
    stress = actions.add_parser("churn")
    stress.add_argument("--dataset", type=Path, required=True)
    stress.add_argument("--url", default="http://127.0.0.1:30000")
    check = actions.add_parser("compare")
    check.add_argument("--prefill", type=Path)
    check.add_argument("reference", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("--atol", type=float, default=0)
    check.add_argument("--rtol", type=float, default=0)
    check.add_argument("--eager", action="store_true")
    audit = actions.add_parser("evidence")
    audit.add_argument("path", type=Path)
    audit.add_argument("--pd", action="store_true")
    audit.add_argument("--require-recompute", action="store_true")
    args = parser.parse_args()
    if args.action == "dataset":
        for row in dataset(args.input, args.count, args.stagger):
            print(json.dumps(row))
        return
    if args.action == "bench":
        if min(args.rounds, args.output, args.batch) < 1 or args.warmup < 0:
            parser.error("Bad workload size")
        report = benchmark(args)
    elif args.action == "churn":
        report = churn(
            args.url,
            [
                json.loads(line)
                for line in args.dataset.read_text().splitlines()
                if line.strip()
            ],
        )
    elif args.action == "compare":
        report = compare(
            args.reference,
            args.candidate,
            atol=args.atol,
            rtol=args.rtol,
            graph=not args.eager,
            prefill=args.prefill,
        )
    else:
        report = evidence(
            args.path, pd=args.pd, require_recompute=args.require_recompute
        )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
