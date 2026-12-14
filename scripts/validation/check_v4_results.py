"""Check greedy IDs and optional per-transfer receipts from a clean PD run."""

import argparse
import json
from pathlib import Path


def compare(reference, candidate):
    for key in ("inputs", "batch", "rounds", "warmup_tokens", "output_tokens"):
        if reference[key] != candidate[key]:
            raise ValueError(f"Workload mismatch in {key}")
    for a, b in zip(reference["results"], candidate["results"], strict=True):
        if a["key"] != b["key"]:
            raise ValueError("Prompt order mismatch")
        for step, (expected, actual) in enumerate(zip(a["ids"], b["ids"], strict=True)):
            if expected != actual:
                raise ValueError(
                    f"{a['key']} diverged at output {step}, expected {expected}, got {actual}"
                )


def _requests(report):
    rows, results = report["inputs"], report["results"]
    if (
        not rows
        or len(rows) != report["batch"]
        or len(results) != len(rows) * report["rounds"]
    ):
        raise ValueError("Unexpected benchmark request count")
    if report["warmup_tokens"]:
        warmup = report.get("warmup_result")
        if not warmup or len(warmup["ids"]) != report["warmup_tokens"]:
            raise ValueError("Missing or inconsistent warmup result")
        yield rows[0], warmup, False
    for i, result in enumerate(results):
        yield rows[i % len(rows)], result, True


def publications(directory, report, required):
    transfers = {}
    for rank in range(4):
        path = directory / f"c4-rank-{rank}.jsonl"
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if type(item["room"]) is not int or type(item["layers"]) is not int:
                raise ValueError("Invalid C4 room or layer count")
            key = item["room"], item["generation"]
            group = transfers.setdefault(key, {})
            if item["rank"] != rank or rank in group or item["layers"] < 1:
                raise ValueError("Duplicate or misrouted C4 owner publication")
            rid, attempt = item.get("rid"), item.get("retraction_count")
            if (
                not isinstance(rid, str)
                or not rid
                or type(attempt) is not int
                or attempt < 0
                or item["rebootstrap"] is not (attempt > 0)
            ):
                raise ValueError(f"Invalid C4 request identity or retraction for {key}")
            tokens = item["tokens"]
            if type(tokens) is not int or tokens <= 0:
                raise ValueError(f"Invalid C4 prefix length for {key}")
            expected = len(range(rank, tokens // 4, 4))
            if item["rows_per_layer"] != expected:
                raise ValueError(f"Wrong C4 stripe size on rank {rank}")
            group[rank] = rid, attempt, tokens, item["layers"]

    # Transport rooms change on every replay. Match the original Decode request
    # and its SGLang retraction counter, independently of completion order.
    prefixes = {}
    for key, group in transfers.items():
        if len(group) != 4 or len(set(group.values())) != 1:
            raise ValueError(f"Inconsistent TP4 publication for {key}")
        rid, attempt, tokens, layers = group[0]
        if (rid, attempt) in prefixes:
            raise ValueError(f"Duplicate C4 publication for {rid} attempt {attempt}")
        prefixes[rid, attempt] = tokens, layers, key[0]

    measured = replays = 0
    seen = set()
    for row, result, timed in _requests(report):
        rid, count = result.get("rid"), result.get("retracts")
        if (
            not isinstance(rid, str)
            or not rid
            or rid in seen
            or type(count) is not int
            or count < 0
            or row["key"] != result["key"]
            or not result["ids"]
        ):
            raise ValueError(f"Invalid request identity or retraction count for {rid}")
        seen.add(rid)
        prompt = len(row["input_ids"])
        initial = prefixes.pop((rid, 0), None)
        if initial is None or initial[0] != prompt:
            raise ValueError(f"Missing or incorrect initial C4 publication for {rid}")
        # The boundary token is held out for Decode replay.
        previous, layers, room = initial
        rooms = {room}
        for attempt in range(1, count + 1):
            replay = prefixes.pop((rid, attempt), None)
            if replay is None:
                raise ValueError(f"Missing C4 rebootstrap for {rid} attempt {attempt}")
            tokens, replay_layers, room = replay
            if replay_layers != layers:
                raise ValueError(f"Changed C4 layer count for {rid} attempt {attempt}")
            if room in rooms:
                raise ValueError(f"Reused C4 room for {rid} attempt {attempt}")
            rooms.add(room)
            if not previous <= tokens < prompt + len(result["ids"]):
                raise ValueError(
                    f"Invalid C4 prefix length for {rid} attempt {attempt}"
                )
            previous = tokens
        replays += count
        if timed:
            measured += count
    if prefixes:
        raise ValueError(f"Unexpected C4 publication for {next(iter(prefixes))}")
    if measured != report["retracts"]:
        raise ValueError("Inconsistent benchmark retraction total")
    if required and not measured:
        raise ValueError("Missing rebootstrap evidence for timed requests")
    return dict(transfers=len(transfers), replays=replays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--pd-audit", type=Path)
    parser.add_argument("--require-recompute", action="store_true")
    args = parser.parse_args()
    if args.require_recompute and not args.pd_audit:
        parser.error("--require-recompute requires --pd-audit")
    report = json.loads(args.candidate.read_text())
    compare(json.loads(args.reference.read_text()), report)
    result = {"matched_output_tokens": report["output_tokens"]}
    if args.pd_audit:
        result.update(publications(args.pd_audit, report, args.require_recompute))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
