"""Prepare fixed-length ShareGPT prompts and run the paper streaming client on TP4."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import runpy
import time
import uuid

ONLINE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "7_1_online/run.py"))


def prompts(data, tokenizer, length, count, seed):
    """Shuffle once, concatenate complete conversations and slice without reuse."""
    random.Random(seed).shuffle(data)
    tokens = []
    produced = 0
    for row in data:
        turns = row.get("conversations", row.get("conversation", []))
        if len(turns) < 2:
            continue
        text = "\n".join(turn["value"] for turn in turns) + "\n\n"
        tokens.extend(tokenizer.encode(text, add_special_tokens=False))
        while len(tokens) >= length:
            yield dict(key=f"sharegpt-{produced}", input_ids=tokens[:length])
            produced += 1
            if produced == count:
                return
            tokens = tokens[length:]
    raise ValueError(f"Only {produced} complete prompts available, need {count}")


async def run(args, session, rows):
    plan = dict(
        url=args.url,
        attention_tp=4,
        attention_dp=1,
        spec_on=False,
        stream_output_mode=args.stream_output_mode,
    )
    run_id = uuid.uuid4().hex
    slots = asyncio.Semaphore(args.concurrency)

    async def one(index, row, budget):
        # SGLang aborts by prefix. Terminate the index so 1 cannot match 10.
        rid = f"{run_id}-{index}-"
        async with slots:
            result = await ONLINE["generate"](
                session,
                plan,
                row["input_ids"],
                budget,
                rid,
                None,
                0,
                args.report.parent / f"failure-{rid}.json",
            )
        meta = result.pop("meta_info")
        if any(
            meta.get(field)
            for field in (
                "spec_verify_ct",
                "spec_num_correct_drafts",
                "spec_num_proposed_drafts",
            )
        ):
            raise ValueError(f"Unexpected speculative decoding for {rid}")
        if "num_retractions" not in meta:
            raise ValueError(f"Missing server retraction count for {rid}")
        ids = result.pop("output_ids")
        result.pop("observations")
        return dict(
            key=row["key"],
            rid=rid,
            input_tokens=meta["prompt_tokens"],
            output_tokens=len(ids),
            output_sha256=ONLINE["token_sha"](ids),
            num_retractions=meta["num_retractions"],
            cached_prefix_tokens=meta.get("cached_tokens", 0),
            **result,
        )

    if args.warmup:
        await one("warmup", rows[0], args.warmup)
    start = time.perf_counter()
    records = await asyncio.gather(
        *(one(i, row, args.output) for i, row in enumerate(rows))
    )
    elapsed = time.perf_counter() - start
    report = ONLINE["summarize"](records, elapsed)
    # PD cached_tokens includes prefill handoff and is not a C4 hit counter.
    report["ttft_p90_seconds"] = ONLINE["percentile"](
        [r["ttft_seconds"] for r in records], 0.90
    )
    report.pop("prefix_cache")
    report.pop("acceptance")
    return dict(
        **report,
        concurrency=args.concurrency,
        warmup_tokens=args.warmup,
        input_length=args.input,
        output_length=args.output,
        retracts=sum(r["num_retractions"] for r in records),
        stream_output_mode=args.stream_output_mode,
        results=records,
    )


async def benchmark(args):
    import aiohttp

    raw = args.dataset.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != args.count or len({r["key"] for r in rows}) != args.count:
        raise ValueError(
            "Expected one unique key per request and exactly --count prompts"
        )
    for row in rows:
        ids = row["input_ids"]
        if len(ids) != args.input or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("Invalid token IDs or wrong input length")
    # aiohttp's default limit of 100 would silently throttle a 256-client run.
    connector = aiohttp.TCPConnector(limit=args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        report = await run(args, session, rows)
    report["dataset_sha256"] = ONLINE["sha"](raw)
    ONLINE["save"](args.report, report)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    dataset = modes.add_parser("dataset")
    dataset.add_argument("--sharegpt", type=Path, required=True)
    dataset.add_argument("--model-path", default=os.environ.get("MODEL_PATH"))
    dataset.add_argument("--seed", type=int, default=0)
    bench = modes.add_parser("bench")
    for sub in (dataset, bench):
        sub.add_argument("--dataset", type=Path, required=True)
        sub.add_argument("--input", type=int, default=32768)
        sub.add_argument("--count", type=int, default=256)
    bench.add_argument("--output", type=int, default=8192)
    bench.add_argument("--concurrency", type=int, default=256)
    bench.add_argument(
        "--warmup", type=int, default=16, help="Tokens in one untimed warmup, 0 skips"
    )
    bench.add_argument("--timeout", type=int, default=86400)
    bench.add_argument("--url", default="http://127.0.0.1:30000")
    bench.add_argument("--report", type=Path, required=True)
    bench.add_argument(
        "--stream-output-mode",
        choices=("incremental", "cumulative"),
        default="incremental",
    )
    args = parser.parse_args()
    if min(args.input, args.count) < 1:
        parser.error("Use positive input length and request count")
    if args.mode == "dataset":
        if not args.model_path:
            parser.error("Set MODEL_PATH or --model-path for the checkpoint tokenizer")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        data = json.loads(args.sharegpt.read_bytes())
        with args.dataset.open("x") as out:
            for row in prompts(data, tokenizer, args.input, args.count, args.seed):
                print(json.dumps(row, separators=(",", ":")), file=out)
    else:
        if min(args.output, args.concurrency, args.timeout) < 1 or args.warmup < 0:
            parser.error(
                "Use positive output, concurrency and timeout and nonnegative warmup"
            )
        if args.report.exists() or args.report.resolve() == args.dataset.resolve():
            parser.error("Choose a fresh report path")
        asyncio.run(benchmark(args))


if __name__ == "__main__":
    main()
