"""Check greedy IDs and optional per-transfer receipts from a clean PD run."""

import argparse
from collections import Counter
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


def publications(directory, report, required):
    transfers = {}
    for rank in range(4):
        path = directory / f"c4-rank-{rank}.jsonl"
        for line in path.read_text().splitlines():
            item = json.loads(line)
            key = item["room"], item["generation"]
            group = transfers.setdefault(key, {})
            if item["rank"] != rank or rank in group or item["layers"] < 1:
                raise ValueError("Duplicate or misrouted C4 owner publication")
            expected = len(range(rank, item["tokens"] // 4, 4))
            if item["rows_per_layer"] != expected:
                raise ValueError(f"Wrong C4 stripe size on rank {rank}")
            group[rank] = item["tokens"], item["layers"], item["rebootstrap"]
    counts = Counter()
    replays = 0
    for key, group in transfers.items():
        if len(group) != 4 or len(set(group.values())) != 1:
            raise ValueError(f"Inconsistent TP4 publication for {key}")
        tokens, _, replay = group[0]
        if replay:
            replays += 1
        else:
            counts[tokens] += 1
    expected = Counter()
    for row in report["inputs"]:
        expected[len(row["input_ids"])] += report["rounds"]
    if report["warmup_tokens"]:
        expected[len(report["inputs"][0]["input_ids"])] += 1
    if counts != expected:
        raise ValueError(f"Expected prompt lengths {expected}, found {counts}")
    if required and not replays:
        raise ValueError("Missing rebootstrap evidence")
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
