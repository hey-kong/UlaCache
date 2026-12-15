# TP4 Mooncake scheduler overlap comparison

Run from the UlaCache root, including in the integrated checkout. Install the
[pinned stack](glm53-w4a8-h20.md#install-and-identify-the-model) with CUDA verification, the
matching Mooncake transport and SGLang Router. Record the snapshot SHA,
driver, CUDA version and NIC topology. Use eight H100 80 GB GPUs for
[DeepSeek-V4-Flash-0731](v4-paged-tp4.md) or eight H20 141 GB GPUs for
[GLM-5.3-W4A8](glm53-w4a8-h20.md). Hardware validation is pending.

## Start each trial

Use the following Bash setup in each terminal. Set MODEL to v4 or glm,
MODE to off or on, and CASE to smoke, retract or paper. Use separate fresh
directories and restart both servers and the router for every trial. Replace
the paths and NIC with the actual local values. For a flat GLM export also
export MODEL_REVISION with the original 40-digit checkpoint commit.

```bash
export MODEL=v4 MODE=off CASE=paper
export IB_DEVICE=mlx5_0 SHAREGPT=/data/ShareGPT.json
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=7200
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=21600
unset SGLANG_TEST_RETRACT SGLANG_TEST_RETRACT_INTERVAL SGLANG_LOG_DECODE_GRAPH_KEY
export RUN="$PWD/runs/$MODEL-$CASE-$MODE"
mkdir -p "$RUN"
work=(--input 32768 --output 8192 --max-running-requests 256)
if [[ $CASE != paper ]]; then
  work=(--input 4096 --output 128 --max-running-requests 4)
  export SGLANG_LOG_DECODE_GRAPH_KEY=1
fi
if [[ $MODEL == glm ]]; then
  export MODEL_PATH=/models/GLM-5.3-W4A8
  launch=(python scripts/h20_tp4.py)
  flags=(--run "$RUN" --router-port 30000 --chunk 2048 --mem-fraction-static 0.90 --cpu-slots 65536)
  if [[ $CASE == paper ]]; then
    flags+=(--receive-records 65536 --min-prompt-tokens 32768)
  else
    flags+=(--min-prompt-tokens 1)
  fi
else
  export MODEL_PATH=/models/DeepSeek-V4-Flash-0731
  launch=(python scripts/v4_tp4.py)
  flags=(--port 30000 --chunk 4096 --context-length 131072 --mem-fraction-static 0.85)
  if [[ $CASE != paper ]]; then
    export ULACACHE_C4_AUDIT_DIR="$RUN/pd-audit"
  fi
fi
flags+=("${work[@]}" --host 127.0.0.1 --p-port 31000 --d-port 32000 --bootstrap 8998 --ib "$IB_DEVICE")
if [[ $MODE == off ]]; then
  flags+=(--disable-overlap-schedule)
fi
```

Run one command per terminal. Start the memory sampler before P and D, then
start the router when the servers are ready. Append `--dry-run` to inspect
either launch. Stop the sampler after the services have become idle.

```bash
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits --loop-ms=200 > "$RUN/hbm.csv"
```

```bash
"${launch[@]}" prefill --gpus 0,1,2,3 "${flags[@]}" 2>&1 | tee "$RUN/p.log"
```

```bash
if [[ $CASE == retract ]]; then
  export SGLANG_TEST_RETRACT=1 SGLANG_TEST_RETRACT_INTERVAL=20
fi
"${launch[@]}" receiver --gpus 4,5,6,7 "${flags[@]}" 2>&1 | tee "$RUN/d.log"
```

```bash
"${launch[@]}" router "${flags[@]}" --request-timeout-secs 86400
```

Expect four P and four D workers. Both use ordinary TP4 and attention TP4,
with other parallel dimensions at one, no radix cache, speculative decoding
or two-batch overlap. P runs eager. D uses full graphs with a maximum
batch of 256 for the paper run. Check the resolved worker logs before
accepting a result. Reject a silently reduced limit, a graph fallback or an
unexpected scheduling mode. A scheduling cap of 256 allows queuing when
the physical pools fill. Keep budgets and automatic placement identical
between OFF and ON. Do not tune one arm independently.

## Correctness first

Run smoke OFF, then smoke ON, then retract ON. The small workload exercises
nonuniform lengths, repeated batches, page boundaries and graph padding.
In each client terminal use the same setup as the servers.

```bash
python scripts/validation/glm53_h20.py dataset --input 4096 --count 4 --stagger > "$RUN/small.jsonl"
python scripts/validation/glm53_h20.py bench --dataset "$RUN/small.jsonl" \
  --url http://127.0.0.1:30000 --batch 4 --rounds 2 --output 128 --warmup 0 > "$RUN/small.json"
ref="runs/$MODEL-smoke-off/small.json"
extra=()
if [[ $CASE == retract ]]; then
  extra+=(--require-recompute)
fi
if [[ $MODEL == glm ]]; then
  python scripts/validation/check_v4_results.py "$ref" "$RUN/small.json"
  python scripts/validation/glm53_h20.py evidence "$RUN/receiver" --pd "${extra[@]}"
else
  python scripts/validation/check_v4_results.py "$ref" "$RUN/small.json" --pd-audit "$RUN/pd-audit" "${extra[@]}"
fi
```

Check all four receipts, graph replay logs and the retraction count before
sending any more traffic. On the smoke deployments exercise disconnect,
early finish, staggered arrival and slot reuse after saving the receipts.

```bash
python scripts/validation/glm53_h20.py churn --dataset "$RUN/small.jsonl" --url http://127.0.0.1:30000
```

## Paired streaming runs

Switch to CASE=paper. Generate one input file per model using its own
tokenizer and reuse it unchanged. Start a clean deployment for each mode.
The client uses greedy generation, ignores EOS, checks server token counts
and excludes one 16-token warmup request from the clock. The measured
interval spans dispatch of the first timed request to the last response.

```bash
python scripts/validation/v4_sharegpt.py dataset --model-path "$MODEL_PATH" --sharegpt "$SHAREGPT" \
  --seed 0 --input 32768 --count 256 --dataset "$MODEL.jsonl"
```

```bash
python scripts/validation/v4_sharegpt.py bench --dataset "$MODEL.jsonl" --url http://127.0.0.1:30000 \
  --input 32768 --output 8192 --count 256 --concurrency 256 --warmup 16 --report "$RUN/report.json"
grep 'UlaCache PD ' "$RUN"/{p,d}.log
awk -F',[ ]*' '$3 > peak[$2] {peak[$2]=$3} END {for (gpu in peak) print gpu, peak[gpu], "MiB"}' "$RUN/hbm.csv" | sort -n
```

After both modes finish, compare per-request token hashes before timing.
Report end-to-end output tokens/s and latency in seconds. A response
delivered in one read cannot provide TPOT. Inspect missing samples before
drawing latency conclusions.

```bash
python - "$MODEL" <<'PY'
import json, sys
from pathlib import Path
def read(mode):
    return json.loads(Path(f"runs/{sys.argv[1]}-paper-{mode}/report.json").read_text())
off, on = map(read, ("off", "on"))
assert off["dataset_sha256"] == on["dataset_sha256"]
for mode, report in (("OFF", off), ("ON", on)):
    assert report["requests"] == report["concurrency"] == len(report["results"]) == 256
    assert report["output_tokens"] == 2097152 and report["warmup_tokens"] == 16
    assert all(r["input_tokens"] == 32768 and r["output_tokens"] == 8192 for r in report["results"])
    for field in ("output_tokens_per_second", "ttft_mean_seconds", "ttft_p90_seconds",
                  "tpot_mean_seconds", "tpot_valid_requests", "retracts"):
        print(mode, field, report[field])
def hashes(report):
    return [(r["key"], r["output_sha256"]) for r in report["results"]]
assert hashes(off) == hashes(on)
print("throughput change (%)", 100 * (on["output_tokens_per_second"] / off["output_tokens_per_second"] - 1))
PY
```

Archive the final idle counters for each TP rank. Record D peak_running
(peak scheduled batch), graph_steps and eager_steps alongside the resolved
enable_overlap and graph cap. The counters and allocator peaks cover the
worker lifetime including warmup. The sampled HBM peak includes non-PyTorch
allocations but may miss short peaks. GPU indices 0–3 map to P ranks 0–3,
and 4–7 to D ranks 0–3. Investigate mismatches, failed requests, stalls or
regressions before using a result.

## Synchronization boundaries

The two owner pools select SGLang's POST_REPLAY shared-read event for PD
Decode. The schedule stream waits on that event before subsequent writes.
Eager fallback uses the existing forward-stream wait. The next forward
waits for scheduled work. CPU scheduling can proceed while the GPU runs.
The fence covers replay reads of shared workspace and owner metadata,
including the extra step allowed by overlap. It does not retire IPC readers
or remote writes. V4 keeps distributed reader retirement and local C4
publication events. GLM joins prefetch, drains owner readers and publishes
both Index planes and scaled656 KV before commit. Cancellation retains
pages through TP readiness and remote drain acknowledgements. A retried
transfer has a fresh TP-wide room. No second pool or graph workspace is
required. Compare GPU traces in separate diagnostic runs if the post-replay
wait creates bubbles.
