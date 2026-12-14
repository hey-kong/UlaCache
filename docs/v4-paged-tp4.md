# DeepSeek-V4-Flash paged TP4 and Mooncake PD

Experimental integration for `DeepSeek-V4-Flash-0731` on patched SGLang
v0.5.22 (`baa9befa381511cd4d56f83980951e5a45fffc6d`). CPU tests exercise
the page mapping and queue protocol. GPU kernel execution, model correctness,
real Mooncake RDMA and throughput still require hardware validation. Use the
same checkpoint revision, backend, GPU type and flags across all comparisons.

## Run on eight H100s

Follow the [repository installation instructions](../README.md) with a
compatible CUDA environment. Install the matching SGLang Router and Mooncake
transfer engine for PD. Run these commands from the UlaCache root. With the
integrated morphsparse branch this is the `UlaCache/` subdirectory. Point
`MODEL_PATH` at one local snapshot on every worker.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731
export IB_DEVICE=mlx5_0  # replace with local HCA(s)
python scripts/validation/check_v4_cli.py
python scripts/v4_tp4.py receiver --dry-run
python scripts/validation/glm53_h20.py dataset --input 4096 --count 4 --stagger > prompts.jsonl
```

For the performance run, use separate shells with these exports. Wait for the
two servers and router to be ready before starting the client. Ports default
to 31000 (P), 32000 (D), 8998 (bootstrap) and 30000 (router). Override
`--host`, `--p-port`, `--d-port`, `--bootstrap`, `--port` and `--ib` consistently.
The default client URL is http://127.0.0.1:30000. Pass `--url` to bench if needed.

```bash
python scripts/v4_tp4.py prefill --gpus 0,1,2,3 --max-running-requests 16
python scripts/v4_tp4.py receiver --gpus 4,5,6,7 --max-running-requests 16
python scripts/v4_tp4.py router

python scripts/validation/glm53_h20.py dataset --input 32768 --count 256 > load.jsonl
python scripts/validation/glm53_h20.py bench --dataset load.jsonl --batch 256 --rounds 1 --output 8192 --warmup 16 > load.json
```

The one warmup request generates 16 tokens outside the timed interval.
The client then submits 256 concurrent requests, with 2,097,152 expected
output tokens in total. Requests can queue. Start at 16 active requests per
server as an unmeasured trial. Sweep 8, 16, 32 and 64, restarting the services
and holding the workload fixed. Retain the fastest stable setting with
correct IDs, sufficient HBM and host headroom, successful graph replay,
no failed requests and acceptable retractions. Record actual tokens, elapsed
time, retractions, queue and running counts, GPU high-water marks and both
capacity log lines per D rank. Do not infer steady-state decode TPS from
the end-to-end timing.

## Correctness and recovery

The dataset, bench and churn subcommands of the existing HTTP client accept
arbitrary token IDs. Its GLM-specific tracing and offline KV snapshots are
unused here. The staggered workload crosses C4 and full-page boundaries.

Start each standalone role separately on GPUs 0–3, stopping the first server
after recording the reference. Wait for readiness before running the client.
Use `--eager` for the reference, then repeat the paged and PD checks with
and without `--eager` on Decode. For the graph run set
`SGLANG_LOG_DECODE_GRAPH_KEY=1` on D to check replay sizes, padding and
shrinking batches. Use fresh audit directories on each restart.

```bash
python scripts/v4_tp4.py plain --gpus 0,1,2,3 --eager
# In another shell
python scripts/validation/glm53_h20.py bench --dataset prompts.jsonl --batch 4 --output 128 > plain.json

python scripts/v4_tp4.py serve --gpus 0,1,2,3
# In another shell
python scripts/validation/glm53_h20.py bench --dataset prompts.jsonl --batch 4 --output 128 > paged.json
python scripts/validation/check_v4_results.py plain.json paged.json
```

For real PD use eight GPUs on one host. Stop standalone servers first. Start
each command in a separate shell with the same `MODEL_PATH` and matching network
configuration. Set `IB_DEVICE` or pass `--ib` for local HCAs. Adjust
`--host`, `--port`, `--p-port`, `--d-port` and `--bootstrap` consistently.
Use a fresh audit directory and send only the one benchmark to this deployment
until checking its receipts.

```bash
python scripts/v4_tp4.py prefill --gpus 0,1,2,3
ULACACHE_C4_AUDIT_DIR="$PWD/pd-audit" python scripts/v4_tp4.py receiver --gpus 4,5,6,7
python scripts/v4_tp4.py router

# Client
python scripts/validation/glm53_h20.py bench --dataset prompts.jsonl --batch 4 --output 128 > pd.json
python scripts/validation/check_v4_results.py plain.json pd.json --pd-audit pd-audit
python scripts/validation/glm53_h20.py churn --dataset prompts.jsonl
```

Repeat the PD test with a fresh D and router, a new directory and forced
retraction. Keep multiple requests running. Verify both the committed token
stream and four-owner publications for each replay.

```bash
SGLANG_TEST_RETRACT=1 SGLANG_TEST_RETRACT_INTERVAL=20 ULACACHE_C4_AUDIT_DIR="$PWD/replay-audit" python scripts/v4_tp4.py receiver
# Restart the router and run the client
python scripts/validation/glm53_h20.py bench --dataset prompts.jsonl --batch 4 --output 128 > replay.json
python scripts/validation/check_v4_results.py plain.json replay.json --pd-audit replay-audit --require-recompute
```

The checker rejects missing, duplicate and inconsistent owner receipts and
reports the first differing greedy token. A receipt records completed local
publication. Keep the P, D and router logs and Mooncake counters to corroborate
transport. For timing, unset audit and forced-retract variables on every role.
Use the same warmup, prompt file, output count, batch and rounds across runs.
The client measures actual output tokens divided by wall time from the first
post-warmup request through the last response, including prefill and routing.
This is end-to-end throughput. Report standalone and PD separately.

## Scope and capacity

* All servers use ordinary attention TP4, DP/CP/DCP/PP/EP 1, no draft,
  Marlin MoE, FlashMLA, BF16 sparse prefill and native V4 FP8 pages of 256
  full tokens. C4 Top-k must match the checkpoint (512). Radix reuse,
  overlap scheduling and prefill graphs are disabled. D and standalone servers
  use full decode graphs by default. `--eager` disables them.
* Defaults are `--mem-fraction-static 0.85 --context-length 131072
  --chunked-prefill-size 4096 --input 32768 --output 8192`. The last two
  check that the intended workload fits with six slots for length checks
  and recomputation. Set the actual client lengths separately.
  `--max-running-requests` controls the server limit. Graph batches round up
  to a multiple of four. The resolved batch sizes determine owner exports,
  remaps, residency and gather space. Independent C4 layers share a gather
  workspace after the last reader retires.
* `--dry-run` prints the launch command. Capacity preflight runs on the
  workers after weights load and before KV allocation. It takes the minimum
  post-weight SGLang budget across four ranks and the minimum of host and
  cgroup availability less the host reserve, shared across four D ranks.
  `--hbm-budget-gib` (per rank) and `--host-budget-gib` (all four pinned
  pools including ingress) can lower these limits. Check locked-memory
  limits and leave space for P, the router and other host processes.
* The planner accounts for native Index, C128, SWA and compressor state,
  C4 payload, metadata and scratch. The per-rank `--graph-reserve-gib 2`
  and `--communication-reserve-gib 1` are estimates. Calibrate against
  actual peak HBM during capture, transfer and sustained service.
  Inspect `UlaCache TP4 C4 preflight` for planned usage and
  `UlaCache C4 allocated` for the C4 cache inventory. Lower concurrency
  if the minimum working set fails. Automatic sizing maximizes logical
  history up to the request table limit, then maximizes device residency.
* For manual sizing pass both `--device-tokens-per-owner` and
  `--host-tokens-per-owner` in full-token multiples of 256. Both must pass
  the same preflight. A safe GPU working set covers all four consumers'
  padded Top-k plus current rows and the reconstruction chunk even if every
  selection maps to one owner. The global history contains
  `4 * (device_tokens + host_tokens) - 256` slots. A C4 page holds 64 rows
  with 576 data bytes and 8 scale bytes each, 37,440 bytes with padding.
  For each D rank allow at least
  `C4_layers * (host_tokens + receive_tokens) / 256 * 37440` pinned bytes
  plus host overhead. The JSON capacities are page floors for profiling.
* P runs native SGLang. Mooncake addresses only the leading C4 KV buffers
  through bounded pinned pages. It uses the second destination vector for
  native Index and C128 and the original state vectors for SWA and compressor
  state. The transient C4 copy is replicated across D ranks during transfer.
  After the room and completion gates each owner publishes only its stripe
  of the committed `floor(prefix / 4)` rows. For global C4 row `g`, rank is
  `g % 4` and owner-local row is `g // 4`. The native packed writer uses the
  current residency directory. UlaCache retains its existing replacement,
  CPU offload, peer reads and prefetch policies.
* `--receive-tokens` sets full-token staging capacity per D rank. It defaults
  to one page-rounded full context, independent of the client and server
  concurrency. This permits four 32K transfers or one 128K rebootstrap at a
  time. Pages circulate after publication or confirmed drain.
  Each layer needs `receive_tokens / 256 * 37440` pinned bytes per rank.
  Decode capacity and SWA headroom are accounted separately. A shortfall of
  free staging pages waits. An impossible prompt is rejected. Retraction
  frees native pages, reissues committed token IDs to P, republishes KV and
  replays the held output token exactly once. Inputs that cannot be restored
  from IDs or a grown prefix beyond staging capacity use the retryable abort.
* Aborted transfers hold staging, metadata and native pages until all TP ranks
  confirm remote drain. A lost acknowledgement can strand capacity. Fence the
  sender and restart the pair if the transport cannot recover. A timeout
  alone never returns those pages to the allocator.

## CPU checks

```bash
export HISPARSE_NATIVE_SOURCE_ROOT="$SG"
python scripts/validation/apply_patch.py --check --sglang-root "$SG"
python scripts/validation/check.py --sglang-root "$SG"
python -m pytest -q scripts/validation/tests/test_v4_paged_tp4.py
python -m pytest -q
```
