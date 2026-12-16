# DeepSeek-V4-Flash paged TP4 and Mooncake PD

Experimental integration for `DeepSeek-V4-Flash-0731` on patched SGLang
v0.5.22 (`baa9befa381511cd4d56f83980951e5a45fffc6d`). CPU tests exercise
the page mapping and queue protocol. GPU kernel execution, model correctness,
real Mooncake RDMA and throughput still require hardware validation. Use the
same checkpoint revision, backend, GPU type and flags across all comparisons.

See the [two-model overlap protocol](tp4-overlap.md) for paired runs,
worker logs and correctness checks.

## Run on eight H100s

Follow the [repository installation instructions](../README.md) with a
compatible CUDA environment. Install the matching SGLang Router and Mooncake
transfer engine for PD. Run these commands from the UlaCache root. With the
integrated morphsparse branch this is the `UlaCache/` subdirectory. Point
`MODEL_PATH` at one local snapshot on every worker.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-0731
export IB_DEVICE=mlx5_0  # replace with local HCA(s)
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=7200
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=21600
python scripts/validation/check_v4_cli.py
python scripts/v4_tp4.py receiver --dry-run
```

For the performance run, use separate shells with these exports. Wait for the
two servers and router to be ready before starting the client. Ports default
to 31000 (P), 32000 (D), 8998 (bootstrap) and 30000 (router). Override
`--host`, `--p-port`, `--d-port`, `--bootstrap`, `--port` and `--ib` consistently.
The default client URL is http://127.0.0.1:30000. Pass `--url` to bench if needed.

```bash
python scripts/v4_tp4.py prefill --gpus 0,1,2,3 --max-running-requests 256
python scripts/v4_tp4.py receiver --gpus 4,5,6,7 --max-running-requests 256
python scripts/v4_tp4.py router --request-timeout-secs 86400
```

P starts its bootstrap timer before D has a free request slot. Both workers
default to the exported timeouts above and honor explicit overrides. Check
these values, the client timeout and any external proxy limits when queues
are long. Timeouts never authorize early reuse of an in-flight destination.

## Streaming ShareGPT measurement

Use the same checkpoint tokenizer and ShareGPT JSON array on the client.
Prepare the token IDs once and reuse the file across all baselines. The
builder shuffles conversations with the given seed, joins the turns with
newlines and tokenizes each conversation without extra special tokens.
It slices the resulting token stream at fixed lengths without wrapping or
padding. The prompts can cross conversation boundaries. If a previous
experiment already saved JSONL rows containing unique `key` and `input_ids`
fields, use that file directly to preserve its sampling protocol.

```bash
python scripts/validation/v4_sharegpt.py dataset --sharegpt /path/to/ShareGPT.json \
  --dataset load.jsonl --seed 0 --input 32768 --count 256
python scripts/validation/v4_sharegpt.py bench --dataset load.jsonl \
  --input 32768 --output 8192 --count 256 --concurrency 256 \
  --warmup 16 --report auto-256.json
```

The client reuses the online experiment's SSE decoder, greedy generation,
token checks and latency statistics. The launcher sets incremental output
and stream interval 1. For a cumulative server pass
`--stream-output-mode cumulative`. The client checks the server's
`prompt_tokens`, completion count, output IDs, length finish and absence
of speculative activity. Each request retains the server's cached token
count as `cached_prefix_tokens` (zero when absent) for the shared summarizer.
The report omits the aggregate prefix hit rate because PD handoff contributes
to this counter. Each ShareGPT request ID ends with a delimiter so SGLang's
prefix-based cancellation of request `1` cannot cancel `10` or `100`. A failed
run produces no aggregate report.

Compare dataset SHA-256 and per-request output hashes before comparing
timings. The report gives client TTFT to the first token-bearing response
and TPOT as the first-to-last token span divided by output count minus one.
Both are in seconds. The client timestamps each aiohttp read before parsing.
All token-bearing SSE events completed by the same read share one arrival,
including a final frame completed at EOF. Network buffering can hide server
token timings. A multi-token response with fewer than two distinct arrivals
has no observable interval. Its `tpot_seconds` is `null` and it is
excluded from TPOT means, percentiles and both sides of the weighted ratio.
The report counts these requests in `tpot_unobservable_requests` and measured
requests in `tpot_valid_requests`. A one-token response has no TPOT and
belongs to neither count. TTFT, throughput and retractions include all
completed requests. Check the counts before comparing latency across runs.

The one warmup request generates 16 tokens outside the timed interval.
The client then submits 256 concurrent requests, with 2,097,152 expected
output tokens in total. Keep both server limits and the Decode graph cap
at 256 for the comparison. Requests can queue when the physical pools are
full. Record actual tokens, elapsed
time, retractions, queue and running counts, GPU high-water marks and both
capacity log lines per D rank. Do not infer steady-state decode TPS from
the end-to-end timing.

## Per-rank HBM validation

Use the [overlap protocol](tp4-overlap.md) with `MODEL=v4 MODE=on CASE=paper`.
Run on eight dedicated H100s. Keep the same GPU assignment, memory fraction,
256-request limits and 32K/8K workload across baselines. Save P and D logs.
Each `UlaCache V4 pool` line reports PyTorch live bytes after initialization
and the net change across pool construction (`pool_delta_bytes`). That delta
excludes resident weights and non-PyTorch allocations. The C4 inventory is
part of the pool, so do not add it to the delta.

Start the protocol's `nvidia-smi` sampler before either server. Keep the
raw CSV through the last response and record GPU UUIDs and physical limits.
Use the same host clock for the CSV, server logs and benchmark. After the
run, use the following function for each observed interval. Pass start and
end in the CSV timestamp format, for example `YYYY/MM/DD HH:MM:SS.mmm`.

```bash
nvidia-smi --query-gpu=index,uuid,memory.total --format=csv > "$RUN/gpus.csv"
phase_peaks() {
  awk -F',[ ]*' -v phase="$1" -v start="$2" -v stop="$3" '
    $1 >= start && $1 <= stop && $3 ~ /^[0-9]+$/ {
      if ($3 > peak[$2]) peak[$2]=$3
    }
    END {
      for (i=0; i<8; ++i) {
        if (!(i in peak)) exit 1
        print phase, (i<4 ? "P" : "D"), i%4, peak[i], "MiB"
      }
    }' "$RUN/hbm.csv"
}
```

Use the capture begin/end messages for the D graph interval. Use the
Mooncake transfer logs or a transport trace for PD and the running batch
logs for sustained Decode. Transfer and Decode may overlap. Run
`phase_peaks capture "$CAPTURE_START" "$CAPTURE_END"` and repeat with
the PD and Decode time ranges. Archive the sampled peaks with the final
`UlaCache PD cumulative` allocator peaks and graph counters. Sampling can
miss short spikes. Mark intervals with missing evidence as unverified.

## Manual capacity sweep

Keep the original automatic policy as a control. For the 64-request
case, 64 × (32768 + 8192) is 2,621,440 full tokens. The following examples
hold global usable history at 2,623,232 and vary the GPU share. This small
margin does not guarantee that all 64 requests fit scheduler reservations.
Use these as experiments only when the machine passes preflight.

| Run | Device tokens per owner | Host tokens per owner |
|---|---:|---:|
| A | 525568 | 130304 |
| B | 590080 | 65792 |
| C | 655616 | 256 |

For each row restart D with the corresponding token counts. Keep P at 64,
restart the router and rerun the streaming command with a new report path.
Also run D at 64 with both overrides omitted. Keep the receive window, graph
mode, prompts and timeouts identical. For example, run C uses

```bash
python scripts/v4_tp4.py receiver --gpus 4,5,6,7 --max-running-requests 64 \
  --device-tokens-per-owner 655616 --host-tokens-per-owner 256
```

Native extend allocation prefers host slots. A larger host tier can increase
promotion traffic. Measure this on device before drawing conclusions about
hit rate. SGLang's cached prompt count includes the PD handoff and does not
measure C4 residency hits.

## Correctness and recovery

Use the existing synthetic client for small token and rebootstrap checks.

```bash
python scripts/validation/glm53_h20.py dataset --input 4096 --count 4 --stagger > prompts.jsonl
```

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

The checker reports the first differing greedy token. With `--pd-audit` it
matches each Decode `rid` to the server ID in the greedy client report, even
when multiple rounds use the same prompt. Each request needs one four-owner
publication at `retraction_count=0` and one for every subsequent count through
its reported `retracts`. Every replay must keep the original C4 layer count
and use a room never used by this request, even if the receive generation
changes. Prefix lengths start at the prompt length, may stay equal or increase,
and must leave the boundary token for Decode. Warmup is
checked separately and cannot satisfy `--require-recompute`. Regenerate both
the candidate report and the receipts if they lack these fields.

A receipt records completed local publication. Keep the P, D and router
logs and Mooncake counters to corroborate transport. For timing, unset audit
and forced-retract variables on every role.
Use the same warmup, prompt file, output count, batch and rounds across runs.
The client measures actual output tokens divided by wall time from the first
post-warmup request through the last response, including prefill and routing.
This is end-to-end throughput. Report standalone and PD separately.

## Scope and capacity

* All servers use ordinary attention TP4, DP/CP/DCP/PP/EP 1, no draft,
  Marlin MoE, FlashMLA, BF16 sparse prefill and native V4 FP8 pages of 256
  full tokens. C4 Top-k must match the checkpoint (512). Radix reuse
  and prefill graphs are disabled. P and D use scheduler overlap by default.
  Pass `--disable-overlap-schedule` to both for the control. Standalone
  roles retain serial scheduling. D and standalone servers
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
  post-weight SGLang budget and the minimum per-rank HiCache host budget.
  SGLang subtracts its 10 GiB reserve from host/cgroup availability before
  dividing by four. With 16 GiB available, cache plus ingress must fit
  1,610,612,736 bytes per rank. Both allocations book against the same
  snapshot. Leave room for changes in system memory after profiling.
  `--hbm-budget-gib` (per rank) and `--host-budget-gib` (all four pinned
  pools including ingress) can lower these limits. Check locked-memory
  limits and leave space for P, the router and other host processes.
* Leave `--swa-full-tokens-ratio` unset for paged TP4. The model default
  of `0.1` allows SGLang to size SWA from the request cap. An explicit
  ratio, even `0.1`, selects ratio sizing and fails the C4 preflight.
* SGLang measures free HBM before loading weights and again before pool
  allocation. At `--mem-fraction-static 0.85` its runtime slack is 15% of
  the first measurement. The second measurement already reflects resident
  weights and buffers. SGLang subtracts the slack once to get
  `available_bytes`. Leave `--hbm-budget-gib` unset for the comparison.
  The C4 planner uses this static budget for C4 KV, Index keys, C128, SWA,
  compressor state, metadata and static workspaces. Automatic sizing maximizes
  logical history up to the request table limit, then device residency.
* `--graph-reserve-gib 2` and `--communication-reserve-gib 1` estimate
  additional per-rank runtime allocations. Eager mode counts zero graph bytes.
  Preflight rejects a sum above the smallest SGLang slack across TP ranks.
  The remainder must cover activations and other runtime peaks. Changing
  either estimate within that limit leaves static capacity unchanged.
  For example, 75 GiB free before loading and 43.25 GiB afterwards yield
  32 GiB for static caches and 11.25 GiB for runtime, including the 3 GiB
  estimate. This is an arithmetic example. Measure actual peaks on hardware.
* Check the four D-rank `UlaCache TP4 C4 preflight` lines for the static
  plan, pinned host usage and separate `runtime_bytes` breakdown. Compare
  with `UlaCache C4 allocated` for the C4 inventory. A rejected preflight
  means the trial cannot be reported at those settings.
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
  time. Each D rank still copies the complete C4 pages. After the final
  owner write, a CUDA event on the scheduler stream gates the next TP
  readiness poll. The queue holds metadata and pages until every rank
  reports completion. A recoverable owner write error votes failure in that
  same poll, even if the local event is still pending. No rank commits a
  token for that request. All ranks hold the lease and metadata until
  both local events and remote drain acknowledgements are complete.
  Errors recording or querying a CUDA event still propagate because safe
  reuse cannot be established.
  A cancellation that bypasses the normal poll may wait for its own event.
  Each layer needs `receive_tokens / 256 * 37440` pinned bytes per rank.
  Decode capacity and SWA headroom are accounted separately. A shortfall of
  free staging pages waits. An impossible prompt is rejected. Retraction
  frees native pages, reissues committed token IDs to P, republishes KV and
  replays the held output token exactly once. Inputs that cannot be restored
  from IDs or a grown prefix beyond staging capacity use the retryable abort.
* With `early` allocation, P can report success while the transfer worker
  and scheduler still need to clear the previous sender. Before opening a
  C4 rebootstrap receiver, D selects a new positive signed 64-bit room on
  the attention TP CPU group. A MAX reduction checks the highest and lowest
  proposals and whether any rank has a conflict. The first proposals seed
  the group counter independently of the model RNG. Ranks retry above the
  highest proposal on disagreement or conflict. Normally subsequent retracts
  need one vote. First transfers retain the router room and take no room vote.
  The original request keeps its RID and routing room. The internal POST,
  Mooncake destination, receive lease, publication receipt, metadata checks
  and drain ACKs all use the new room. The committed prefix and boundary
  token replay are unchanged.
* D performs the existing CPU MIN vote across the attention TP group after
  sending the C4 rebootstrap destinations. Only when all
  four sends succeed does the leader post the recompute request to P. A failed
  send still goes through transfer cleanup. If cancellation already sent an
  untagged ABORT, cleanup arms one generation and sends a tagged ABORT.
  If the vote fails, a P rank can already have registered the destination
  without receiving a Prefill request. Before acknowledging drain, P removes
  the failed room, prefix length and transfer record only for a matching
  single destination with separate device page IDs and no active sender.
* On early Mooncake, P counts queued and active chunks until the worker
  finishes or skips each one. A failed TP poll stops sends on every rank.
  P keeps the KV source and metadata slot until a second vote confirms that
  every rank has drained. Other requests can finish meanwhile. Waiting and
  partial-prefill cancellations also use this queue for cleanup, with no
  second client response. A backend write whose completion is unknown keeps
  both sides pinned. Fence the affected pair before restarting it.
* The HTTP worker checks receiver ownership and status immediately before
  sending. The same check discards errors after cancellation or success.
  A POST already in flight can still arrive after ABORT. To reject the
  cancelled attempt on P, the C4 publication vote shares a random positive
  63-bit attempt ID (zero vetoes dispatch). Only the internal recompute RID
  gets a `-c4-<hex>` suffix. A generation-tagged ABORT for that attempt
  includes an optional eight-byte final frame. ACK generations, destination
  metadata and KV data are unchanged. Upgrade both sides together.
  P remembers cancelled (room, attempt) pairs for the bootstrap timeout,
  up to the latest 65,536 per rank. These entries hold no KV, sender or
  transfer records. P rejects a matching late request at the first TP poll
  without touching the current owner. This protection lasts until expiry,
  eviction or a process restart.
* Aborted transfers hold staging, metadata and native pages until all TP ranks
  confirm remote drain and local completion. Each D rank missing a drain ACK
  retries ABORT for that room at most once per second, keeping its generation
  and any ACKs already received. For leased C4 windows, the first ABORT and
  its retries skip a busy socket lock and use nonblocking ZMQ sends.
  A full queue defers that attempt until the next
  interval while the lease remains held. This also recovers a lost ACK because P
  rechecks outstanding writes before replying to a duplicate ABORT. A rank
  waiting only for a local event or a peer vote sends no retries. Timeouts
  never release these pages. If P cannot establish drain, fence the sender
  and restart the pair.

## CPU checks

```bash
export HISPARSE_NATIVE_SOURCE_ROOT="$SG"
python scripts/validation/apply_patch.py --check --sglang-root "$SG"
python scripts/validation/check.py --sglang-root "$SG"
python -m pytest -q scripts/validation/tests/test_v4_swa.py
python -m pytest -q scripts/validation/tests/test_v4_paged_tp4.py scripts/validation/tests/test_v4_sharegpt.py scripts/validation/tests/test_v4_results.py
python -m pytest -q scripts/validation/tests/test_v4_c4_gloo.py scripts/validation/tests/test_artifact_streaming_transport.py
python -m pytest -q
```

The four-process Gloo test injects failed sends on the leader and a peer,
a cancellation before the transfer timer starts, a live HTTP 503 and a
delayed 503 after room reuse. It runs the P bootstrap thread with simulated
transport endpoints for eight partial publications and eight waiting-queue
cancellations, including one outstanding write. A blocked executor tests
cancellation before POST and after dispatch. The test delivers stale requests
and duplicate ABORTs after room reuse. It also exercises four first ABORTs
and retries on a saturated local ZMQ socket on one D rank. The source lifetime
test blocks the Mooncake worker during a simulated read, cancels only on rank
3 and holds either rank 3 or rank 0 back. It verifies that queued chunks are
discarded, that the worker reads the original data, and that KV and metadata
are released once after the last rank drains.

For success followed by two consecutive retracts, the test runs the real
Mooncake transfer worker, Prefill scheduler and bootstrap queue with simulated
data movement. It covers cleanup before the next registration, registration
before cleanup, HTTP arrival before cleanup, and delayed cleanup only on rank 3.
It checks the TP group skips a room even when just one rank holds a pending
ACK or an active transfer.
For the upstream transport and lifecycle tests, install SGLang's test
dependencies and run the following from the same checkout.

```bash
unit="$SG/test/registered/unit/disaggregation"
PYTHONPATH="$SG/python:$SG:$SG/test" python -m pytest -q \
  "$unit/test_mooncake_transfer_batching.py" "$unit/test_prefill_complete_integration.py" \
  "$unit/test_deferred_decode_kv_release.py" "$unit/test_mooncake_deferred_kv_release.py" \
  "$unit/test_decode_queue_cleanup.py" "$unit/test_dsv4_retract_rebootstrap.py" \
  "$unit/test_deferred_bootstrap.py" "$unit/test_disaggregation_wire.py" \
  "$unit/test_nixl_deferred_kv_release.py" "$unit/test_mori_deferred_kv_release.py" \
  "$unit/test_prefill_result_polling.py" "$unit/../managers/test_priority_scheduling_disaggregation.py"
```
