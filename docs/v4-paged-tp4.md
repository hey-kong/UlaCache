# DeepSeek-V4-Flash paged TP4 and Mooncake PD

Experimental integration for `deepseek-ai/DeepSeek-V4-Flash` on patched SGLang
v0.5.22 (`baa9befa381511cd4d56f83980951e5a45fffc6d`). CPU tests exercise
the page mapping and queue protocol. GPU kernel execution, model correctness,
real Mooncake RDMA and throughput still require hardware validation. Use the
same checkpoint revision, backend, GPU type and flags across all comparisons.

## Run

Follow the [repository installation instructions](../README.md) with a
compatible CUDA environment. Install the matching SGLang Router and Mooncake
transfer engine for PD. Run these commands from the UlaCache root. With the
integrated morphsparse branch this is the `UlaCache/` subdirectory. Point
`MODEL_PATH` at one local snapshot on every worker.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash
python scripts/validation/check_v4_cli.py
python scripts/v4_tp4.py receiver --dry-run
python scripts/validation/glm53_h20.py dataset --input 4096 --count 4 --stagger > prompts.jsonl
```

The dataset, bench and churn subcommands of the existing HTTP client accept
arbitrary token IDs. Its GLM-specific tracing and offline KV snapshots are
unused here. The staggered workload crosses C4 and full-page boundaries.

Start each standalone role separately on GPUs 0–3, stopping the first server
after recording the reference. Wait for readiness before running the client.

```bash
python scripts/v4_tp4.py plain --gpus 0,1,2,3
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
  FlashMLA, BF16 sparse prefill, native V4 FP8 pages of 256 full tokens,
  eager execution and disabled radix reuse. The launcher defaults to 4K/128,
  four requests and 1024-token chunks. Set matching `--input`, `--output`,
  `--requests` (1–4) and `--chunk` (256–8192, page aligned) on every server.
  The launcher adds two context slots for native length checks and four
  additional slots on P for rebootstrap. Respect the model's context limit.
* The new profile reserves 65,536 full tokens on GPU and 65,536 on CPU per
  owner for C4. The four-owner namespace has 524,032 usable full-token slots
  after the guard page. A C4 page holds 64 rows of 576 data bytes followed by
  64 scale rows of 8 bytes and stride padding, 37,440 bytes total. Allow at
  least 256 such cold pages per C4 layer per rank in host memory plus the
  receive window, allocator overhead and other host allocations. Budget HBM
  separately for weights, per-rank native Index, C128, SWA, compressor state,
  device cache, attention gather and transfer scratch. Size against free HBM
  and pinned-memory limits on the actual host.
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
  to the larger of all page-rounded prompts and one maximum grown prefix.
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
