# UlaCache

Source repository: https://github.com/scitix/UlaCache

UlaCache pools GPU and CPU memory for sparse-attention KV caches. It supports
prefetching, distributed Index storage, and prefix-cache reuse through SGLang,
with TP, DPA, and context-parallel execution on NVIDIA H200 and B300 GPUs.

## Paper

[UlaCache: Unified Logical Addressing for Sparse LLM Serving](https://arxiv.org/abs/2610.29820)
is available on arXiv. [Read the PDF](https://arxiv.org/pdf/2610.29820).

## Results

The figures below summarize the updated manuscript. The comparisons use
GLM-5.3 NVFP4 on eight H200 GPUs and Hy4 Preview FP8 on eight B300 GPUs.

### KV capacity

Under matched memory budgets, UlaCache provides up to **11.4 times the usable
KV cache capacity of HiSparse** with tensor-parallel attention (TP). The figure
compares GPU and CPU KV capacity and the number of admitted requests.

![KV capacity and admitted requests for HiCache, HiSparse, and UlaCache on eight H200 and eight B300 GPUs](docs/assets/kv-capacity.png)

### Throughput scaling

UlaCache's larger KV capacity supports higher decoding concurrency and extends
throughput scaling. With speculative decoding enabled in both systems, its
peak decoding throughput relative to HiSparse is:

| Model and platform | Data-parallel attention (DPA) | Tensor-parallel attention (TP) |
| --- | ---: | ---: |
| GLM-5.3 NVFP4, 8 × H200 | 1.10× | 1.59× |
| Hy4 Preview FP8, 8 × B300 | 1.27× | 1.93× |

![Decoding throughput scaling across batch sizes for HiCache, HiSparse, and UlaCache, with and without speculative decoding](docs/assets/throughput-scaling.png)

## Installation

Use Linux with NVIDIA GPUs and the public SGLang v0.5.22 image:

```bash
docker run --gpus all --ipc=host --rm -it \
  -v "$PWD":/workspace/ulacache -w /workspace/ulacache \
  lmsysorg/sglang:v0.5.22 bash
```

Inside the container:

```bash
python scripts/validation/install.py --verify-cuda
```

The installer applies `patches/sglang.patch`, installs UlaCache, and verifies
installed imports and CUDA availability. The patch targets SGLang commit
`baa9befa381511cd4d56f83980951e5a45fffc6d`.
Use `--sglang-root /path/to/sglang` to select a different checkout of that commit.

## Usage

Choose a model configuration from [scripts/configs/models](scripts/configs/models)
and adjust its memory and request limits for your deployment:

```bash
export ULACACHE_CONFIGURATION=/path/to/configuration.json
python -m sglang.srt.ulacache.entry \
  --model-path /path/to/model --tp-size 8 --kv-cache-dtype fp8_e4m3
```

The cache API follows `init`, `alloc`, `write`, `access`, and `free`.
SGLang retains responsibility for request scheduling, prefix matching,
attention, and sampling.

### Experimental GLM-5.3-W4A8 on H20

See the [TP4 validation guide](docs/glm53-w4a8-h20.md) for the native SGLang
control, four-owner UlaCache, saved-prefix Decode and separate Mooncake
Prefill/Decode services. Hardware and original-checkpoint qualification are
pending. The paper measurements above apply to the original configurations.

### DeepSeek-V4-Flash and GLM-5.2-FP8

For ordinary attention TP4 and a TP4 Prefill + TP4 Decode Mooncake deployment,
see the [DeepSeek-V4-Flash paged TP4 guide](docs/v4-paged-tp4.md). This
experimental path needs GPU and live PD validation.

The following profiles use rank-local KV offload with one attention rank per
data-parallel worker. Run one command at a time inside the patched v0.5.22
environment. Point `--model-path` at the matching checkpoint if it is already
available locally.

For `deepseek-ai/DeepSeek-V4-Flash` on four B200 GPUs, UlaCache manages the C4
history selected by the native indexer. C128 history, sliding-window KV,
compression state, and indexer keys use their native pools.

```bash
ULACACHE_CONFIGURATION="$PWD/scripts/configs/models/deepseek-v4-flash.json" \
python -m sglang.srt.ulacache.entry --model-path deepseek-ai/DeepSeek-V4-Flash \
  --trust-remote-code --tp-size 4 --attn-dp-size 4 --moe-a2a-backend deepep \
  --dsv4-attn-backend flashmla --dsv4-prefill-backend flashmla_sparse \
  --context-length 32768 --max-running-requests 16 --chunked-prefill-size 1024 \
  --max-prefill-tokens 1024 --disable-cuda-graph
```

For `zai-org/GLM-5.2-FP8` on eight H200 GPUs, SGLang loads the FP8 weights.
The UlaCache DSA adapter stores BF16 latent KV records and uses native
FlashMLA sparse prefill and decode. The dense-prefill threshold keeps short
prompts on the same sparse reader.

```bash
ULACACHE_CONFIGURATION="$PWD/scripts/configs/models/glm-5.2-fp8.json" \
SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=0 \
python -m sglang.srt.ulacache.entry --model-path zai-org/GLM-5.2-FP8 \
  --trust-remote-code --tp-size 8 --attn-dp-size 8 --kv-cache-dtype bf16 \
  --dsa-prefill-backend flashmla_sparse --dsa-decode-backend flashmla_sparse \
  --context-length 32768 --max-running-requests 32 --chunked-prefill-size 1024 \
  --max-prefill-tokens 1024 --disable-cuda-graph
```

The capacity settings are starting values per rank. GPU validation is pending.
To check a deployment, compare greedy output token IDs against native SGLang
with the same weights, precision, attention backends, and parallelism. Include
a prompt spanning several prefill chunks, decode across a C4 boundary, and
repeat with a shared prefix. Measure throughput separately at equal concurrency.

## Experiments

[scripts/README.md](scripts/README.md) describes the launch commands and
measurement protocols. Each numbered directory provides separate launchers
for UlaCache, HiSparse, and the baseline:

| Directory | Experiment |
| --- | --- |
| `scripts/7_1_online` | Multi-turn serving |
| `scripts/7_2_throughput` | Decode throughput |
| `scripts/7_3_low_latency` | Low-batch latency and context parallelism |
| `scripts/7_4_capacity` | KV capacity |
| `scripts/7_5_scheduler` | Scheduler ablation |
| `scripts/7_6_indexer` | Distributed Index ablation |

Workload manifests, replay traces, and raw experiment outputs are distributed
separately. See [dataset preparation](scripts/datasets/README.md) for input formats.

## Source layout

```text
ulacache/
  cache/       Allocation, residency, and cache lifecycle
  storage/     KV layouts and memory pools
  eviction/    Replacement policies
  transfer/    Prefetch and GPU/CPU transfers
  indexer/     Distributed Index storage and scoring
  flashag/     GPU communication
  csrc/        C++ and CUDA kernels
scripts/       Launchers, benchmarks, and validation
patches/       Framework integration patches
```

## Validation

```bash
python -m pip install -e '.[test,artifact]'
python -m pytest -q
python scripts/validation/check.py
```

## AI assistance and maintenance

Most of the code in this repository was generated using AI tools. We have
checked the reported results and will continue updating and improving the code.

We welcome you to try UlaCache and share feedback. Please
[open an issue](https://github.com/scitix/UlaCache/issues) to report bugs or
unexpected behavior. Pull requests with bug fixes and improvements are welcome.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for third-party attribution.
