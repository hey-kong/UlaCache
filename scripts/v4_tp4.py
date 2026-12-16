"""Launch matching DeepSeek-V4-Flash controls, paged TP4 or Mooncake PD."""

import argparse
import math
import os
from pathlib import Path
import shlex
import sys

PROFILE = Path(__file__).resolve().parent / "configs/models/deepseek-v4-flash-tp4.json"


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "role", choices=["plain", "serve", "prefill", "receiver", "router"]
    )
    parser.add_argument(
        "--model-path",
        default=os.getenv("MODEL_PATH", "deepseek-ai/DeepSeek-V4-Flash-0731"),
    )
    parser.add_argument("--gpus", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=30000, help="Standalone or router port"
    )
    parser.add_argument("--p-port", type=int, default=31000)
    parser.add_argument("--d-port", type=int, default=32000)
    parser.add_argument("--request-timeout-secs", type=int, default=86400)
    parser.add_argument("--bootstrap", type=int, default=8998)
    parser.add_argument("--ib", default=os.getenv("IB_DEVICE"))
    parser.add_argument(
        "--max-running-requests", "--requests", dest="requests", type=int, default=16
    )
    parser.add_argument("--context-length", type=int, default=131072)
    parser.add_argument("--input", type=int, default=32768)
    parser.add_argument("--output", type=int, default=8192)
    parser.add_argument(
        "--chunked-prefill-size", "--chunk", dest="chunk", type=int, default=4096
    )
    parser.add_argument("--mem-fraction-static", type=float, default=0.85)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--disable-overlap-schedule",
        action="store_true",
        help="Disable PD scheduler overlap for A/B runs. Standalone modes remain serial.",
    )
    parser.add_argument("--receive-tokens", type=int)
    parser.add_argument("--device-tokens-per-owner", type=int)
    parser.add_argument("--host-tokens-per-owner", type=int)
    parser.add_argument(
        "--hbm-budget-gib", type=float, help="Cap the post-weight KV budget per GPU"
    )
    parser.add_argument(
        "--host-budget-gib",
        type=float,
        help="Cap pinned cache and ingress across four owners",
    )
    parser.add_argument(
        "--graph-reserve-gib",
        type=float,
        default=2,
        help="Expected additional CUDA Graph GiB per GPU within SGLang runtime slack (default 2, ignored in eager mode)",
    )
    parser.add_argument(
        "--communication-reserve-gib",
        type=float,
        default=1,
        help="Expected additional communication GiB per GPU within SGLang runtime slack (default 1)",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def launch(args):
    role = args.role
    cmd = [sys.executable, "-m"]
    if role == "router":
        if args.request_timeout_secs <= 0:
            raise ValueError("Router request timeout must be positive")
        return (
            cmd
            + [
                "sglang_router.launch_router",
                "--pd-disaggregation",
                "--request-timeout-secs",
                str(args.request_timeout_secs),
                "--prefill",
                f"http://{args.host}:{args.p_port}",
                str(args.bootstrap),
                "--decode",
                f"http://{args.host}:{args.d_port}",
                "--host",
                args.host,
                "--port",
                str(args.port),
            ],
            {},
        )
    if (
        min(args.requests, args.input, args.output) < 1
        or not 0 < args.mem_fraction_static < 1
    ):
        raise ValueError(
            "Use positive request and token counts and a memory fraction between 0 and 1"
        )
    if args.context_length < args.input + args.output + 6:
        raise ValueError(
            "Context needs room for prompt, output and prefill recomputation guards"
        )
    if args.chunk % 256 or not 256 <= args.chunk <= args.context_length:
        raise ValueError("Prefill chunks must fit the context in whole pages")
    if (args.requests + 1) * args.context_length >= 2**31:
        raise ValueError("Request table exceeds int32 indexing")
    graph = not args.eager and role != "prefill"
    padded = (args.requests + 3) // 4 * 4
    gpus = args.gpus or ("4,5,6,7" if role == "receiver" else "0,1,2,3")
    ids = [int(item) for item in gpus.split(",")]
    if len(ids) != 4 or len(set(ids)) != 4 or min(ids) < 0:
        raise ValueError("Expected four distinct GPU IDs")
    env = dict(
        CUDA_VISIBLE_DEVICES=gpus,
        SGLANG_DSV4_KV_LAYOUT="v4",
        SGLANG_DSV4_COMPRESSED_KV_LAYOUT="auto",
    )
    paged = role in ("serve", "receiver")
    if paged:
        env["ULACACHE_CONFIGURATION"] = str(PROFILE)
        device, host = args.device_tokens_per_owner, args.host_tokens_per_owner
        if device is not None or host is not None:
            if (
                device is None
                or host is None
                or min(device, host) < 256
                or device % 256
                or host % 256
                or (device + host) * 4 >= 2**31
            ):
                raise ValueError(
                    "Specify both owner capacities as positive multiples of 256"
                )
            env.update(
                ULACACHE_C4_DEVICE_TOKENS=str(device), ULACACHE_C4_HOST_TOKENS=str(host)
            )
        for key, gib in (
            ("HBM", args.hbm_budget_gib),
            ("HOST", args.host_budget_gib),
            ("GRAPH", args.graph_reserve_gib),
            ("COMMUNICATION", args.communication_reserve_gib),
        ):
            if gib is not None:
                if not math.isfinite(gib) or gib <= 0:
                    raise ValueError(f"Use a positive {key} budget in GiB")
                env[f"ULACACHE_C4_{key}_BYTES"] = str(int(gib * 2**30))
    port = {"prefill": args.p_port, "receiver": args.d_port}.get(role, args.port)
    cmd += [
        "sglang.srt.ulacache.entry" if paged else "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--trust-remote-code",
        "--host",
        args.host,
        "--port",
        str(port),
        "--tp-size",
        "4",
        "--dp-size",
        "1",
        "--attn-dp-size",
        "1",
        "--attn-cp-size",
        "1",
        "--dcp-size",
        "1",
        "--pp-size",
        "1",
        "--ep-size",
        "1",
        "--moe-dp-size",
        "1",
        "--moe-dense-tp-size",
        "4",
        "--moe-runner-backend",
        "marlin",
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--moe-a2a-backend",
        "none",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--page-size",
        "256",
        "--dsv4-attn-backend",
        "flashmla",
        "--dsv4-prefill-backend",
        "flashmla_sparse",
        "--random-seed",
        "0",
        "--context-length",
        str(args.context_length),
        "--max-running-requests",
        str(args.requests),
        "--chunked-prefill-size",
        str(args.chunk),
        "--max-prefill-tokens",
        str(args.chunk),
        "--enable-metrics",
        "--stream-interval",
        "1",
        "--incremental-streaming-output",
        "--disable-radix-cache",
        "--cuda-graph-backend-decode",
        "full" if graph else "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--skip-server-warmup",
    ]
    if role not in ("prefill", "receiver") or args.disable_overlap_schedule:
        cmd.append("--disable-overlap-schedule")
    if graph:
        cmd += ["--cuda-graph-max-bs-decode", str(padded)]
    if role in ("prefill", "receiver"):
        env["ULACACHE_PD_OVERLAP"] = "0" if args.disable_overlap_schedule else "1"
        # P starts the bootstrap clock even while waiting for a free D slot.
        for phase, seconds in (("WAITING", 7200), ("BOOTSTRAP", 21600)):
            key = f"SGLANG_DISAGGREGATION_{phase}_TIMEOUT"
            env[key] = os.environ.get(key, str(seconds))
        env["SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE"] = "1"
        cmd += [
            "--disaggregation-mode",
            "decode" if role == "receiver" else "prefill",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            str(args.bootstrap),
            "--disaggregation-decode-allocation-policy",
            "early",
        ]
        if args.ib:
            cmd += ["--disaggregation-ib-device", args.ib]
    if role == "receiver":
        # One complete rebootstrap must fit even when the batch is serialized.
        replay = (args.context_length + 255) // 256 * 256
        tokens = args.receive_tokens
        if tokens is None:
            tokens = replay
        if tokens % 256 or tokens < replay:
            raise ValueError("C4 receive tokens must fit a full replay in whole pages")
        env["ULACACHE_C4_RECEIVE_TOKENS"] = str(tokens)
        cmd += [
            "--disaggregation-decode-extra-slots",
            "0",
            "--disaggregation-decode-retraction-backup",
            "recompute",
        ]
    return cmd, env


def main():
    args = parse()
    cmd, env = launch(args)
    if args.dry_run:
        print(shlex.join(["env", *[f"{k}={v}" for k, v in env.items()], *cmd]))
        return
    inherited = os.environ.copy()
    for key in tuple(inherited):
        if key in ("ULACACHE_CONFIGURATION", "ULACACHE_PD_OVERLAP") or (
            key.startswith("ULACACHE_C4_") and key.endswith(("_BYTES", "_TOKENS"))
        ):
            inherited.pop(key)
    os.execvpe(cmd[0], cmd, {**inherited, **env})


if __name__ == "__main__":
    main()
