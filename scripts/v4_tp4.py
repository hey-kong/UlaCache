"""Launch matching DeepSeek-V4-Flash controls, paged TP4 or Mooncake PD."""

import argparse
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
        "--model-path", default=os.getenv("MODEL_PATH", "deepseek-ai/DeepSeek-V4-Flash")
    )
    parser.add_argument("--gpus", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port", type=int, default=30000, help="Standalone or router port"
    )
    parser.add_argument("--p-port", type=int, default=31000)
    parser.add_argument("--d-port", type=int, default=32000)
    parser.add_argument("--bootstrap", type=int, default=8998)
    parser.add_argument("--ib", default=os.getenv("IB_DEVICE"))
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--input", type=int, default=4096)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--receive-tokens", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def launch(args):
    role = args.role
    cmd = [sys.executable, "-m"]
    if role == "router":
        return (
            cmd
            + [
                "sglang_router.launch_router",
                "--pd-disaggregation",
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
    if not 1 <= args.requests <= 4 or min(args.input, args.output) < 1:
        raise ValueError("This profile supports 1–4 requests and positive token counts")
    if args.chunk % 256 or not 256 <= args.chunk <= 8192:
        raise ValueError(
            "Prefill chunks must be whole pages within the C4 writer bound"
        )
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
    port = {"prefill": args.p_port, "receiver": args.d_port}.get(role, args.port)
    context = args.input + args.output + (6 if role == "prefill" else 2)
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
        str(context),
        "--max-running-requests",
        str(args.requests),
        "--chunked-prefill-size",
        str(args.chunk),
        "--max-prefill-tokens",
        str(args.chunk),
        "--enable-metrics",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--skip-server-warmup",
    ]
    if role in ("prefill", "receiver"):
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
        replay = (args.input + args.output - 1 + 255) // 256 * 256
        tokens = args.receive_tokens
        if tokens is None:
            tokens = max(replay, (args.input + 255) // 256 * 256 * args.requests)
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
    for key in ("ULACACHE_CONFIGURATION", "ULACACHE_C4_RECEIVE_TOKENS"):
        inherited.pop(key, None)
    os.execvpe(cmd[0], cmd, {**inherited, **env})


if __name__ == "__main__":
    main()
