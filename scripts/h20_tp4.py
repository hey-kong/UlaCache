"""Launch the pinned GLM-5.3-W4A8 experiments. No network or checkpoint edits."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parent
PROFILE = SCRIPTS / "configs/models/glm-5.3-w4a8-h20-tp4.json"
MODEL = "gpustack/GLM-5.3-W4A8"
ROLES = (
    "plain",
    "serve",
    "fill",
    "decode",
    "prefill",
    "receiver",
    "router",
    "fill-client",
    "decode-client",
    "inspect",
)


def checkpoint(path, revision):
    """Read metadata only. Never import code from the checkpoint directory."""
    path = path.resolve(strict=True)
    if path.parent.name == "snapshots":
        if revision and path.name != revision:
            raise ValueError("Snapshot path and revision disagree")
        revision = path.name
    if not re.fullmatch("[0-9a-f]{40}", revision or ""):
        raise ValueError("Set MODEL_REVISION to the original checkpoint commit")
    config = json.loads((path / "config.json").read_text())
    index = path / "model.safetensors.index.json"
    weights = json.loads(index.read_text())["weight_map"]
    roles = config["indexer_types"]
    if (
        config["architectures"] != ["GlmMoeDsaForCausalLM"]
        or len(roles) != config["num_hidden_layers"]
        or roles[0] != "full"
        or set(roles) != {"full", "shared"}
        or config["index_topk"] <= 0
        or config["index_head_dim"] != 128
        or config["index_n_heads"] <= 0
        or config["kv_lora_rank"] != 512
        or config["qk_rope_head_dim"] != 64
    ):
        raise ValueError(
            "Expected full GLM DSA with page64 scaled656 and native IndexShare"
        )
    quant = config["quantization_config"]
    if quant["quant_method"] not in ("compressed-tensors", "compressed_tensors"):
        raise ValueError("Original compressed-tensors checkpoint required")
    groups = list(quant["config_groups"].values())
    linear = quant.get("linear_fp8_config")
    if linear and (
        linear.get("quant_method") != "fp8"
        or linear.get("weight_block_size") != [128, 128]
        or linear.get("activation_scheme", "dynamic") != "dynamic"
        or linear.get("fmt", "e4m3") != "e4m3"
    ):
        raise ValueError("Expected dynamic E4M3 block FP8 linears")
    packed = False
    block = bool(linear)
    for group in groups:
        w, a = group["weights"], group.get("input_activations") or {}
        fmt = group.get("format") or quant.get("format")
        if (
            fmt == "pack-quantized"
            and w["type"] == "int"
            and w["num_bits"] == 4
            and w["group_size"] == 128
            and w["symmetric"]
            and not w.get("dynamic")
            and a.get("num_bits") == 8
            and a.get("type") == "float"
            and a.get("dynamic")
        ):
            packed = True
        elif (
            fmt == "float-quantized"
            and w["type"] == "float"
            and w["num_bits"] == 8
            and w.get("block_structure") == [128, 128]
        ):
            block = True
        else:
            raise ValueError(f"Unexpected quantization group {group['targets']}")
    if not packed or not block or config["moe_intermediate_size"] % (4 * 128):
        raise ValueError("Missing mixed W4A8 groups or unaligned MoE TP split")
    # Check all routed expert names and scale pairs before forking workers.
    for layer in range(config["first_k_dense_replace"], len(roles)):
        for expert in range(config["n_routed_experts"]):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                stem = f"model.layers.{layer}.mlp.experts.{expert}.{projection}"
                for key in (stem + ".weight_packed", stem + ".weight_scale"):
                    if key not in weights:
                        raise ValueError(f"Missing original routed weight {key}")
    for name in set(weights.values()):
        if Path(name).name != name or not (path / name).is_file():
            raise ValueError(f"Missing local shard {name}")
    for name in weights:
        if (
            name.endswith((".weight_scale_inv", ".weight_scale"))
            and ".experts." not in name
        ):
            stem = name.rsplit(".", 1)[0]
            if stem + ".weight" not in weights or all(
                stem + suffix in weights
                for suffix in (".weight_scale_inv", ".weight_scale")
            ):
                raise ValueError(f"Ambiguous or orphaned FP8 scale {name}")
    script = path / "sitecustomize.py"
    compatibility = None
    if script.exists():
        raw = script.read_bytes()
        compatibility = dict(
            sha256=hashlib.sha256(raw).hexdigest(),
            functions=[
                node.name
                for node in ast.walk(ast.parse(raw))
                if isinstance(node, ast.FunctionDef)
            ],
        )
    return dict(
        model=MODEL,
        revision=revision,
        layers=len(roles),
        anchors=roles.count("full"),
        followers=roles.count("shared"),
        topk=config["index_topk"],
        groups=groups,
        linear_fp8_config=linear,
        ignored=quant.get("ignore", []),
        tensors=len(weights),
        index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
        sitecustomize_read_only=compatibility,
    )


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--model", type=Path, default=os.getenv("MODEL_PATH"))
    parser.add_argument("--revision", default=os.getenv("MODEL_REVISION"))
    parser.add_argument("--gpus", default=os.getenv("GPU_IDS"))
    parser.add_argument("--ib", default=os.getenv("IB_DEVICE"))
    parser.add_argument("--host", default="127.0.0.1")
    for key, port in (
        ("port", 30000),
        ("p-port", 31000),
        ("d-port", 32000),
        ("bootstrap", 8998),
        ("router-port", 8000),
    ):
        parser.add_argument("--" + key, type=int, default=port)
    parser.add_argument("--run", type=Path, default=Path("runs/glm53-h20"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--input", type=int, default=4096)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument(
        "--max-running-requests", "--requests", dest="requests", type=int, default=4
    )
    parser.add_argument("--request-timeout-secs", type=int, default=86400)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--cpu-slots", type=int)
    parser.add_argument(
        "--min-prompt-tokens",
        type=int,
        help="Receiver history sizing floor (defaults to --input). Use 1 for arbitrary prompt lengths.",
    )
    parser.add_argument(
        "--receive-records",
        type=int,
        help="Pinned rows per D rank, page64 aligned. Defaults to two prompts or one full replay.",
    )
    parser.add_argument("--cache-bytes", type=int)
    parser.add_argument(
        "--mem-fraction-static", "--fraction", dest="fraction", type=float, default=0.90
    )
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--disable-overlap-schedule",
        action="store_true",
        help="Disable PD scheduler overlap for A/B runs. Standalone modes remain serial.",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Single-request logits and TopK diagnostics",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        min(args.input, args.output, args.batch, args.chunk) < 1
        or args.batch > args.requests
    ):
        parser.error("Positive sizes and batch <= requests required")
    if args.chunk % 64 or args.chunk > 4096 or not 0 < args.fraction < 1:
        parser.error("Use a page64 chunk <=4096 and memory fraction in (0, 1)")
    if args.role.startswith("decode") and args.output <= 128:
        parser.error(
            "Offline timing excludes 64 tokens at each end. Use --output 512 or more"
        )
    if args.role.endswith("-client") and not args.dataset:
        parser.error("Specify --dataset for a saved-prefix client")
    if (
        args.role in ("prefill", "receiver", "router")
        and len({args.p_port, args.d_port, args.bootstrap, args.router_port}) != 4
    ):
        parser.error("P, D, bootstrap and router ports must differ")
    if args.role != "router" and args.model is None and not args.dry_run:
        parser.error("Set MODEL_PATH to an original local checkpoint")
    return args


def launch(args, revision, *, context_limit=None):
    role = args.role
    run = args.run.resolve()
    log = run / role
    bank = args.bank or run / "bank"
    env = {}
    cmd = [sys.executable, "-I", "-m"]
    if role == "router":
        if args.request_timeout_secs < 1:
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
                str(args.router_port),
            ],
            env,
            None,
        )
    fingerprint = f"{MODEL}@{revision}:w4a8-tp4:kv-scaled656-page64"
    if role.endswith("-client"):
        cmd = [
            sys.executable,
            str(SCRIPTS / ("fill_kv.py" if role == "fill-client" else "decode.py")),
            "--attn-dp-size",
            "1",
            "--world-size",
            "4",
            "--dataset",
            str(args.dataset),
            "--url",
            f"http://{args.host}:{args.port}",
            "--out",
            str(log),
        ]
        if role == "fill-client":
            cmd += [
                "--kv-dir",
                str(bank),
                "--batch-size",
                str(args.batch),
                "--model-fingerprint",
                fingerprint,
            ]
        else:
            cmd += [
                "--receipts",
                str(run / "decode/restore"),
                "--batch-sizes",
                str(args.batch),
                "--max-local-bs",
                str(args.requests),
                "--output-tokens",
                str(args.output),
            ]
        return cmd, env, None
    # v0.5.22 reserves one token in TpModelWorker.get_worker_info and one
    # more in Scheduler.init_req_max_new_tokens. Keep client lengths exact.
    # P must also accept a late rebootstrap. The replay prefix ends one
    # token before input + output and must be strictly below context - 6.
    context = args.input + args.output + (6 if role == "prefill" else 2)
    if context_limit is not None and context > context_limit:
        raise ValueError(
            f"Required {role} context length {context} exceeds "
            f"the checkpoint context limit {context_limit}"
        )
    gpus = (args.gpus or ("4,5,6,7" if role == "receiver" else "0,1,2,3")).split(",")
    if (
        len(set(gpus)) != 4
        or len(gpus) != 4
        or not all(re.fullmatch("0|[1-9][0-9]*", g) for g in gpus)
    ):
        raise ValueError("Select four distinct GPU IDs")
    port = {"prefill": args.p_port, "receiver": args.d_port}.get(role, args.port)
    model = str(args.model or "<MODEL_PATH>")
    owner = role in ("serve", "decode", "receiver")
    graph = not args.eager and role != "prefill"
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(gpus),
        SGLANG_DSA_FUSE_TOPK="1",
        SGLANG_OPT_USE_TOPK_V2="1",
        UDCACHE_MATRIX_AUDIT_DIR=str(log / "audit"),
        UDCACHE_MATRIX_CACHE_KIND="tp_udcache" if owner else "native",
        ULACACHE_H20_REVISION=revision,
        ULACACHE_BENCH_PHASE=role if role in ("fill", "decode") else "serve",
    )
    if args.trace:
        env["ULACACHE_H20_TRACE"] = str(log / "trace")
    profile = None
    if owner:
        profile = json.loads(PROFILE.read_text())
        options = profile["options"]
        if args.cpu_slots is not None:
            if args.cpu_slots < 64 or args.cpu_slots % 64:
                raise ValueError("Host slots must contain complete page64 records")
            options["cpu_slots"] = args.cpu_slots
        if args.cache_bytes is not None:
            if args.cache_bytes < 1:
                raise ValueError("Cache byte budget must be positive")
            options["device_cache_budget_bytes"] = args.cache_bytes
        env["ULACACHE_CONFIGURATION"] = str(log / "owner.json")
    if role in ("fill", "decode"):
        env.update(
            ULACACHE_BENCH_MODEL=model,
            ULACACHE_BENCH_KV_DIR=str(bank),
            ULACACHE_BENCH_RECEIPTS=str(log / "restore"),
            ULACACHE_BENCH_SPEC="off",
            ULACACHE_BENCH_MODE="tp",
            ULACACHE_BENCH_WORLD_SIZE="4",
            ULACACHE_BENCH_MODEL_FINGERPRINT=fingerprint,
            ULACACHE_BENCH_MAX_REQUESTS=str(args.requests),
        )
    cmd += [
        "sglang.srt.ulacache.entry",
        "--model-path",
        model,
        "--served-model-name",
        MODEL,
        "--host",
        args.host,
        "--port",
        str(port),
        "--tp-size",
        "4",
        "--attn-dp-size",
        "1",
        "--dp-size",
        "1",
        "--pp-size",
        "1",
        "--ep-size",
        "1",
        "--moe-dp-size",
        "1",
        "--attn-cp-size",
        "1",
        "--dcp-size",
        "1",
        "--moe-dense-tp-size",
        "4",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--page-size",
        "64",
        "--dsa-prefill-backend",
        "flashmla_kv",
        "--dsa-decode-backend",
        "flashmla_kv",
        "--dsa-paged-mqa-logits-backend",
        "deepgemm",
        "--dsa-topk-backend",
        "sgl-kernel",
        "--cuda-graph-backend-decode",
        "full" if graph else "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--context-length",
        str(context),
        "--random-seed",
        "0",
        "--chunked-prefill-size",
        str(args.chunk),
        "--max-prefill-tokens",
        str(max(4096, args.chunk)),
        "--max-running-requests",
        str(args.requests),
        "--mem-fraction-static",
        str(args.fraction),
        "--stream-interval",
        "1",
        "--incremental-streaming-output",
        "--disable-radix-cache",
        "--disable-shared-experts-fusion",
        "--enable-metrics",
        "--model-loader-extra-config",
        '{"enable_multithread_load":false}',
        "--skip-server-warmup",
    ]
    if role not in ("prefill", "receiver") or args.disable_overlap_schedule:
        cmd.append("--disable-overlap-schedule")
    if graph:
        cmd += ["--cuda-graph-max-bs-decode", str(args.requests)]
    if role in ("prefill", "receiver"):
        env["ULACACHE_PD_OVERLAP"] = "0" if args.disable_overlap_schedule else "1"
        for phase, seconds in (("WAITING", 7200), ("BOOTSTRAP", 21600)):
            key = f"SGLANG_DISAGGREGATION_{phase}_TIMEOUT"
            env[key] = os.environ.get(key, str(seconds))
        cmd += [
            "--disaggregation-mode",
            "prefill" if role == "prefill" else "decode",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            str(args.bootstrap),
        ]
        if args.ib:
            cmd += ["--disaggregation-ib-device", args.ib]
        if role == "receiver":
            floor = (
                args.input if args.min_prompt_tokens is None else args.min_prompt_tokens
            )
            if not 1 <= floor <= args.input:
                raise ValueError("Minimum prompt length must be between 1 and --input")
            env["ULACACHE_PD_MIN_PROMPT"] = str(floor)
            # Staging is addressed in transport pages, independently of the
            # four-owner allocation superpage and the Decode output budget.
            prompt_records = (args.input + 63) // 64 * 64
            replay_records = (args.input + args.output - 1 + 63) // 64 * 64
            records = (
                args.receive_records
                if args.receive_records is not None
                else max(prompt_records * min(args.requests, 2), replay_records)
            )
            if records % 64 or records < replay_records:
                raise ValueError(
                    "Receive window must be page64 aligned and fit one complete replay"
                )
            cmd += [
                "--disaggregation-decode-extra-slots",
                "0",
                "--disaggregation-decode-retraction-backup",
                "recompute",
            ]
            env.update(
                ULACACHE_PD_RECEIVE_RECORDS=str(records),
                ULACACHE_PD_AUDIT_DIR=str(log / "pd"),
            )
    return cmd, env, profile


def main():
    args = parse()
    metadata = {}
    if not args.dry_run and args.role != "router":
        metadata = checkpoint(args.model, args.revision)
        if metadata["topk"] > 4096:
            raise ValueError("TopK exceeds the configured owner prefill window")
        if not args.role.endswith("-client"):
            from sglang.srt.utils.hf_transformers import get_context_length

            config = json.loads((args.model / "config.json").read_text())
            metadata["context_limit"] = get_context_length(SimpleNamespace(**config))
    if args.role == "inspect":
        print(json.dumps(metadata, indent=2))
        return
    cmd, env, profile = launch(
        args,
        metadata.get("revision", args.revision or "<MODEL_REVISION>"),
        context_limit=metadata.get("context_limit"),
    )
    plan = dict(command=cmd, environment=env, profile=profile, checkpoint=metadata)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if args.role != "router" and not args.role.endswith("-client"):
        from validation.apply_patch import inspect_patch
        import importlib.util

        root = Path(importlib.util.find_spec("sglang").origin).resolve().parents[2]
        plan["framework"] = inspect_patch(root)
        if plan["framework"]["state"] != "already_patched":
            raise RuntimeError("Install UlaCache into the pinned SGLang checkout first")
        env["ULACACHE_H20_FRAMEWORK"] = str(root)
        log = args.run / args.role
        log.mkdir(parents=True, exist_ok=False)
        (log / "launch.json").write_text(json.dumps(plan, indent=2))
        if profile:
            Path(env["ULACACHE_CONFIGURATION"]).write_text(json.dumps(profile))
    # No checkpoint or external compatibility script on the worker search path.
    clean = {
        k: v
        for k, v in os.environ.items()
        if k != "PYTHONPATH"
        and not k.startswith(
            ("ULACACHE_", "UDCACHE_", "GLM_THREEWAY_", "SGLANG_DSA_CP_")
        )
    }
    os.execve(cmd[0], cmd, {**clean, **env})


if __name__ == "__main__":
    main()
