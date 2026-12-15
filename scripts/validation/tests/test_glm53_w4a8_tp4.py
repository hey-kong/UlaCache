"""Bounded CPU contracts for the pinned GLM-5.3 mixed checkpoint and launchers."""

import ast
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from ulacache.cache.layers import LayerGroupPlan
from ulacache.flashag.h200_layout import (
    POLICY_BY_WORLD,
    counter_slots,
    family_of,
    make_layout,
)
from ulacache.indexer.ownership import NativeIndexOwnership
from ulacache.storage.layout import (
    InterleavedRecordLayout,
    NativeMLARecord,
    NativePageLayout,
    PositionShardLayout,
)
from ulacache.tools.snapshot.tp4 import check_restore_reports, validate_tp4_prefix

SCRIPTS = Path(__file__).resolve().parents[2]
LAUNCH = runpy.run_path(str(SCRIPTS / "h20_tp4.py"))
REV = "1" * 40
CT = "layers/quantization/compressed_tensors/"
MOE = CT + "schemes/compressed_tensors_w4a8_fp8_moe.py"


@pytest.fixture
def srt(monkeypatch):
    base = os.environ.get("HISPARSE_NATIVE_SOURCE_ROOT")
    if not base:
        pytest.skip("Set HISPARSE_NATIVE_SOURCE_ROOT to the patched SGLang checkout")
    package = ModuleType("sglang")
    package.__path__ = [str(Path(base) / "python/sglang")]
    monkeypatch.setitem(sys.modules, "sglang", package)
    return Path(package.__path__[0]) / "srt"


def functions(path, *names, scope=None, **namespace):
    """Execute the actual small methods without initializing CUDA or the model."""
    tree = ast.parse(path.read_text())
    if scope and scope != "module":
        tree = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == scope
        )
    selected = [
        n
        for n in (tree.body if scope else ast.walk(tree))
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(selected) == len(names)
    exec(
        compile(
            "from __future__ import annotations\n"
            + ast.unparse(ast.Module(selected, [])),
            str(path),
            "exec",
        ),
        namespace,
    )
    return NS(**namespace)


def test_mixed_groups_and_packed_kernel(srt):
    methods = functions(
        srt / CT / "compressed_tensors.py",
        "_is_wint4afp8",
        "weight_block_size",
        "can_fuse_shared_expert",
        "mixed_w4a8",
        CompressionFormat=NS(pack_quantized=NS(value="pack-quantized")),
        QuantizationType=NS(INT="int", FLOAT="float"),
    )
    config = type(
        "Config",
        (),
        {
            k: v
            for k, v in vars(methods).items()
            if callable(v) or isinstance(v, property)
        },
    )()
    config.quant_format = "mixed-precision"
    config.linear_fp8_config = None
    weight = NS(type="int", group_size=128, num_bits=4, symmetric=True, dynamic=False)
    activation = NS(type="float", num_bits=8, dynamic=True)
    config.target_scheme_map = {
        "experts": dict(
            weights=weight, input_activations=activation, format="pack-quantized"
        ),
        "shared": dict(weights=NS(block_structure=[128, 128], num_bits=8)),
    }
    assert not config._is_wint4afp8(weight, activation)
    assert config._is_wint4afp8(weight, activation, "pack-quantized")
    assert not config._is_wint4afp8(weight, activation, "nvfp4-pack-quantized")
    assert config.weight_block_size == [128, 128]
    assert not config.can_fuse_shared_expert()
    ctor = functions(
        srt / MOE, "__init__", "_unpack_repack_int32_to_cutlass_int8", torch=torch
    )
    scheme = NS()
    vars(ctor)["__init__"](scheme, config, weight, activation)
    assert (scheme.num_bits, scheme.packed_factor, scheme.group_size) == (4, 8, 128)
    weight.group_size = 64
    with pytest.raises(ValueError):
        vars(ctor)["__init__"](scheme, config, weight, activation)
    raw = torch.tensor([[[0x76543210, -0x01234568]]], dtype=torch.int32)
    packed = ctor._unpack_repack_int32_to_cutlass_int8(raw, 4)
    assert packed.view(torch.uint8).flatten().tolist() == [
        0x98,
        0xBA,
        0xDC,
        0xFE,
        0x10,
        0x32,
        0x54,
        0x76,
    ]
    config.linear_fp8_config = NS(weight_block_size=[32, 64])
    assert config.weight_block_size == [32, 64]


def test_glm_fusion_scales_duplicates_and_missing(srt):
    tracker = runpy.run_path(str(srt / "models/deepseek_common/glm_w4a8.py"))[
        "GLMShards"
    ]
    config = NS(
        index_head_dim=128, index_n_heads=32, hidden_size=128, n_routed_experts=1
    )
    stem = "mlp.shared_experts.gate_up_proj."
    weight = torch.zeros((256, 128), dtype=torch.float8_e4m3fn)
    names = {
        stem + "weight": weight,
        stem + "weight_scale_inv": torch.ones(2, 1),
        "attn.indexer.wk_weights_proj.weight": torch.empty(
            160, 128, dtype=torch.bfloat16
        ),
    }
    check = tracker(names, config, [128, 128])
    for name in list(names)[:2]:
        for i in range(2):
            check.claim(name, i)
    assert check.resolve(stem + "weight_scale") == stem + "weight_scale_inv"
    with pytest.raises(ValueError, match="Duplicate"):
        check.claim(stem + "weight_scale_inv", 0)
    with pytest.raises(ValueError, match="Missing"):
        check.finish({}, {})
    check.index("attn.indexer.wk.weight_scale", torch.ones(1, 1))
    with pytest.raises(ValueError, match="Duplicate"):
        check.index("attn.indexer.wk.weight_scale_inv", torch.ones(1, 1))
    check.index("attn.indexer.wk.weight", weight[:128])
    check.index(
        "attn.indexer.weights_proj.weight", torch.ones(32, 128, dtype=torch.bfloat16)
    )
    check.finish({}, {})
    with pytest.raises(ValueError, match="Incomplete"):
        check.finish({}, {"q_a_proj": weight})
    for path in (
        "attn.fused_qkv_a_proj_with_mqa",
        "attn.kv_b_proj",
        "mlp.experts.0.down_proj",
    ):
        name = path + ".weight_scale_inv"
        params = {path + ".weight_scale": torch.ones(1, 1), path + ".weight": weight}
        lookup = tracker(params, config, [128, 128])
        assert lookup.resolve(name) == (
            name if ".experts." in name else path + ".weight_scale"
        )
        params[name] = torch.ones(1, 1)
        assert lookup.resolve(name) == name
        del params[name]
        params[path + ".weight"] = weight.bfloat16()
        assert lookup.resolve(name) == name


def test_protected_fp8_source_and_alias(srt, monkeypatch, tmp_path):
    guard = runpy.run_path(str(srt / "ulacache/v0522_fp8_loading.py"))
    native = NS(
        __file__=srt / "layers/quantization/fp8_utils.py", scaled_fp8_quant=lambda x: x
    )
    loader = NS(__file__=srt / "models/deepseek_common/deepseek_weight_loader.py")
    for name, module in [
        ("sglang.srt.layers.quantization", NS(fp8_utils=native)),
        ("sglang.srt.models.deepseek_common", NS(deepseek_weight_loader=loader)),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    native.block_quant_to_tensor_quant = loader.block_quant_to_tensor_quant = (
        lambda *args: args
    )
    good = loader.__file__
    loader.__file__ = tmp_path / "modified.py"
    loader.__file__.write_bytes(good.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="source changed"):
        guard["install"]()
    loader.__file__ = good
    assert (
        guard["install"]()["loader_sha256"]
        == hashlib.sha256(good.read_bytes()).hexdigest()
    )
    assert native.block_quant_to_tensor_quant is loader.block_quant_to_tensor_quant
    loader.block_quant_to_tensor_quant = object()
    with pytest.raises(RuntimeError, match="alias changed"):
        guard["install"]()


@pytest.mark.parametrize("degree", [4, 8])
def test_tp_group_world_and_workspace(srt, degree):
    from sglang.srt.ulacache.v0522_owner_tp import check_owner_group

    ctx = NS(
        tp_size=degree,
        attn_tp_size=degree,
        attn_dp_size=1,
        attn_cp_size=1,
        attn_dcp_size=1,
        pp_size=1,
        moe_ep_size=1,
        dp_size=1,
        moe_tp_size=degree,
        moe_dense_tp_size=degree,
        tp_rank=1,
        attn_tp_rank=1,
    )
    group = NS(world_size=degree, ranks=list(range(degree)), rank_in_group=1)
    check_owner_group(ctx, group, group)
    with pytest.raises(ValueError):
        check_owner_group(ctx, NS(**{**vars(group), "ranks": group.ranks[::-1]}), group)
    ctx.attn_dp_size = 4
    with pytest.raises(NotImplementedError):
        check_owner_group(ctx, group, group)
    for band in POLICY_BY_WORLD[degree]:
        family = family_of(band.algo, band.num_blocks, band.num_threads)
        layout = make_layout(degree, {family: band.max_bytes})
        offset, stride, size = layout.bases(family)
        assert stride == degree * size and (offset + stride) * 16 <= layout.total
        assert counter_slots(degree)[family] >= band.num_blocks * band.num_threads
        if degree == 4:
            assert band.algo == 820 and band.num_blocks <= 64


@pytest.mark.parametrize("degree", [4, 8])
@pytest.mark.parametrize("length", [1, 63, 64, 65, 323, 2051])
def test_striped_positions_and_score_merge(degree, length):
    record = NativeMLARecord("scaled656")
    physical = InterleavedRecordLayout(
        degree, 768, NativePageLayout(64, (record.row_bytes,), 1), layers=78
    )
    first = degree * 64
    index = NativeIndexOwnership(first + length, first, degree, 64, 0, 132)
    scores = torch.randperm(length, generator=torch.Generator().manual_seed(0))
    candidates = []
    for rank in range(degree):
        layout = PositionShardLayout(rank, degree, 512, 256)
        ids = list(range(first + rank, first + length, degree))
        assert (
            index.live_record_count(rank)
            == len(ids)
            == layout.local_length(length, start=first)
        )
        assert index.local_record_capacity < index.logical_record_capacity
        for slot in ids:
            owner, local = index.owner_and_local_record(slot)
            assert owner == rank and local == layout.local_slot(slot)
            assert index.logical_record(owner, local) == slot
            gid = physical.native_to_global(slot)
            assert physical.locate(gid) == (owner, local)
            assert physical.global_id(owner, local) == gid
            for byte in (0, 511, 512, 527, 528, 655):
                assert (
                    physical.native_byte_offset(local % 64, byte)
                    == (local % 64) * 656 + byte
                )
        candidates.extend((scores[i - first].item(), i) for i in ids)
    assert len(set(candidates)) == length
    chosen = [i - first for _, i in sorted(candidates, reverse=True)[:2048]]
    assert chosen == scores.topk(min(2048, length)).indices.tolist()


def test_nonuniform_index_roles_and_profile(srt):
    from sglang.srt.ulacache.model_configuration import load_model_configuration
    from sglang.srt.ulacache.v0522_owner_tp import check_shared_index

    profile = load_model_configuration(LAUNCH["PROFILE"])
    assert profile.adapter == "native_tp" and profile.framework_release == "v0.5.22"
    cfg = profile.pool
    assert (
        cfg.index_sharding
        and cfg.prefetch
        and cfg.cpu_offload
        and not cfg.owner_index_draft
    )
    assert cfg.prefetch.completion == "layer"
    record = NativeMLARecord(cfg.native_kv_format)
    assert record.segment_bytes == (528, 128) and record.row_bytes == 656
    hf = NS(**json.loads(Path(__file__).with_name("glm53_mixed.json").read_text()))
    roles = hf.indexer_types
    assert (hf.num_hidden_layers, hf.index_topk) == (78, 2048)
    check_shared_index(hf, cfg.prefill_window_rows)
    skip = functions(
        srt / "configs/model_config.py",
        "dsa_layer_skips_topk",
        is_deepseek_dsa=lambda _: True,
    ).dsa_layer_skips_topk
    anchors = []
    for layer in range(hf.num_hidden_layers):
        anchors.append(anchors[-1] if skip(hf, layer) else layer)
    groups = LayerGroupPlan.from_layer_anchors(anchors)
    assert (groups.group_count, roles.count("shared")) == (21, 57)
    assert anchors[:7] == [0, 1, 2, 2, 2, 2, 6] and anchors[-1] == 74
    roles[0] = "shared"
    with pytest.raises(ValueError):
        check_shared_index(hf, cfg.prefill_window_rows)


@pytest.mark.parametrize("role", LAUNCH["ROLES"][:-1])
def test_launch(role):
    args = LAUNCH["parse"]([role, "--dry-run", "--dataset", "data", "--output", "512"])
    cmd, env, cfg = LAUNCH["launch"](args, REV)
    if role == "router":
        assert "--pd-disaggregation" in cmd
    elif role.endswith("-client"):
        assert cmd[cmd.index("--world-size") + 1] == "4"
    else:
        for key, expected in [
            ("--tp-size", "4"),
            ("--attn-dp-size", "1"),
            ("--page-size", "64"),
            ("--context-length", "4614" if role == "prefill" else "4610"),
            (
                "--cuda-graph-backend-decode",
                "disabled" if role == "prefill" else "full",
            ),
        ]:
            assert cmd[cmd.index(key) + 1] == expected
        assert ("4,5,6,7" if role == "receiver" else "0,1,2,3") == env[
            "CUDA_VISIBLE_DEVICES"
        ]
        assert not any(
            "speculative" in item or "marlin" in item or "modelopt" in item
            for item in cmd
        )
        assert bool(cfg) == (role in ("serve", "receiver", "decode"))


@pytest.mark.parametrize(
    "prompt,output", [(4096, 128), (4096, 512), (32768, 8192), (102400, 2048)]
)
def test_pinned_output_budget(srt, prompt, output):
    args = LAUNCH["parse"](
        ["plain", "--dry-run", "--input", str(prompt), "--output", str(output)]
    )
    cmd, _, _ = LAUNCH["launch"](args, REV)
    context = int(cmd[cmd.index("--context-length") + 1])
    # Execute both v0.5.22 limits with ample KV. The clients check exact counts.
    worker = functions(
        srt / "managers/tp_worker.py",
        "get_worker_info",
        page_interleave_shard_size=lambda _: 1,
        get_schedule=lambda: NS(max_prefill_tokens=4096, max_queued_requests=None),
    )
    pool = NS(size=1 << 20, max_context_len=context)
    allocator = NS(max_new_tokens_for_memory=lambda _, n, **kwargs: n)
    runner = NS(
        effective_logical_max_total_num_tokens=pool.size,
        logical_max_total_num_tokens=pool.size,
        max_running_requests=1,
        token_to_kv_pool_allocator=allocator,
        forward_stream=None,
        req_to_token_pool=pool,
        token_to_kv_pool=pool,
    )
    info = worker.get_worker_info(
        NS(
            model_config=NS(context_len=context),
            model_runner=runner,
            dllm_algorithm=None,
            random_seed=0,
            device="cpu",
        )
    )
    scheduler = NS(
        max_req_len=info[4],
        max_new_tokens_limit=None,
        max_total_num_tokens=pool.size,
        kv_shard_widening=1,
        page_size=64,
        token_to_kv_pool_allocator=allocator,
        sliding_window_size=None,
        chunked_prefill_size=2048,
    )
    sampling = NS(max_new_tokens=output, min_new_tokens=0)
    functions(
        srt / "managers/scheduler.py", "init_req_max_new_tokens"
    ).init_req_max_new_tokens(
        scheduler, NS(origin_input_ids=range(prompt), sampling_params=sampling)
    )
    assert sampling.max_new_tokens == output
    args.role = "prefill"
    prefill, _, _ = LAUNCH["launch"](args, REV)
    p_context = int(prefill[prefill.index("--context-length") + 1])
    replay = NS(origin_input_ids=range(prompt + output - 1))
    validate = functions(
        srt / "managers/utils.py", "validate_input_length"
    ).validate_input_length
    assert validate(replay, info[5], False) is not None
    assert validate(replay, p_context - 6, False) is None
    with pytest.raises(ValueError, match="context"):
        LAUNCH["launch"](args, REV, context_limit=p_context - 1)


def test_context_limit_and_receive_page_geometry():
    args = LAUNCH["parse"](
        ["receiver", "--dry-run", "--input", "4097", "--requests", "1"]
    )
    cmd, env, _ = LAUNCH["launch"](args, REV, context_limit=4227)
    assert cmd[cmd.index("--context-length") + 1] == "4227"
    assert env["ULACACHE_PD_RECEIVE_RECORDS"] == "4224"
    args.receive_records = 4288
    assert LAUNCH["launch"](args, REV)[1]["ULACACHE_PD_RECEIVE_RECORDS"] == "4288"
    with pytest.raises(ValueError, match="context"):
        LAUNCH["launch"](args, REV, context_limit=4226)
    for records in (4096, 4160, 4225):
        args.receive_records = records
        with pytest.raises(ValueError, match="page64"):
            LAUNCH["launch"](args, REV)


def test_offline_rejects_wrong_world_and_owner():
    metadata = dict(
        complete=True,
        world_size=4,
        attn_tp_size=4,
        source_rank=0,
        draft=None,
        row_bytes=656,
        page_size=64,
        model_fingerprint=f"{LAUNCH['MODEL']}@{REV}:w4a8-tp4:kv-scaled656-page64",
    )
    validate_tp4_prefix(metadata, metadata["model_fingerprint"])
    for key, value in [
        ("world_size", 8),
        ("source_rank", 1),
        ("draft", {}),
        ("row_bytes", 576),
        ("model_fingerprint", "nvfp4"),
    ]:
        with pytest.raises(ValueError):
            validate_tp4_prefix({**metadata, key: value}, metadata["model_fingerprint"])
    rows = [
        dict(
            global_rank=r,
            world_size=4,
            attn_dp_rank=0,
            mtp=False,
            model_prefill_forwards=0,
            restored_bytes=1024,
            native_requests=[{"key": "same"}],
        )
        for r in range(4)
    ]
    check_restore_reports(rows, ["same"])
    with pytest.raises(ValueError):
        check_restore_reports(rows[:-1] + [rows[0]], ["same"])


def test_checkpoint_preflight_and_no_script_execution(tmp_path):
    cfg = json.loads(Path(__file__).with_name("glm53_mixed.json").read_text())
    cfg["num_hidden_layers"] = 4
    cfg["indexer_types"] = cfg["indexer_types"][:4]
    weights = {
        f"model.layers.3.mlp.experts.0.{proj}.weight_{suffix}": "shard"
        for proj in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("scale", "packed")
    }
    files = tmp_path / "model.safetensors.index.json"
    files.write_text(json.dumps(dict(weight_map=weights)))
    (tmp_path / "shard").touch()
    (tmp_path / "sitecustomize.py").write_text("raise RuntimeError('never import me')")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    meta = LAUNCH["checkpoint"](tmp_path, REV)
    assert meta["sitecustomize_read_only"]["sha256"] and meta["anchors"] == 3
    groups = cfg["quantization_config"]["config_groups"]
    groups["int4"]["weights"]["group_size"] = 64
    config.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Unexpected quantization"):
        LAUNCH["checkpoint"](tmp_path, REV)
    groups["int4"]["weights"]["group_size"] = 128
    config.write_text(json.dumps(cfg))
    weights.popitem()
    files.write_text(json.dumps(dict(weight_map=weights)))
    with pytest.raises(ValueError, match="Missing original"):
        LAUNCH["checkpoint"](tmp_path, REV)


def test_real_quant_config_when_installed(srt):
    import importlib.util
    import subprocess

    if importlib.util.find_spec("compressed_tensors") is None:
        pytest.skip("requires the v0.5.22 compressed-tensors dependency")
    code = """
import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parents[1]))
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
cfg = json.loads(Path(sys.argv[2]).read_text())["quantization_config"]
for linear in (True, False):
    if not linear:
        cfg.pop("linear_fp8_config")
    parsed = CompressedTensorsConfig.from_config(cfg)
    assert parsed.mixed_w4a8 and not parsed.can_fuse_shared_expert()
    assert parsed.weight_block_size == [128, 128]
    moe = parsed.get_moe_scheme(torch.nn.Module(), "model.layers.3.mlp.experts")
    assert type(moe).__name__ == "CompressedTensorsW4AFP8MoE"
    assert moe.group_size == 128 and moe.packed_factor == 8
"""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            code,
            str(srt),
            str(Path(__file__).with_name("glm53_mixed.json")),
        ],
        check=True,
    )


def test_target_pd_launch_and_capability(srt, monkeypatch):
    from sglang.srt.ulacache import pd_owner_adapter, pd_record_adapter
    from sglang.srt.ulacache.pd_owner_capability import (
        supports_owner_tp4_pd,
        supports_owner_tp_pd_mtp,
    )
    from sglang.srt.ulacache.model_configuration import load_model_configuration

    cfg = load_model_configuration(LAUNCH["PROFILE"])
    installed = []
    monkeypatch.setattr(
        pd_owner_adapter, "install", lambda **kw: installed.append(kw["target_only"])
    )
    monkeypatch.setattr(
        pd_record_adapter, "install_tp4_sender", lambda: installed.append("P")
    )
    for role in ("prefill", "receiver"):
        cmd, env, _ = LAUNCH["launch"](LAUNCH["parse"]([role, "--dry-run"]), REV)
        pd_record_adapter.configure_native_launch(
            None if role == "prefill" else cfg, cmd, env
        )
        assert "ULACACHE_NATIVE_PD_LINEAR_MTP" not in env
        assert env["SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE"] == "1"
    assert installed == ["P", True]
    for extra in (
        ["--attn-dp-size", "4"],
        ["--speculative-algorithm", "EAGLE"],
        ["--disaggregation-transfer-backend", "nixl"],
        ["--disaggregation-mode", "prefill"],
        ["--disaggregation-decode-retraction-backup", "cpu_tensor"],
    ):
        with pytest.raises(NotImplementedError):
            pd_record_adapter.configure_native_launch(cfg, cmd + extra, {})
    fields = dict(
        device="cuda",
        tp_size=4,
        attn_tp_size=4,
        dp_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        pp_size=1,
        ep_size=1,
        moe_dp_size=1,
        moe_dense_tp_size=4,
        page_size=64,
        kv_cache_dtype="fp8_e4m3",
        dsa_decode_backend="flashmla_kv",
        dsa_prefill_backend="flashmla_kv",
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_enable_radix_cache=False,
        disable_radix_cache=True,
        disaggregation_decode_extra_slots=0,
        disaggregation_decode_retraction_backup="recompute",
        disaggregation_decode_allocation_policy="early",
        disaggregation_decode_host_receive_threshold=1.0,
        enable_pdmux=False,
        disable_overlap_schedule=True,
        enable_two_batch_overlap=False,
        enable_hisparse=False,
        enable_hierarchical_cache=False,
        enable_unified_memory=False,
        enable_unified_cache_external_linker=False,
        enable_memory_saver=False,
        speculative_algorithm=None,
        speculative_draft_model_path=None,
        speculative_num_steps=None,
        speculative_eagle_topk=None,
        speculative_num_draft_tokens=None,
        speculative_adaptive=False,
        max_running_requests=4,
    )
    model = NS(
        hf_config=NS(architectures=["GlmMoeDsaForCausalLM"]),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    checks = dict(
        is_dsa=True,
        cuda_platform=True,
        receive_binding_installed=True,
        deferred_remote_release=True,
        resolved_attention_tp_size=4,
    )
    assert supports_owner_tp4_pd(NS(**fields), model, owner=cfg.pool, **checks)
    fields.update(disable_overlap_schedule=False, max_running_requests=256)
    assert supports_owner_tp4_pd(NS(**fields), model, owner=cfg.pool, **checks)
    assert not supports_owner_tp_pd_mtp(NS(**fields), model, **checks)
    for change in (
        dict(tp_size=8),
        dict(attn_tp_size=1),
        dict(ep_size=4),
        dict(attn_dp_size=4),
        dict(disaggregation_mode="prefill"),
        dict(disable_overlap_schedule=None),
        dict(enable_two_batch_overlap=True),
        dict(disaggregation_decode_retraction_backup=None),
        dict(disaggregation_decode_retraction_backup="host_pool"),
        dict(disaggregation_decode_retraction_backup="none"),
        dict(disaggregation_decode_allocation_policy="prefill_complete"),
        dict(speculative_algorithm="EAGLE"),
        dict(speculative_draft_model_path="draft"),
        dict(page_size=256),
        dict(dcp_size=4),
    ):
        assert not supports_owner_tp4_pd(
            NS(**{**fields, **change}), model, owner=cfg.pool, **checks
        )
    for name in checks:
        assert not supports_owner_tp4_pd(
            NS(**fields), model, owner=cfg.pool, **{**checks, name: False}
        )


@pytest.fixture
def owner_queue(srt, request):
    """Run v0.5.22's FIFO loop with CPU rows and no network or device allocator."""
    import logging
    from http import HTTPStatus
    from unittest.mock import Mock
    from sglang.srt.ulacache.pd_owner_queue_bindings import bind_native_owner_pd_queues
    from ulacache.transfer.receive_window import (
        PinnedRecordReceiveWindow,
        ReceivePageAllocator,
    )

    degree, capacity = getattr(request, "param", (4, 512))
    leases = ReceivePageAllocator(capacity // 64)
    pending = {}

    def reserve(room, pages, record_count):
        pending[room] = (leases.reserve(room, len(pages)), pages.tolist(), record_count)

    def free(pages):
        for room, item in list(pending.items()):
            if set(item[1]) <= set(pages):
                leases.release(item[0], transport_quiesced=True)
                del pending[room]

    def publish(room):
        lease, _, count = pending.pop(room)
        leases.release(lease, transport_quiesced=True)
        return count

    class Window(NS):
        available_records = PinnedRecordReceiveWindow.available_records

    window = Window(
        rank=2,
        degree=degree,
        page_size=64,
        reserve=reserve,
        logical_pages_freed=free,
        transfer_pages=lambda r: pending[r][0].pages,
        record_capacity=capacity,
        pages=leases,
        publish=publish,
    )
    pool = NS(
        flowkv_rank=2,
        _flowkv_storage_size=degree,
        allocation_page_size=degree * 64,
        page_size=64,
        pd_receive_window=window,
    )

    class Allocator:
        _kvcache = pool
        page_size = pool.allocation_page_size
        budget = 10000

        def available_size(self):
            return self.budget

        def prealloc_fits(self, tree, full, swa, *, full_budget_tokens, **kwargs):
            return full <= full_budget_tokens

        def prealloc_ceiling_fits(self, full, swa):
            return True

        def translate_kv_indices_for_transfer(self, rows):
            return rows

        def get_kvcache(self):
            return pool

        def _release_page_ids(self, *ids):
            pass

    disagg = NS(
        disaggregation_mode="decode",
        disaggregation_decode_retraction_backup=(
            "recompute" if degree == 4 else "cpu_tensor"
        ),
        disaggregation_decode_allocation_policy="early",
        disaggregation_decode_host_receive_threshold=1.0,
        disaggregation_decode_enable_radix_cache=degree == 8,
    )
    utils = functions(
        srt / "utils/common.py",
        "ceil_align",
        "ceil_div",
        "get_num_new_pages",
        torch=torch,
    )
    methods = (
        "add",
        "_init_receiver",
        "_submit_prefill_recompute",
        "_send_kv_metadata",
        "pop_preallocated",
        "_allocatable_token_budgets",
        "_prealloc_decode_reserve",
        "_required_admission_tokens",
        "_prealloc_reservation_fits",
        "_pre_alloc_fill_len",
        "_rebootstrap_prefill_len",
        "_required_alloc_tokens",
        "_need_space_for_single_req",
        "_active_reserved_tokens",
        "_active_req_count",
        "_check_if_req_exceed_kv_capacity",
        "_prealloc_kv_lens",
        "_prealloc_required_tokens",
    )
    native = functions(
        srt / "disaggregation/decode.py",
        *methods,
        scope="DecodePreallocQueue",
        secrets=NS(randbits=lambda _: 11),
        transfer_room=functions(
            srt / "disaggregation/utils.py", "transfer_room"
        ).transfer_room,
        KVPoll=NS(Failed=0),
        _is_fake_transfer=lambda _: False,
        KVTransferDestination=NS(HOST="host"),
        torch=torch,
        _is_npu=False,
        get_disagg=lambda: disagg,
        get_memory=lambda: NS(disable_radix_cache=degree == 4),
        ensure_mamba_capacity=lambda *_: True,
        CLIP_MAX_NEW_TOKEN=4096,
        StateType=Mock(DSA="DSA"),
        FINISH_ABORT=Exception,
        ceil_align=utils.ceil_align,
        get_num_new_pages=utils.get_num_new_pages,
        kv_to_page_indices=functions(
            srt / "mem_cache/common.py", "kv_to_page_indices"
        ).kv_to_page_indices,
        logger=logging.getLogger(__name__),
        HTTPStatus=HTTPStatus,
        prepare_abort=Mock(),
    )
    NativeQueue = type(
        "NativeQueue", (), {name: getattr(native, name) for name in methods}
    )

    class Queue(NativeQueue):
        def __init__(self, requests, allocator, draft):
            self.token_to_kv_pool_allocator = allocator
            self.token_to_kv_pool = pool
            self.disagg = disagg
            self.kv_manager = NS(
                kv_args=NS(state_types=["DSA"], page_size=64),
                attn_tp_rank=2,
                attn_tp_size=degree,
                enable_deferred_decode_kv_release=True,
            )
            self.transfer_queue = NS(
                enable_deferred_kv_release=True, queue=[], enable_staging=False
            )
            self._num_published_destinations = 0
            self.pp_size = 1
            self.queue = []
            self.retracted_queue = []
            self.num_reserved_decode_tokens = 512
            self.tree_cache = Mock()
            self.scheduler = NS(
                enable_priority_scheduling=False,
                enable_hisparse=False,
                enable_lora=False,
                enable_decode_hicache=False,
                last_batch=None,
                waiting_queue=[],
                running_batch=NS(reqs=[]),
                output_streamer=Mock(),
            )
            self._resolve_pending_reqs = self._update_handshake_waiters = Mock()
            self._uses_swa_tail_prealloc = self._uses_swa_reservation = lambda: False
            self._hicache_pending_restore_tokens = lambda: 0
            self._radix_full_evictable = lambda: 0
            self.req_to_metadata_buffer_idx_allocator = NS(
                available_size=lambda: 2, alloc=lambda: 1
            )
            row_width = max(4608, capacity)
            self.req_to_token_pool = NS(
                available_size=lambda: 2,
                req_to_token=torch.arange(
                    512, 512 + 2 * row_width, dtype=torch.int32
                ).view(2, -1),
            )
            self.allocations = []

        def _pre_alloc(self, req, prefix_indices, prefix_len, total_prefix_len):
            self.allocations.append(req.bootstrap_room)
            self.token_to_kv_pool_allocator.budget -= self._required_alloc_tokens(
                fill_len=self._pre_alloc_fill_len(req), prefix_len=prefix_len
            )

        def _send_kv_metadata(self, request, rows, page, states, **kwargs):
            assert page == 64
            if getattr(request, "is_rebootstrap", False):
                return super()._send_kv_metadata(request, rows, page, states, **kwargs)
            assert (
                self._transfer_page_indices(request, rows, page).tolist()
                == states[0][kwargs.get("decode_prefix_len", 0) // page :].tolist()
            )
            return states[0].tolist()

    class Transfer:
        def _commit_transfer_to_req(self, request):
            native_commit = functions(
                srt / "disaggregation/decode.py",
                "_commit_transfer_to_req",
                transfer_room=functions(
                    srt / "disaggregation/utils.py", "transfer_room"
                ).transfer_room,
                _is_fake_transfer=lambda _: False,
            )
            return native_commit._commit_transfer_to_req(self, request)

        def _defer_release(self, request):
            self._deferred_releases = [(request, 0, 60, 1, 4)]

    bind_native_owner_pd_queues(
        Queue, Transfer, Allocator, dsa_state_type="DSA", target_only=degree == 4
    )
    draft = None
    if degree == 8:
        # Keep the TP8 registration path and supply one CPU draft bank.
        kv, index = (
            torch.empty(64 * 656, dtype=torch.uint8),
            torch.empty(8448, dtype=torch.uint8),
        )
        window.add_index_page_banks = Mock()
        window.add_sidecar_record_banks = Mock()
        draft = NS(
            page_size=64,
            layer_num=1,
            kv_buffer=[kv],
            index_key_cache=NS(buffer=[index]),
            get_contiguous_buf_infos=lambda: (
                [kv.data_ptr()],
                [kv.nbytes],
                [kv.nbytes],
            ),
            get_state_buf_infos=lambda: ([index.data_ptr()], [index.nbytes], [8448]),
        )
    return Queue(None, Allocator(), draft), Transfer, native.prepare_abort


def test_tp4_queue_maps_state_and_defers_release(owner_queue):
    import numpy as np
    from sglang.srt.ulacache.pd_owner_receive_bindings import (
        retire_native_owner_receive_pages,
    )

    queue, Transfer, _ = owner_queue
    Queue = type(queue)
    alloc = queue.token_to_kv_pool_allocator
    pool = queue.token_to_kv_pool
    leases = pool.pd_receive_window.pages
    with pytest.raises(ValueError, match="draft"):
        Queue(None, alloc, object())
    pool.flowkv_rank = 3
    with pytest.raises(RuntimeError, match="rank"):
        Queue(None, alloc, None)
    pool.flowkv_rank = 2
    assert queue._allocatable_token_budgets() == 10000
    request = NS(req=NS(bootstrap_room=13, kv=NS(cache_protected_len=0)))
    rows = torch.arange(256, 385)
    state = [np.array([4, 5, 6], dtype=np.int32)]
    for invalid in ([np.array([4, 6, 5], dtype=np.int32)], [state[0].astype(np.int64)]):
        with pytest.raises(ValueError):
            queue._send_kv_metadata(request, rows, 256, invalid)
        assert leases.available_pages == 8
    pool.flowkv_rank = 1
    with pytest.raises(ValueError):
        queue._send_kv_metadata(request, rows, 256, state)
    pool.flowkv_rank = 2
    assert queue._send_kv_metadata(request, rows, 256, state) == [0, 1, 2]
    transfer = Transfer()
    transfer._defer_release(request)
    assert transfer._deferred_releases[0][2] == float("inf")
    assert transfer._deferred_releases[0][-1] == 4
    with pytest.raises(RuntimeError):
        retire_native_owner_receive_pages(pool, [1], transport_quiesced=False)
    assert leases.available_pages == 5
    alloc._release_page_ids(torch.tensor([1]))
    assert leases.available_pages == 8


def pending_prompt(room, length=4096):
    return NS(
        waiting_for_input=True,
        is_rebootstrap=False,
        req=NS(
            rid=str(room),
            bootstrap_room=room,
            kv=NS(req_pool_idx=room - 1),
            origin_input_ids=range(length),
            output_ids=[],
            finished_reason=None,
            return_logprob=False,
            sampling_params=NS(max_new_tokens=128),
        ),
    )


@pytest.mark.parametrize("owner_queue", [(4, 4096)], indirect=True)
@pytest.mark.parametrize("reserve,required", [(16, 4224), (512, 4608)])
def test_pd_decode_budget_independent_of_receive_pages(owner_queue, reserve, required):
    queue, _, abort = owner_queue
    queue.num_reserved_decode_tokens = reserve
    window = queue.token_to_kv_pool.pd_receive_window
    prompt = pending_prompt(1)
    queue.queue = [prompt]
    # Fresh prompts keep the full 512-token reserve even for 128 outputs.
    queue.token_to_kv_pool_allocator.budget = required - 1
    assert queue.pop_preallocated() == ([], [])
    assert not queue.allocations and window.available_records == 4096
    queue.token_to_kv_pool_allocator.budget = required
    assert queue.pop_preallocated() == ([prompt], [])
    assert window.available_records == 0
    window.minimum_prompt_tokens = 4096
    assert queue._check_if_req_exceed_kv_capacity(pending_prompt(2, 4095).req)
    assert not queue._check_if_req_exceed_kv_capacity(pending_prompt(2).req)
    # Even after all leases drain, a 4097-row transfer cannot fit.
    assert queue._check_if_req_exceed_kv_capacity(pending_prompt(2, 4097).req)
    assert abort.call_args.kwargs["status_code"] == 400


@pytest.mark.parametrize("owner_queue", [(4, 6144)], indirect=True)
@pytest.mark.parametrize("length", [4096, 2049])
def test_pd_rechecks_window_before_each_allocation(owner_queue, length):
    queue, _, _ = owner_queue
    window = queue.token_to_kv_pool.pd_receive_window
    a, b = pending_prompt(1), pending_prompt(2, length)
    queue.queue = [a, b]
    assert queue.pop_preallocated() == ([a], [])
    assert window.available_records == 2048
    assert queue.pop_preallocated() == ([], [])
    assert queue.queue == [b] and queue.allocations == [1]
    assert window.publish(1) == 4096
    assert queue.pop_preallocated() == ([b], [])
    assert queue.allocations == [1, 2] and not queue.queue
    assert window.available_records == 6144 - ((length + 63) // 64) * 64


@pytest.mark.parametrize("owner_queue", [(4, 4160)], indirect=True)
def test_pd_tail_uses_transfer_page_not_allocation_superpage(owner_queue):
    queue, _, _ = owner_queue
    a, b = pending_prompt(1), pending_prompt(2, 1)
    queue.queue = [a, b]
    assert queue.pop_preallocated() == ([a, b], [])
    assert queue.token_to_kv_pool.pd_receive_window.available_records == 0


@pytest.mark.parametrize("owner_queue", [(8, 512)], indirect=True)
def test_pd_tp8_only_charges_uncached_pages_and_unlocks_on_wait(owner_queue):
    queue, _, _ = owner_queue
    window = queue.token_to_kv_pool.pd_receive_window
    a, b = pending_prompt(1), pending_prompt(2)
    queue.queue = [a, b]

    def match(req):
        req.lock = req.rid
        return NS(
            prefix_indices=range(3584),
            l1_prefix_len=3584,
            decode_prefix_len=3584,
            restore_token_count=0,
        )

    queue._match_prefix_and_lock = match
    assert not queue._check_if_req_exceed_kv_capacity(a.req)
    assert queue.pop_preallocated() == ([a], [])
    assert queue.allocations == [1] and window.available_records == 0
    queue.tree_cache.unlock.assert_called_once_with(b.req.rid)
    assert b.req.lock is None
    assert window.publish(1) == 512
    assert queue.pop_preallocated() == ([b], [])


@pytest.mark.parametrize("owner_queue", [(8, 512)], indirect=True)
@pytest.mark.parametrize("hit", [0, 3072])
def test_pd_tp8_rejects_impossible_suffix_and_admits_next(owner_queue, hit):
    from unittest.mock import Mock

    queue, _, abort = owner_queue
    big, small = pending_prompt(1), pending_prompt(2, 256)
    receiver = big.kv_receiver = Mock()
    big.req.kv.holds_mamba = False
    queue.queue = [big, small]
    queue.pending_reqs = [big]

    def match(req):
        n = hit if req is big.req else 0
        req.lock = req.rid if n else None
        return NS(
            prefix_indices=range(n),
            l1_prefix_len=n,
            decode_prefix_len=n,
            restore_token_count=0,
        )

    queue._match_prefix_and_lock = match
    assert queue.pop_preallocated() == ([small], [big])
    assert not queue.pending_reqs and not queue.queue
    assert queue.allocations == [2] and big.req.lock is None
    assert queue.tree_cache.unlock.call_count == int(hit > 0)
    assert abort.call_args.kwargs["status_code"] == 400
    queue.scheduler.output_streamer.stream_output.assert_called_once_with(
        [big.req], False
    )
    receiver.ensure_abort_notified.assert_called_once_with()
    receiver.abort.assert_not_called()
    receiver.clear.assert_called_once_with()
    assert queue.token_to_kv_pool.pd_receive_window.available_records == 256
    assert queue.pop_preallocated() == ([], [])


def test_tp4_recompute_requires_bound_receiver(srt, owner_queue):
    from unittest.mock import Mock

    queue, _, _ = owner_queue
    pool = queue.token_to_kv_pool
    worker = NS(
        get_memory_pool=lambda: (None, queue.token_to_kv_pool_allocator),
        is_hybrid_swa=False,
    )
    resolver = functions(
        srt / "mem_cache/kv_cache_builder.py",
        "resolve_decode_retraction_backup",
        get_disagg=lambda: queue.disagg,
        get_context=Mock(),
        get_memory=lambda: NS(enable_unified_memory=False, hicache_ratio=2),
    ).resolve_decode_retraction_backup
    with pytest.raises(ValueError, match="bound"):
        resolver(tp_worker=worker)
    pool._ulacache_recompute_on_retract = True
    assert resolver(tp_worker=worker) == "recompute"
    queue.disagg.disaggregation_mode = "prefill"
    with pytest.raises(ValueError, match="bound"):
        resolver(tp_worker=worker)


@pytest.mark.parametrize("owner_queue", [(4, 4224), (8, 4224)], indirect=True)
def test_only_tp4_owner_recompute_caps_the_decode_reserve(owner_queue):
    queue, _, _ = owner_queue
    req = pending_prompt(1, 4098).req
    req.pd_rebootstrap_in_progress = True
    req.output_ids = range(254)
    req.sampling_params.max_new_tokens = 256

    # A prefix credit of 256 plus 4096 allocated slots leaves two more
    # positions. Retractable KV must not erase the boundary replay reserve.
    def required():
        return queue._required_admission_tokens(req, 4096, 256, 512)

    if queue._owner_receive_window.degree == 8:
        assert required() == 4096 + 512
        return
    assert required() == 4096 + 2
    queue.disagg.disaggregation_decode_retraction_backup = "cpu_tensor"
    assert required() == 4096 + 512
    queue.disagg.disaggregation_decode_retraction_backup = "recompute"
    queue._owner_receive_window = None
    assert required() == 4096 + 512


@pytest.mark.parametrize(
    "owner_queue,prompt,output,emitted,available,required",
    [
        ((4, 4224), 4096, 128, 1, 4608, 4224),
        ((4, 4224), 4096, 128, 65, 4608, 4352),
        ((4, 4224), 4096, 128, 127, 4608, 4352),
        ((4, 40960), 32768, 8192, 8191, 41216, 40960),
        ((4, 104448), 102400, 2048, 2047, 104704, 104448),
    ],
    indirect=["owner_queue"],
)
def test_tp4_retract_recomputes_prefix_and_replays_boundary(
    srt, owner_queue, prompt, output, emitted, available, required, monkeypatch
):
    """Execute release, add, admission, send, leader dispatch and commit on CPU."""
    from unittest.mock import Mock

    queue, Transfer, _ = owner_queue
    pool = queue.token_to_kv_pool
    pool._ulacache_recompute_on_retract = True
    pool.device = "cpu"
    allocator = queue.token_to_kv_pool_allocator
    allocator.budget = available
    window = pool.pd_receive_window
    req = pending_prompt(1, prompt).req
    generated = [100 + i % 800 for i in range(emitted)]
    req.output_ids = generated.copy()
    req.seqlen = prompt + emitted
    req.time_stats = Mock()
    req.kv.holds_kv = False
    req.retraction_count = 0
    req.input_embeds = req.lora_id = req.multimodal_inputs = None
    req.return_sampling_mask = req.return_logprob = True
    req.pd_rebootstrap_forced_output_id = None
    req.offload_kv_cache = functions(
        srt / "mem_cache/flowkv_owner_index.py", "cpu_copy"
    ).cpu_copy
    req.sampling_params = Mock(max_new_tokens=output)
    req.bootstrap_host, req.bootstrap_port, req.disagg_prefill_dp_rank = (
        "127.0.0.1",
        8998,
        0,
    )
    req.priority = req.extra_key = req.cache_salt = req.routing_key = None
    batch_path = srt / "managers/schedule_batch.py"
    native_req = functions(batch_path, "reset_for_retract", "build_rebootstrap_payload")
    req.reset_for_retract = lambda: native_req.reset_for_retract(req)
    req.build_rebootstrap_payload = lambda: native_req.build_rebootstrap_payload(req)
    events = []
    device = NS(synchronize=lambda _: events.append("sync"))
    backup = functions(
        srt / "mem_cache/common.py",
        "backup_kv_cache",
        torch=NS(get_device_module=lambda _: device),
        dsv4_needs_rebootstrap=lambda _: False,
    ).backup_kv_cache
    release = functions(
        batch_path,
        "release_req",
        scope="module",
        get_disagg=lambda: queue.disagg,
        backup_kv_cache=backup,
        release_kv_cache=lambda *a, **kw: events.append("release"),
        envs=NS(SGLANG_RETRACT_DECODE_STEPS=NS(get=lambda: 1)),
        evict_from_tree_cache=Mock(),
    ).release_req
    assert release(
        req=req,
        remaing_req_count=1,
        req_to_token_pool=queue.req_to_token_pool,
        token_to_kv_pool_allocator=allocator,
        tree_cache=queue.tree_cache,
        hisparse_coordinator=None,
    )
    assert events == ["sync", "release"] and req.retraction_count == 1
    receiver = Mock()

    queue.gloo_group = object()
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock())

    def create(req, is_rebootstrap):
        entry = NS(
            glm_tp4=True,
            c4_rebootstrap_room=987,
            req=req,
            kv_receiver=receiver,
            is_rebootstrap=is_rebootstrap,
            waiting_for_input=True,
        )
        queue.queue.append(entry)
        return entry

    queue._create_receiver_and_enqueue = create
    queue._resolve_prefill_dp_rank = lambda _: 0
    queue.add(req, is_retracted=True)
    receiver.init.assert_called_once_with(0)
    assert not queue.retracted_queue and queue.queue[0].is_rebootstrap
    assert req.output_ids == generated[:-1]
    assert req.pd_rebootstrap_forced_output_id == generated[-1]
    follower = pending_prompt(2, 64)
    queue.queue.append(follower)

    # Use the upstream leader election. Only rank 0 may submit /generate.
    submit = functions(
        srt / "disaggregation/common/conn.py", "submit_prefill_recompute"
    ).submit_prefill_recompute
    executor = Mock()

    def dispatch(receiver, payload):
        assert receiver.send_metadata.called
        for rank in range(4):
            mgr = NS(
                attn_tp_rank=rank,
                attn_cp_rank=0,
                pp_rank=0,
                _resolve_rebootstrap_prefill_url=lambda _: "http://localhost:31000",
                _ensure_prefill_recompute_executor=lambda: executor,
                _run_prefill_recompute=Mock(),
            )
            submit(mgr, receiver, payload)

    queue.kv_manager.submit_prefill_recompute = dispatch
    assert queue._prealloc_required_tokens(req)[0] == required
    allocator.budget = required - 1
    assert queue.pop_preallocated() == ([], [])
    assert not queue.allocations and window.available_records == window.record_capacity
    executor.submit.assert_not_called()
    allocator.budget = available
    entry = queue.queue[0]
    assert queue.pop_preallocated() == ([entry], [])
    assert queue.queue == [follower]
    allocated = available - allocator.budget
    assert queue._required_admission_tokens(req, allocated, 0, 0) == required
    assert req.sampling_params.max_new_tokens == output
    executor.submit.assert_called_once()
    payload = executor.submit.call_args.args[-1]
    assert payload["input_ids"] == list(range(prompt)) + generated[:-1]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert payload["bootstrap_room"] == 987 and req.bootstrap_room == 1
    assert payload["rid"].endswith("-c4-000000000000000b")
    pages, _, states = receiver.send_metadata.call_args.args
    assert len(pages) == (prompt + emitted - 1 + 63) // 64
    assert pages.tolist() == states[0].tolist()
    assert window.available_records == window.record_capacity - 64 * len(pages)

    # The prefill handoff (999) must not replace or re-score an emitted token.
    transfer = Transfer()
    transfer.scheduler = NS(
        disagg_decode_prealloc_queue=queue, kv_checksum_computer=None
    )
    transfer.spec_algorithm = NS(is_none=lambda: True)
    transfer._commit_hicache_local_restore_to_req = Mock()
    buf = (
        torch.tensor([999]),
        torch.zeros(7, dtype=torch.int64),
        *([None] * 11),
        torch.tensor([987]),
    )
    transfer.metadata_buffers = NS(get_buf=lambda _: buf)
    transfer._commit_transfer_to_req(entry)
    assert req.output_ids == generated and req.pd_rebootstrap_forced_output_id is None
    assert window.available_records == window.record_capacity
    receiver.clear.assert_called_once_with()

    # Also exercise the native non-speculative handoff to the next Decode step.
    prebuilt = functions(
        srt / "disaggregation/decode_schedule_batch_mixin.py",
        "prepare_for_prebuilt",
        "process_prebuilt",
        torch=torch,
        ForwardMode=NS(PREBUILT=1),
        SamplingBatchInfo=Mock(),
        is_pin_memory_available=lambda _: False,
        checkpoint_kv_cache=Mock(),
        RelayPayload=NS,
    )
    req.extend_len = len(payload["input_ids"])
    req.grammar = None
    batch = NS(
        reqs=[req],
        req_to_token_pool=queue.req_to_token_pool,
        device="cpu",
        return_logprob=False,
        model_config=NS(vocab_size=1000),
        tree_cache=queue.tree_cache,
        spec_algorithm=NS(build_disagg_draft_input=lambda *_: None),
    )
    future_map = Mock()
    prebuilt.prepare_for_prebuilt(batch)
    prebuilt.process_prebuilt(batch, future_map)
    assert batch.seq_lens.tolist() == [prompt + emitted - 1]
    assert not req.pd_rebootstrap_in_progress and not req.is_retracted
    future_map.stash.assert_called_once()
    assert future_map.stash.call_args.args[1].bonus_tokens.tolist() == generated[-1:]
    # Once the recovered request finishes, the next FIFO entry can proceed.
    allocator.budget = available
    assert queue.pop_preallocated() == ([follower], [])
    executor.submit.assert_called_once()


@pytest.mark.parametrize("owner_queue", [(4, 4096)], indirect=True)
def test_tp4_recompute_refuses_unsafe_or_oversized_restore(srt, owner_queue):
    queue, _, _ = owner_queue
    pool = queue.token_to_kv_pool
    pool._ulacache_recompute_on_retract = True
    backup = functions(srt / "mem_cache/common.py", "backup_kv_cache").backup_kv_cache
    for change in (
        dict(input_embeds=[1]),
        dict(lora_id="adapter"),
        dict(multimodal_inputs=[1]),
        dict(seqlen=4098),
    ):
        req = NS(
            **dict(
                dict(
                    input_embeds=None, lora_id=None, multimodal_inputs=None, seqlen=4097
                ),
                **change,
            )
        )
        assert not backup(
            req, None, None, queue.token_to_kv_pool_allocator, "recompute"
        )


def test_pd_evidence_requires_matching_attempts_on_all_ranks(tmp_path):
    check = runpy.run_path(str(SCRIPTS / "validation/glm53_h20.py"))["pd_publications"]
    (tmp_path / "pd").mkdir()

    def write(rank, attempts):
        events = [
            json.dumps(
                dict(
                    room=11,
                    rank=rank,
                    owners=4,
                    draft=False,
                    published_before_commit=True,
                    source="mooncake_owner_window",
                    retraction_count=n,
                    rebootstrap=n > 0,
                    received_records=count,
                )
            )
            for n, count in attempts
        ]
        (tmp_path / "pd" / f"receive.rank{rank}.jsonl").write_text("\n".join(events))

    history = [(0, 4096), (1, 4096), (2, 4161)]
    for rank in range(4):
        write(rank, history[:1])
    with pytest.raises(ValueError, match="No four-rank"):
        check(tmp_path, require_recompute=True)
    for rank in range(4):
        write(rank, history)
    assert len(check(tmp_path, require_recompute=True)) == 3
    for invalid in (
        history[:2],
        history[1:],
        history + history[-1:],
        history[:2] + [(2, 4162)],
        history[:2] + [(2, 4095)],
    ):
        write(2, invalid)
        with pytest.raises(ValueError):
            check(tmp_path, require_recompute=True)


def test_pd_state_compaction_preserves_global_layer_ids(srt):
    from sglang.srt.ulacache.pd_record_adapter import bind_native_pd_state_compaction

    adapter = NS(setup_state_kv_args=lambda *args, **kwargs: None)
    sender, receiver = NS(), NS()
    bind_native_pd_state_compaction(adapter, "DSA", sender, receiver)
    for endpoint in (sender, receiver):
        fields = NS(
            state_types=["DSA"],
            state_data_lens=[[8448, 8448, 0, 0, 8448]],
            state_data_ptrs=[[111, 222, 0, 0, 333]],
            state_item_lens=[[8448, 8448, 0, 0, 8448]],
            state_layer_ids=[[]],
        )
        endpoint.setup_state_kv_args(fields, NS(layer_num=5, start_layer=0))
        assert fields.state_layer_ids == [[0, 1, 4]]
        assert fields.state_data_ptrs == [[111, 222, 333]]
        assert fields.state_item_lens == [[8448] * 3]


def test_comparison_requires_replay_and_matching_prefix(tmp_path):
    compare = runpy.run_path(str(SCRIPTS / "validation/glm53_h20.py"))["compare"]
    left, right = tmp_path / "plain", tmp_path / "serve"
    for folder in (left, right):
        (folder / "trace").mkdir(parents=True)
        report = dict(
            warmup_tokens=0,
            retracts=0,
            results=[dict(ids=[1, 2])],
            inputs=[dict(input_ids=[7, 8])],
        )
        (folder / "result.json").write_text(json.dumps(report))
        for i in range(2):
            torch.save(
                dict(
                    length=2 + i,
                    logits=torch.tensor([1.0, 2.0]),
                    graph=bool(i),
                    topk=torch.tensor([[0, 1, -1]]) if i else None,
                ),
                folder / f"trace/step{i}.pt",
            )
    assert compare(left, right, atol=0, rtol=0)["steps"] == 2
    step = right / "trace/step1.pt"
    value = torch.load(step, weights_only=True)
    for field, corrupt in (
        ("graph", False),
        ("logits", torch.tensor([1.0, float("nan")])),
        ("topk", torch.tensor([[0, 2, -1]])),
    ):
        torch.save({**value, field: corrupt}, step)
        with pytest.raises(ValueError):
            compare(left, right, atol=0, rtol=0)
