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


def functions(path, *names, **namespace):
    """Execute the actual small methods without initializing CUDA or the model."""
    tree = ast.parse(path.read_text())
    selected = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names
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
            ("--context-length", "4608"),
            ("--cuda-graph-backend-decode", "full"),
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
    assert not supports_owner_tp_pd_mtp(NS(**fields), model, **checks)
    for change in (
        dict(tp_size=8),
        dict(attn_tp_size=1),
        dict(ep_size=4),
        dict(attn_dp_size=4),
        dict(disaggregation_mode="prefill"),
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


def test_tp4_queue_maps_state_and_defers_release(srt):
    import numpy as np
    from sglang.srt.ulacache.pd_owner_queue_bindings import bind_native_owner_pd_queues
    from sglang.srt.ulacache.pd_owner_receive_bindings import (
        retire_native_owner_receive_pages,
    )
    from ulacache.transfer.receive_window import ReceivePageAllocator

    leases = ReceivePageAllocator(8)
    pending = {}

    def reserve(room, pages, record_count):
        pending[room] = (leases.reserve(room, len(pages)), pages.tolist(), record_count)

    def free(pages):
        for room, item in list(pending.items()):
            if set(item[1]) <= set(pages):
                leases.release(item[0], transport_quiesced=True)
                del pending[room]

    window = NS(
        rank=2,
        degree=4,
        page_size=64,
        reserve=reserve,
        logical_pages_freed=free,
        transfer_pages=lambda r: pending[r][0].pages,
        available_records=512,
    )
    pool = NS(
        flowkv_rank=2,
        _flowkv_storage_size=4,
        allocation_page_size=256,
        page_size=64,
        pd_receive_window=window,
    )

    class Allocator:
        _kvcache = pool
        page_size = 256

        def get_kvcache(self):
            return pool

        def _release_page_ids(self, *ids):
            pass

    class Queue:
        def __init__(self, requests, allocator, draft):
            self.token_to_kv_pool_allocator = allocator
            self.token_to_kv_pool = pool
            self.kv_manager = NS(
                kv_args=NS(state_types=["DSA"], page_size=64),
                attn_tp_rank=2,
                attn_tp_size=4,
                enable_deferred_decode_kv_release=True,
            )
            self.transfer_queue = NS(enable_deferred_kv_release=True)

        def _allocatable_token_budgets(self):
            return 10000

        def _send_kv_metadata(self, request, rows, page, states):
            assert page == 64
            assert (
                self._transfer_page_indices(request, rows, page).tolist()
                == states[0].tolist()
            )
            return states[0].tolist()

    class Transfer:
        def _commit_transfer_to_req(self, request):
            pass

        def _defer_release(self, request):
            self._deferred_releases = [(request, 0, 60, 1, 4)]

    bind_native_owner_pd_queues(
        Queue, Transfer, Allocator, dsa_state_type="DSA", target_only=True
    )
    alloc = Allocator()
    with pytest.raises(ValueError, match="draft"):
        Queue(None, alloc, object())
    pool.flowkv_rank = 3
    with pytest.raises(RuntimeError, match="rank"):
        Queue(None, alloc, None)
    pool.flowkv_rank = 2
    queue = Queue(None, alloc, None)
    assert queue._allocatable_token_budgets() == 512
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
