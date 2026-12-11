"""CPU checks at the pinned framework's model config and compressor boundaries."""

import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def framework(monkeypatch):
    root = os.getenv("HISPARSE_NATIVE_SOURCE_ROOT")
    if not root:
        pytest.skip("Set HISPARSE_NATIVE_SOURCE_ROOT to patched SGLang v0.5.22")
    package = ModuleType("sglang")
    package.__path__ = [str(Path(root) / "python/sglang")]
    monkeypatch.setitem(sys.modules, "sglang", package)
    return Path(package.__path__[0]) / "srt"


@pytest.mark.parametrize("filename,adapter", [
    ("glm-5.2-fp8.json", "dsa"),
    ("deepseek-v4-flash.json", "paged"),
])
def test_checkpoint_profiles(framework, filename, adapter):
    from sglang.srt.ulacache.model_configuration import load_model_configuration

    directory = Path(__file__).resolve().parents[2] / "configs/models"
    config = load_model_configuration(directory / filename)
    assert config.framework_release == "v0.5.22"
    assert config.adapter == adapter and config.pool.storage_owner_count == 1
    if adapter == "paged":
        assert config.pool.managed_compression_ratios == (4,)
        assert config.pool.host_full_token_capacity > 0
    else:
        assert config.pool.native_attention_backend == "flashmla_sparse"
        assert config.pool.host_record_capacity > 0


@pytest.mark.parametrize("ratio,indexer,managed", [(4, False, True), (4, True, False), (128, False, False)])
def test_compressor_write_destinations(framework, monkeypatch, ratio, indexer, managed):
    # Replace CUDA imports and the final kernel launch. Run the actual worker
    # dispatch to check which buffer, addresses, and publication it chooses.
    from unittest.mock import Mock

    def stub(name, **attrs):
        mod = ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    base = "sglang.kernels.ops.attention.dsv4"
    stub("sglang.kernels.jit.utils", is_hip_runtime=lambda: False)
    stub(base, CompressorDecodePlan=tuple, CompressorPrefillPlan=list,
         compress_forward=Mock(), compress_norm_rope_store=Mock())
    stub(base + ".kv_layout", KVLayout=SimpleNamespace(V4="v4"))
    stub(base + ".unified_kv_kernels.env_gate", is_unified_kv_fp8=lambda: False,
         is_unified_kv_triton=lambda: False)
    stub("sglang.srt.environ", envs=Mock())
    module = runpy.run_path(str(framework / "layers/attention/dsv4/compressor_v2.py"))
    interface = module["NativeFusedSparseCacheAdapter"]
    pool = Mock(spec=interface)
    pool.uniform_fp8 = False
    pool.manages_native_sparse_tier.side_effect = lambda layer, tier: tier == 4
    native, staging = torch.zeros(128, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)
    logical = torch.tensor([65, 0, 91])
    pool.layer_mapping = [(ratio, 0, object())]
    pool.get_extra_key_buffer = pool.get_index_k_with_scale_buffer = Mock(return_value=native)
    pool.get_index_k_page_size = pool.get_extra_key_page_size = Mock(return_value=64)
    pool.get_extra_key_layout = Mock(return_value="v4")
    pool.reserve_compressed_write.return_value = (staging, torch.tensor([1, 2, 3]))
    backend = module["CompressorBackendMixin"]()
    backend.token_to_kv_pool = pool
    backend.enable_deepseek_v4_fp4_indexer = False
    backend._get_out_loc = lambda tier: logical
    backend._forward_compress_all_in_one = Mock()
    batch = Mock()
    batch.forward_mode.is_idle.return_value = False
    compressor = Mock(ratio=ratio, is_in_indexer=indexer)
    backend.forward_unified(None, batch, 0, compressor)
    args = backend._forward_compress_all_in_one.call_args.kwargs
    if managed:
        pool.reserve_compressed_write.assert_called_once_with(0, logical)
        assert args["out_loc"].tolist() == [1, 0, 3]
        assert args["kv_cache"].data_ptr() == staging.data_ptr()
        pool.finish_native_fused_cache_write.assert_called_once_with(0)
    else:
        assert args["out_loc"] is logical
        assert args["kv_cache"].data_ptr() == native.data_ptr()
        pool.reserve_compressed_write.assert_not_called()
        pool.finish_native_fused_cache_write.assert_not_called()
