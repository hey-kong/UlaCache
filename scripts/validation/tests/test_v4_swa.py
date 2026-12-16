"""Resolve the PD launcher through the pinned runtime and size its real V4 pools."""

import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from ulacache.storage.v4_capacity import C4Capacity


@pytest.mark.parametrize(
    "role,ratio",
    [("prefill", None), ("receiver", None), ("receiver", 0.1), ("receiver", 0.3)],
)
def test_v4_swa_resolution_and_pool_bytes(tmp_path, monkeypatch, role, ratio):
    pytest.importorskip("sglang")
    from sglang.srt import runtime_context as rt
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.mem_cache.pool_host import base
    from sglang.srt.model_executor import pool_configurator as pools
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.ulacache.model_configuration import load_model_configuration
    from sglang.srt.ulacache.native_cache_admission import (
        install_native_paged_admission,
    )

    # Exercise the model override without downloading weights or requiring CUDA.
    ratios = [0, 0] + [4, 128] * 20 + [4]
    config = dict(
        architectures=["DeepseekV4ForCausalLM"],
        model_type="deepseek_v4",
        num_hidden_layers=len(ratios),
        compress_ratios=ratios,
        sliding_window=128,
        max_position_embeddings=1048576,
        head_dim=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
        index_topk=512,
        rope_scaling=None,
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    cli = runpy.run_path(str(Path(__file__).resolve().parents[2] / "v4_tp4.py"))
    for key in list(os.environ):
        if key.startswith("ULACACHE_C4_") or key == "IB_DEVICE":
            monkeypatch.delenv(key)
    argv = [role, "--dry-run", "--model-path", str(tmp_path)]
    argv += ["--max-running-requests", "256", "--input", "32768", "--output", "8192"]
    cmd, env = cli["launch"](cli["parse"](argv))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    if ratio is not None:
        cmd += ["--swa-full-tokens-ratio", str(ratio)]
    with patch("sglang.srt.arg_groups.serving_hook.get_device", return_value="cuda"):
        args = prepare_server_args(cmd[3:])
        ctx = rt.create_context(args, role="scheduler")
    with rt.use_context(ctx):
        schedule, graph = rt.get_schedule(), rt.get_exec().graph.cuda_graph_config
        assert schedule.swa_full_tokens_ratio == (0.1 if ratio is None else ratio)
        assert schedule._swa_full_tokens_ratio_explicitly_set is (ratio is not None)
        assert (
            not schedule.disable_overlap_schedule
            and not rt.get_exec().overlap.enable_two_batch_overlap
        )
        assert (
            rt.get_memory().disable_radix_cache and not rt.get_memory().enable_hisparse
        )
        assert (
            rt.get_parallel().attn_tp_size == 4 and schedule.max_running_requests == 256
        )
        assert graph.prefill.backend == "disabled" and schedule.page_size == 256
        assert rt.get_disagg().disaggregation_transfer_backend == "mooncake"
        cfg = model_config_of(args)
        parallel = rt.get_parallel()
        assert rt.get_model().kv_cache_dtype == "fp8_e4m3"
        assert schedule.mem_fraction_static == 0.85
        kvc = KVCacheConfigurator(
            device="meta",
            gpu_id=0,
            model=torch.nn.Identity(),
            model_config=cfg,
            server_args=args,
            attn_dp_size=parallel.attn_dp_size,
            pp_size=parallel.pp_size,
            pp_group=None,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_dtype_str=rt.get_model().kv_cache_dtype,
            model_dtype=cfg.dtype,
            page_size=schedule.page_size,
            sliding_window_size=cfg.window_size,
            spec_algorithm=SpeculativeAlgorithm.from_string(
                rt.get_spec().speculative_algorithm
            ),
            is_draft_worker=False,
            post_capture_kv_active=False,
            spec_aux_config=None,
            is_hybrid_swa=cfg.is_hybrid_swa,
            is_hybrid_swa_compress=cfg.is_hybrid_swa_compress,
            use_mla_backend=False,
            layer_info=NS(
                start_layer=0,
                end_layer=cfg.num_hidden_layers,
                num_effective_layers=cfg.num_hidden_layers,
                is_hybrid_swa_mtp_draft=False,
            ),
            forward_stream=None,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            memory_pool_config=None,
        )
        budget = 32 << 30  # synthetic post-load per-rank headroom
        if role == "prefill":
            planner = pools.create_memory_pool_configurator(kvc)
            assert planner.operator_swa_ratio is None
            assert (
                kvc.config_from_budget(budget).swa_max_total_num_tokens
                == planner.swa_cap_tokens
                > 0
            )
            return

        assert graph.decode.backend == "full" and graph.decode.max_bs == 256

        # Install admission on a test-local class, leaving other tests' planners intact.
        class Planner(pools.DSV4PoolConfigurator):
            pass

        monkeypatch.setattr(pools, "DSV4PoolConfigurator", Planner)
        install_native_paged_admission(load_model_configuration(cli["PROFILE"]).pool)
        planner = pools.create_memory_pool_configurator(kvc)
        assert planner.operator_swa_ratio == ratio
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
        monkeypatch.setattr(base, "ranks_per_host", lambda: 4)
        monkeypatch.setattr(base, "host_memory_budget_bytes", lambda **kw: budget)
        with rt.get_parallel().override(
            attn_tp_group=NS(cpu_group=object()),
            attn_tp_rank=0,
            world_group=NS(cpu_group=object()),
        ):
            if ratio is not None:
                assert planner.swa_cap_tokens is None
                with pytest.raises(ValueError, match="capped SWA"):
                    kvc.config_from_budget(budget)
                return
            # The native profiler sees 75 GiB before weights and 43.25 GiB
            # free afterwards. Resident allocations are already reflected here.
            assert "ULACACHE_C4_HBM_BYTES" not in env
            with (
                patch(
                    "sglang.srt.mem_cache.kv_cache_configurator.get_available_gpu_memory",
                    return_value=43.25,
                ) as free,
                patch.object(
                    C4Capacity, "plan", autospec=True, side_effect=C4Capacity.plan
                ) as plan,
            ):
                sizes = kvc._resolve_memory_pool_config(75)
            free.assert_called_once()
            geometry = plan.call_args.args[0]
            assert geometry.runtime_breakdown() == dict(
                slack=11520 << 20,
                graph=2 << 30,
                communication=1 << 30,
                remaining=8448 << 20,
            )
            with pytest.raises(ValueError, match="minimum device working set"):
                kvc.config_from_budget(1 << 30)
        assert sizes.max_running_requests == 256
        bound = kvc._ulacache_paged_configuration
        assert sizes.swa_max_total_num_tokens == planner.swa_cap_tokens > 0
        assert (
            sizes.full_max_total_num_tokens
            == bound.allocation_plan.usable_history_token_capacity(256)
        )
        assert bound.allocation_plan.memory_budget.device_bytes == budget
        assert (
            budget - (3 << 30)
            < bound.allocation_plan.memory_usage.device_bytes
            <= budget
        )
        charges = geometry.breakdown(
            bound.device_full_token_capacity, bound.host_full_token_capacity
        )
        _check_native_pool_bytes(kvc, sizes, charges)


def _check_native_pool_bytes(kvc, sizes, charges):
    # C4 storage is striped by UlaCache. The unmodified native pools can be
    # constructed on meta to compare their physical shapes, including guards.
    pool = kvc._build_token_to_kv_pool(
        sizes=kvc._derive_pool_sizes(config=sizes),
        is_dsa_model=False,
        is_dsv4_model=True,
        req_to_token_pool=NS(
            req_to_token=torch.empty((sizes.max_running_requests + 1, 0))
        ),
    )

    def nbytes(buffers):
        return sum(t.nbytes for t in buffers)

    states = pool.compress_state_pools + pool.indexer_compress_state_pools
    assert charges["swa_and_state"] == nbytes(pool.swa_kv_pool.kv_buffer) + nbytes(
        s.kv_score_buffer.kv_score for s in states if s
    )
    assert charges["index_keys"] == nbytes(
        pool.c4_indexer_kv_pool.index_k_with_scale_buffer
    )
    assert charges["c128"] == nbytes(pool.c128_kv_pool.kv_buffer)
