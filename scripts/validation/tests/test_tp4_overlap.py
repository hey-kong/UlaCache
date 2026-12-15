"""Check TP4 schedule fencing, compact history and graph replay."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from scripts.validation.tests.test_v4_paged_tp4 import methods, srt
from scripts.validation.tests.test_glm53_w4a8_tp4 import LAUNCH, REV
from ulacache.storage.workspace import PlainPrefillLayout


@pytest.mark.parametrize("model,limit", [("glm", None), ("glm", 20), ("v4", None)])
def test_decode_war_covers_owner_writes_and_padded_replay(srt, model, limit, monkeypatch):
    from sglang.srt.ulacache.native_paged_pool import publish_c4_replay

    flags = NS(
        SGLANG_LOG_DECODE_GRAPH_KEY=NS(get=lambda: False),
        SGLANG_FORCE_COARSE_WAR_BARRIER=NS(get=lambda: False),
    )
    ends = NS(PRE_REPLAY=object(), IN_REPLAY=object(), POST_REPLAY=object())
    mode = NS(name="DECODE", is_decode_or_idle=lambda: True)
    events = []
    active = torch.tensor([-1])

    class SharedIndex:
        flowkv_prepare_batch = methods(
            srt / "mem_cache/flowkv_plain_pool.py",
            "FlowKVPlainTokenToKVPool",
            "flowkv_prepare_batch",
            is_cache_step=lambda m: m.is_decode_or_idle(),
        )["flowkv_prepare_batch"]

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    if model == "glm":
        pool = SharedIndex()
        pool.flowkv_arena = NS(valid=active)
        if limit is not None:
            pool._ulacache_history_queries = limit
    else:
        pool = NS(active_query_count_tensor=active)
        pool.prepare_c4_graph_replay = lambda raw, padded: publish_c4_replay(
            pool, raw, padded, 256
        )
    pool._ulacache_pd_post_replay = True

    class Output:
        def __init__(self, tensors):
            self.tensors = tensors

    graph = methods(
        srt / "model_executor/runner/decode_cuda_graph_runner.py",
        "DecodeCudaGraphRunner",
        "execute",
        "_resolve_shared_read_ends",
        "_publish_read_done",
        envs=flags,
        SharedReadEnds=ends,
        FlowKVSharedIndexAdapter=SharedIndex,
        PPProxyTensors=Output,
        LogitsProcessorOutput=type(None),
        device_timer_ctx=lambda *_: nullcontext(),
    )
    runner = type("Graph", (), graph)()
    runner.model_runner = NS(token_to_kv_pool=pool, device_timer=None)
    runner.in_graph_metadata_prep_done = object()
    runner._replay_graph_key = 1
    runner.captured_req_width = 1
    attn = NS(shared_read_ends=lambda mode: ends.IN_REPLAY)
    runner._replay_attn_backend = lambda: attn
    runner.device_module = NS(Event=lambda: NS(record=lambda: events.append("post")))
    runner._process_output_after_replay = lambda output, batch: output

    def load(batch, _):
        runner.raw_bs, runner.bs = batch.batch_size, batch.padded

    def replay(key, batch):
        assert active.item() == batch.batch_size
        events.append("last-layer")
        return Output({})

    runner.load_batch = load
    runner.backend = NS(replay_session=nullcontext, replay=replay)
    fence = methods(
        srt / "managers/scheduler.py", "Scheduler", "_apply_war_barrier", envs=flags
    )["_apply_war_barrier"]
    schedule = Mock()
    sched = NS(
        _war_barrier_enabled=True,
        schedule_stream=schedule,
        forward_stream=object(),
        model_worker=NS(last_shared_read_runner=runner.model_runner),
    )
    batches = [(256, 256), (1, 4), (37, 40), (0, 4), (255, 256)]
    if limit is not None:
        batches = [(limit, 256), (1, 256), (0, 256), (limit - 1, 256)]
    for raw, padded in batches:
        runner.execute(
            NS(
                forward_mode=mode,
                batch_size=raw,
                padded=padded,
                out_cache_loc=torch.arange(raw),
            )
        )
        assert events[-2:] == ["last-layer", "post"]
        event = runner.model_runner.shared_read_done_event
        assert event is not runner.in_graph_metadata_prep_done
        fence(sched)
        schedule.wait_event.assert_called_once_with(event)
        # A graph miss or eager step must not consume a stale graph event.
        assert runner.model_runner.shared_read_done_event is None
        fence(sched)
        schedule.wait_stream.assert_called_once_with(sched.forward_stream)
        schedule.reset_mock()
    del pool._ulacache_pd_post_replay
    assert runner._resolve_shared_read_ends(attn, mode) is ends.IN_REPLAY


def test_glm_window_and_history_are_bounded_by_private_prompt_rows():
    argv = [
        "receiver",
        "--dry-run",
        "--input",
        "32768",
        "--output",
        "8192",
        "--max-running-requests",
        "256",
    ]
    cmd, env, profile = LAUNCH["launch"](LAUNCH["parse"](argv), REV)
    assert env["ULACACHE_PD_RECEIVE_RECORDS"] == "65536"
    assert env["ULACACHE_PD_MIN_PROMPT"] == "32768"
    assert profile["options"]["cache_capacity_multiplier"] == 3
    assert cmd[cmd.index("--cuda-graph-max-bs-decode") + 1] == "256"
    with pytest.raises(ValueError, match="replay"):
        LAUNCH["launch"](LAUNCH["parse"](argv + ["--receive-records", "40896"]), REV)
    full = PlainPrefillLayout(
        layers=78,
        groups=21,
        max_batch=256,
        pool_rows=64,
        row_bytes=656,
        disaggregation_mode="decode",
        topk=2048,
        max_query_tokens=256,
        history_slots=256 * 3 * 2048,
        page_size=64,
        native_segment_bytes=(656,),
        layer_anchors=(0, 1) + tuple(2 + 4 * ((i - 2) // 4) for i in range(2, 78)),
    )
    template = full.with_pd_history(64, 32768)
    for n in (1, 8, 37, 128, 256):
        for rows in (n * 32768 - 256, n * 32768, n * 32768 + 256):
            actual = full.with_pd_history(rows, 32768)
            assert template.with_pd_history(rows, 32768) == actual
            reachable = max(1, min(256, rows // 32768))
            assert actual.history_slots == reachable * 3 * 2048
            assert actual.rows_per_layer == actual.history_slots + 256
            assert actual.max_query_tokens == actual.max_batch == 256
            assert actual.local_kv_buffer_bytes == 78 * 656 * actual.rows_per_layer
    assert full.with_pd_history(32768, 1).history_slots == full.history_slots


def test_actual_glm_solver_accounts_for_history_and_ingress(srt, monkeypatch):
    import os
    import sys
    from ulacache.storage.capacity import (
        flowkv_cpu_pool_geometry,
        plain_prefill_pool_budget,
    )

    monkeypatch.setenv("ULACACHE_PD_RECEIVE_RECORDS", "65536")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.ulacache.v0522_owner_tp",
        NS(owner_pool_available_bytes=lambda kvc, n: n),
    )
    solver = methods(
        srt / "model_executor/flowkv_pool_configurator.py",
        "FlowKVPlainPoolConfigurator",
        "_cpu_pool_bytes",
        "_fixed_bytes",
        "calculate_pool_sizes",
        os=os,
        flowkv_cpu_pool_geometry=flowkv_cpu_pool_geometry,
    )
    native = type("Planner", (), solver)()
    native.record_template = layout = PlainPrefillLayout(
        layers=78,
        groups=21,
        max_batch=256,
        pool_rows=64,
        row_bytes=656,
        disaggregation_mode="decode",
        topk=2048,
        max_query_tokens=256,
        history_slots=256 * 3 * 2048,
        page_size=64,
        native_segment_bytes=(656,),
        layer_anchors=(0, 1) + tuple(2 + 4 * ((i - 2) // 4) for i in range(2, 78)),
    ).with_pd_history(64, 32768)
    native._v0522_owner_configurator = None
    native.prefill_budget = plain_prefill_pool_budget(layout)
    native.cpu_enabled = native.owner_index = True
    native.record_peers = 4
    native.request_policy = native.staging_indices_per_row = False
    native._cell_size = (78 * 656 + 21 * 132 + 24 * 21) / 4 + 4 * 21 + 8
    native.cpu_slots = 65536
    native.cpu_ratio = 0
    native.calculate_pool_sizes_from_max_tokens = lambda tokens, page: tokens
    for gib, resident in ((12, 20), (18, 29), (24, 37), (30, 45), (40, 59)):
        budget = gib << 30
        rows = native.calculate_pool_sizes(budget, 64) + 64
        assert rows % 256 == 0
        gpu = rows // 4 - native.cpu_slots
        assert native._cpu_pool_bytes(gpu, native.cpu_slots, 64) <= budget
        assert native._cpu_pool_bytes(gpu + 64, native.cpu_slots, 64) > budget
        actual = layout.with_pd_history(rows, 32768)
        assert rows // 32768 == actual.history_query_capacity == resident
        assert actual.history_slots == resident * 3 * 2048 < 256 * 2048
        assert actual.max_query_tokens == actual.resident_query_capacity == 256
        assert native._fixed_bytes(64, rows) >= actual.local_kv_buffer_bytes


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("overlap", [False, True])
def test_resolved_pd_scheduler_dispatch(srt, monkeypatch, role, overlap):
    """Run the pinned scheduler's stream setup, final check and PD loop selection."""
    import os

    monkeypatch.setenv("ULACACHE_PD_OVERLAP", str(int(overlap)))
    scheduler = srt / "managers/scheduler.py"
    bindings = dict(
        get_parallel=lambda: NS(pp_size=1, tp_rank=3),
        DisaggregationMode=NS(NULL="null", PREFILL="prefill", DECODE="decode"),
    )
    dispatch = methods(
        scheduler, None, "dispatch_event_loop", "_dispatch_event_loop_once", **bindings
    )
    graph = NS(prefill=NS(backend="disabled"), decode=NS(backend="full", max_bs=256))
    config = NS(
        graph=NS(cuda_graph_config=graph), overlap=NS(enable_two_batch_overlap=False)
    )
    run = methods(
        scheduler,
        "Scheduler",
        "run_event_loop",
        os=os,
        triton_load_watch=Mock(),
        is_cuda=lambda: True,
        use_mlx=lambda: False,
        get_exec=lambda: config,
        get_disagg=lambda: NS(disaggregation_mode=role),
        dispatch_event_loop=dispatch["dispatch_event_loop"],
        allocate_distinct_stream=lambda *_: NS(cuda_stream=2),
        **bindings,
    )["run_event_loop"]
    stream = NS(cuda_stream=1)
    sched = Mock(
        device="cuda",
        enable_overlap=overlap,
        schedule_stream=stream,
        forward_stream=stream,
        device_module=NS(StreamContext=nullcontext),
        server_args=NS(enable_pd_role_switch=False),
        disaggregation_mode=role,
        max_running_requests=256,
    )
    run(sched)
    expected = "overlap" if overlap else "normal"
    getattr(sched, f"event_loop_{expected}_disagg_{role}").assert_called_once()
    assert sched._war_barrier_enabled and (
        not overlap or sched.schedule_stream.cuda_stream == 2
    )
    sched.enable_overlap = not overlap
    with pytest.raises(RuntimeError, match="after argument resolution"):
        run(sched)


def test_glm_dummy_warmup_and_live_batch_limit(srt, monkeypatch):
    prepare = methods(
        srt / "mem_cache/flowkv_plain_pool.py",
        "FlowKVPlainTokenToKVPool",
        "flowkv_prepare_batch",
        is_cache_step=lambda mode: True,
    )["flowkv_prepare_batch"]
    valid = torch.tensor([20], dtype=torch.int32)
    pool = NS(flowkv_arena=NS(valid=valid), _ulacache_history_queries=20)
    dummy = NS(
        forward_mode=None, out_cache_loc=torch.empty(256), _ulacache_dummy_decode=True
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    prepare(pool, dummy)
    assert valid.item() == 0
    # Capture must never record a constant fill into the replay graph.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    valid.fill_(7)
    prepare(pool, dummy)
    assert valid.item() == 7
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for live in (20, 1, 0, 19):
        prepare(pool, NS(forward_mode=None, out_cache_loc=torch.empty(live)))
        assert valid.item() == live
    with pytest.raises(ValueError, match="exceed history capacity"):
        prepare(pool, NS(forward_mode=None, out_cache_loc=torch.empty(21)))
    assert valid.item() == 19
    del pool._ulacache_history_queries
    prepare(pool, NS(forward_mode=None, out_cache_loc=torch.empty(256)))
    assert valid.item() == 256


def _glm_record_options():
    return dict(
        topk=2048,
        max_queries=256,
        page_size=64,
        bytes_per_page=64 * 656,
        peers=4,
        slots_per_rank=20 * 32768 // 4,
        row_bytes=656,
        native_segment_bytes=(656,),
        step_publication=True,
        host_tier=True,
        compact_prefill=True,
        local_eviction_policy="age_lru",
    )


def test_native_planner_history_check_and_jit_specialization(monkeypatch):
    """Compile the actual host predicate with the flags for each launch."""
    from pathlib import Path
    import shutil
    import subprocess
    from ulacache.eviction.kernels import local_lru

    cc = shutil.which("c++")
    if not cc:
        pytest.skip("A C++ compiler is required")
    common = (
        Path(__file__).resolve().parents[3] / "ulacache/csrc/cache/common.cuh"
    ).read_text()
    begin = common.index("#ifndef FLOW_HISTORY_QUERIES")
    check = common[begin : common.index("\n}", begin) + 2]
    monkeypatch.setattr(local_lru, "load_jit", lambda *args, **kwargs: kwargs)
    build = local_lru.flowkv_record_policy_module.__wrapped__
    for limit in (None, 1, 20, 29, 37, 45, 59, 256):
        jit = build(**_glm_record_options(), history_queries=limit)
        flags = [
            arg
            for arg in jit["extra_cuda_cflags"]
            if arg.startswith(
                ("-DFLOW_TOPK=", "-DFLOW_MAX_QUERIES=", "-DFLOW_HISTORY_QUERIES=")
            )
        ]
        assert dict(jit["cuda_wrappers"])["allocate"] == "sglang::flowkv_plan<true>"
        assert (
            dict(jit["cuda_wrappers"])["plan_native"]
            == "sglang::flowkv_record_plan_native"
        )
        bound = limit or 256
        code = f"""
constexpr int MAX_QUERIES = FLOW_MAX_QUERIES, K = FLOW_TOPK;
{check}
static_assert(history_plan_fits(256, {bound} * 3 * K));
static_assert(history_plan_fits(256, {bound} * K));
static_assert(!history_plan_fits(256, {bound} * K - 1));
static_assert(history_plan_fits(1, K));
static_assert(!history_plan_fits(1, K - 1));
static_assert(!history_plan_fits(0, 256 * K));
static_assert(!history_plan_fits(257, 257 * K));
"""
        subprocess.run(
            [cc, "-std=c++17", "-fsyntax-only", "-xc++", *flags, "-"],
            input=code,
            text=True,
            check=True,
        )
    for invalid in (0, 257):
        with pytest.raises(ValueError, match="Bounded history"):
            build(**_glm_record_options(), history_queries=invalid)
    with pytest.raises(ValueError, match="Bounded history"):
        build(**dict(_glm_record_options(), peers=8), history_queries=20)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM90 CUDA Graph required")
@pytest.mark.parametrize("route", ["plan_native", "allocate"])
def test_glm_bs256_graph_with_twenty_history_queries(route):
    """Exercise the real JIT allocator in isolation, without RDMA or a model."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("PDL requires SM90+")
    from sglang.kernels.jit.utils import load_jit
    from ulacache.cache.attention_buffers import FlowKVC4Arena
    from ulacache.compiler import configure_compiler
    from ulacache.eviction.kernels.local_lru import flowkv_record_policy_module

    configure_compiler(load_jit)
    options = _glm_record_options()
    layout = PlainPrefillLayout(
        layers=1,
        groups=1,
        max_batch=256,
        pool_rows=64,
        row_bytes=656,
        disaggregation_mode="decode",
        topk=2048,
        max_query_tokens=256,
        history_slots=256 * 3 * 2048,
        page_size=64,
        native_segment_bytes=(656,),
        layer_anchors=(0,),
        max_staging_tokens=2048,
        prefill_window_rows=4096,
    ).with_pd_history(20 * 32768, 32768)
    module = flowkv_record_policy_module(
        **options, history_queries=layout.history_query_capacity
    )
    arena = FlowKVC4Arena(
        layout,
        device=torch.device("cuda"),
        bytes_per_page=options["bytes_per_page"],
        layer_groups=layout.layer_groups,
    )
    arena._module = module
    group = arena.groups[0]
    current = torch.zeros(256, device="cuda", dtype=torch.int32)
    native = torch.empty_like(group.remap)
    indices = torch.empty_like(native)
    ready = torch.zeros(1, device="cuda", dtype=torch.int64)
    # The isolated planner has no peer miss consumers.
    no_peers = torch.empty(0, device="cuda", dtype=torch.int64)
    assert no_peers.data_ptr() == 0
    query = torch.arange(256, device="cuda", dtype=torch.int32)
    args = (
        arena.step,
        arena.active,
        arena.current_keys,
        arena.current_values,
        group.tags,
        group.pins,
        group.hints,
        group.remap,
        group.pull_rows,
        group.pull_slots,
        group.pull_counts,
        group.histogram,
        group.cursors,
        group.totals,
        group.errors,
        layout.capacity,
        layout.pool_rows,
    )

    def step():
        arena.begin(current, arena.valid)
        if route == "plan_native":
            module.plan_native(native, indices, 0, *args, ready, no_peers)
        else:
            # Simulate a fused lookup with K distinct misses per live query.
            group.pull_rows.copy_(native)
            group.pull_counts.copy_((query < arena.active).int() * layout.topk)
            group.totals[:1].copy_(arena.active * layout.topk)
            module.allocate(indices, *args)

    # Warmup and capture contain no live requests.
    native.zero_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    start = 256
    for live in (0, 20, 1, 0, 19, 20, 20):
        # Even padding contains valid-looking IDs. Consecutive disjoint
        # ranges fill history and force an eviction on the last replay.
        native.fill_(1)
        count = live * layout.topk
        native[:live].copy_(
            torch.arange(start, start + count, device="cuda", dtype=torch.int32).view(
                live, layout.topk
            )
        )
        expected = native[:live]
        if route == "plan_native":
            expected = expected % 4 * options["slots_per_rank"] + expected // 4
        arena.valid.fill_(live)
        graph.replay()
        assert arena.active.item() == live and not group.errors.item()
        assert group.totals[0].item() == count
        assert not group.pull_counts[live:].any().item()
        assert (group.tags[group.hints[expected].long()] == expected).all().item()
        if route == "plan_native":
            assert (group.remap[live:] == -1).all().item()
        start += count
