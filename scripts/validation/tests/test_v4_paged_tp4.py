"""CPU contracts for TP4 and the pinned V4 Mooncake sender and receiver."""

import ast
from dataclasses import replace
import logging
import os
from pathlib import Path
import runpy
import secrets
import sys
import time
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from ulacache.transfer.paged_c4 import PagedC4ReceiveWindow

SCRIPTS = Path(__file__).resolve().parents[2]
CLI = runpy.run_path(str(SCRIPTS / "v4_tp4.py"))
PAGE_BYTES = 65 * 576  # 64 x (576 data + 8 scale), aligned to 576 bytes


@pytest.fixture
def srt(monkeypatch):
    root = os.getenv("HISPARSE_NATIVE_SOURCE_ROOT")
    if not root:
        pytest.skip("Set HISPARSE_NATIVE_SOURCE_ROOT to the patched checkout")
    package = ModuleType("sglang")
    package.__path__ = [str(Path(root) / "python/sglang")]
    monkeypatch.setitem(sys.modules, "sglang", package)
    return Path(package.__path__[0]) / "srt"


def methods(path, scope, *names, **bindings):
    tree = ast.parse(path.read_text())
    if scope:
        tree = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == scope
        )
    selected = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(selected) == len(names)
    env = dict(
        np=np, torch=torch, time=time, logger=logging.getLogger(__name__), **bindings
    )
    exec(
        "from __future__ import annotations\n" + ast.unparse(ast.Module(selected, [])),
        env,
    )
    return {name: env[name] for name in names}


def request(room):
    return NS(
        req=NS(
            bootstrap_room=room,
            time_stats=Mock(),
            finished_reason=None,
            rid=str(room),
            return_logprob=False,
            return_sampling_mask=False,
        ),
        kv_receiver=Mock(),
        is_rebootstrap=False,
    )


def make_window(rank=0, pages=4, writer=None, full_pages=8):
    capacity = NS(
        maximum_write_record_count=128, logical_record_capacity=(full_pages + 1) * 16
    )
    binding = NS(
        cache_specification=NS(capacity_plan=capacity), model_layer_indices=(0, 2)
    )
    pool = NS(
        native_binding=binding,
        memory_cache=NS(write_native_paged_records=writer),
        page_size=64,
        bytes_per_page_padded=PAGE_BYTES,
        device="cpu",
    )
    return PagedC4ReceiveWindow(pool, rank, full_pages * 256, pages * 256)


@pytest.mark.parametrize("tokens", [1, 3, 4, 15, 255, 256, 257, 523, 768])
def test_published_stripes_match_native_bytes(tokens):
    pages = np.array([8, 1, 3], dtype=np.int32)[: (tokens + 255) // 256]
    seen = set()
    for rank in range(4):

        def writer(layer, ids, scratch, sources):
            assert sources.dtype == torch.int64 and len(ids) <= 128
            for gid, source in zip(ids.tolist(), sources.tolist()):
                assert gid % 4 == rank
                assert (layer, gid) not in seen
                seen.add((layer, gid))
                src, row = divmod(source, 64)
                pos = pages.tolist().index(gid // 64)
                assert scratch[src, row * 576].item() == 10 * layer + pos
                assert scratch[src, 64 * 576 + row * 8].item() == 128 + gid % 64

        window = make_window(rank, writer=writer)
        # Keep an intervening lease to force a non-contiguous page vector.
        a, b, c = map(request, [10, 11, 12])
        window.reserve(a, np.array([2], np.int32), 3)
        window.reserve(b, np.array([4], np.int32), 5)
        window.retire(a, transport_quiesced=True)
        slots = window.reserve(c, pages, tokens)
        assert slots.tolist() == [0, 2, 3][: len(pages)]
        for layer, buf in enumerate(window.buffers):
            for idx, slot in enumerate(slots):
                buf[slot, : 64 * 576 : 576] = 10 * layer + idx
                buf[slot, 64 * 576 : 64 * 584 : 8] = torch.arange(128, 192)
        assert not window.publish(c)
        assert window.publish(c)
        assert window.available_records == 768
        window.retire(b, transport_quiesced=True)
        window.require_retired()
    assert seen == {
        (layer, int(pages[i // 64]) * 64 + i % 64)
        for i in range(tokens // 4)
        for layer in range(2)
    }


def test_lease_exhaustion_drain_and_reentry():
    window = make_window(pages=2)
    first, second = request(7), request(7)
    pages = np.array([1, 2], np.int32)
    window.reserve(first, pages, 257)
    with pytest.raises(BufferError):
        window.reserve(request(8), pages + 2, 512)
    with pytest.raises(ValueError):
        window.reserve(request(8), pages, 512)
    with pytest.raises(RuntimeError):
        window.retire(first, transport_quiesced=False)
    with pytest.raises(RuntimeError):
        window.require_retired(torch.tensor([2]))
    window.require_retired(torch.tensor([3]))
    window.retire(first, transport_quiesced=True)
    window.reserve(second, pages, 512)
    with pytest.raises(ValueError, match="Stale"):
        window.publish(first)
    with pytest.raises(ValueError, match="Stale"):
        window.retire(first, transport_quiesced=True)
    assert window.available_records == 0
    window.retire(second, transport_quiesced=True)
    for invalid in ([0, 1], [1, 1], [2, 9], [1]):
        with pytest.raises(ValueError):
            window.reserve(first, np.array(invalid, np.int32), 512)
    assert window.available_records == 512


def test_client_queue_recycles_pages_before_maximum_rebootstrap():
    window = make_window(pages=512, full_pages=1024)
    pages = np.arange(1, 513, dtype=np.int32)
    # Four simultaneous 32K transfers reuse the same logical slots and rooms.
    previous = None
    for _ in range(64):
        batch = [request(i) for i in range(4)]
        slots = [
            window.reserve(req, chunk, 32768)
            for req, chunk in zip(batch, np.split(pages, 4))
        ]
        assert sorted(np.concatenate(slots).tolist()) == list(range(512))
        assert window.available_records == 0
        if previous is not None:
            with pytest.raises(ValueError, match="Stale"):
                window.publish(previous)
        with pytest.raises(BufferError):
            window.reserve(request(4), pages + 512, 131071)
        for i in (1, 3, 0, 2):
            window.retire(batch[i], transport_quiesced=True)
        previous = batch[0]
    replay = request(0)
    replay.is_rebootstrap = True
    window.reserve(replay, pages, 131071)
    with pytest.raises(ValueError, match="Stale"):
        window.retire(previous, transport_quiesced=True)
    assert window.available_records == 0
    window.retire(replay, transport_quiesced=True)
    assert window.available_records == 131072
    window.require_retired()


def test_actual_mooncake_chunk_addresses(srt):
    window = make_window()
    c4 = [torch.empty((3, PAGE_BYTES), dtype=torch.uint8) for _ in range(2)]
    index = [torch.empty((9, 512), dtype=torch.uint8) for _ in range(2)]
    c128 = torch.empty((9, 1152), dtype=torch.uint8)
    pool = NS(
        kv_pools={4: NS(kv_buffer=c4), 128: NS(kv_buffer=[c128])},
        index_pools={4: NS(contiguous_page_row_buffers=lambda: index)},
        compression_ratios=[4, 128, 4],
        _stage_start=0,
        _stage_end=3,
        _unified_kv=False,
        _unified_kv_fp8=False,
    )
    native = methods(
        srt / "mem_cache/deepseek_v4_memory_pool.py",
        "DeepSeekV4TokenToKVPool",
        "get_contiguous_buf_infos",
    )["get_contiguous_buf_infos"](pool)
    dst, sizes, widths = window.registration(native, c4)
    assert dst == [buf.data_ptr() for buf in [*window.buffers, *index, c128]]
    assert sizes[:2] == [4 * PAGE_BYTES] * 2
    with pytest.raises(ValueError):
        window.registration(native, c4[::-1])

    common = srt / "disaggregation/common"
    groups = methods(common / "utils.py", None, "group_concurrent_contiguous")
    send = methods(
        srt / "disaggregation/mooncake/conn.py",
        "MooncakeKVManager",
        "send_kvcache",
        "_send_kvcache_generic",
        get_memory=lambda: NS(enable_unified_memory=False),
        _uses_flat_entry_layout=lambda **kw: kw["mla_backend"],
        StateType=NS(DSA=1),
        is_elided_entry=lambda *a, **kw: False,
        **groups,
    )
    send.update(
        methods(common / "conn.py", "CommonKVManager", "get_mla_kv_ptrs_with_pp")
    )
    manager = type("Sender", (), send)()
    src = [10**8 * i for i in range(1, 6)]
    manager.kv_args = NS(
        mla_compression_ratios=pool.compression_ratios,
        prefill_start_layer=0,
        prefill_end_layer=3,
        kv_data_ptrs=src,
        kv_item_lens=widths,
        kv_layer_ids=None,
    )
    manager._validate_envelope_kv_layout = Mock()
    manager.is_mla_backend = True
    manager.enable_custom_mem_pool = False
    manager.max_transfer_batch_indices = 0
    blocks = []
    manager._transfer_data = lambda session, items: blocks.extend(items)
    logical = np.array([3, 8, 2], np.int32)
    staged = window.reserve(request(7), logical, 605)
    source = np.array([6, 1, 7], np.int32)
    for part in [slice(0, 2), slice(2, 3)]:
        manager.send_kvcache(
            "test",
            source[part],
            dst,
            staged[part],
            None,
            dst_device_kv_indices=logical[part],
        )
    assert sorted(blocks) == sorted(
        (src[i] + int(page) * w, dst[i] + int((staged if i < 2 else logical)[j]) * w, w)
        for i, w in enumerate(widths)
        for j, page in enumerate(source)
    )


def test_profile_tp4_and_pd_guards(srt):
    from sglang.srt.ulacache.model_configuration import load_model_configuration
    from sglang.srt.ulacache.native_paged_pool import validate_c4_owners
    from sglang.srt.ulacache.pd_record_adapter import configure_native_launch

    cfg = load_model_configuration(CLI["PROFILE"])
    assert cfg.pool.storage_owner_count == 4 and not cfg.pool.distributed_indexer
    parallel = NS(
        tp_size=4,
        attn_tp_size=4,
        attn_dp_size=1,
        dp_size=1,
        attn_cp_size=1,
        attn_dcp_size=1,
        pp_size=1,
        attn_tp_rank=2,
        tp_rank=2,
    )
    validate_c4_owners(cfg.pool, parallel, group_rank=2)
    for field in (
        "dp_size",
        "attn_dp_size",
        "attn_cp_size",
        "pp_size",
        "attn_dcp_size",
        "attn_tp_size",
        "tp_size",
    ):
        with pytest.raises(ValueError):
            validate_c4_owners(
                cfg.pool, NS(**{**vars(parallel), field: 8}), group_rank=2
            )
    with pytest.raises(ValueError):
        validate_c4_owners(cfg.pool, parallel, group_rank=1)
    with pytest.raises(ValueError):
        validate_c4_owners(
            cfg.pool, parallel, group_rank=2, speculative_algorithm="EAGLE"
        )
    for role in ("serve", "plain", "prefill", "receiver", "router"):
        cmd, env = CLI["launch"](CLI["parse"]([role, "--dry-run"]))
        assert ("ULACACHE_CONFIGURATION" in env) == (role in ("serve", "receiver"))
        if role != "router":
            assert cmd[cmd.index("--attn-dp-size") + 1] == "1"
            assert cmd[cmd.index("--context-length") + 1] == "131072"
        if role == "receiver":
            assert env["ULACACHE_C4_RECEIVE_TOKENS"] == "131072"
            configure_native_launch(cfg, cmd[3:], env)
            for bad in (
                ["--attn-dp-size", "4"],
                ["--disaggregation-mode", "prefill"],
                ["--speculative-algorithm", "EAGLE"],
                ["--disaggregation-transfer-backend", "fake"],
                ["--disaggregation-decode-retraction-backup", "cpu_tensor"],
                ["--disaggregation-decode-enable-radix-cache"],
            ):
                with pytest.raises((ValueError, NotImplementedError)):
                    configure_native_launch(cfg, cmd[3:] + bad, env)
            with pytest.raises(ValueError):
                configure_native_launch(cfg, cmd[3:], {})
    for bad in (
        ["--receive-tokens", "4096"],
        ["--requests", "0"],
        ["--gpus", "1,2,3,3"],
    ):
        with pytest.raises(ValueError):
            CLI["launch"](CLI["parse"](["receiver", *bad]))


@pytest.mark.parametrize("async_copy", [False, True])
def test_recompute_wire_boundary_and_publication(srt, async_copy, monkeypatch):
    decode = srt / "disaggregation/decode.py"
    receiver = request(19)
    receiver.c4_rebootstrap_room = 107
    room = methods(decode.with_name("utils.py"), None, "transfer_room")
    writer = Mock()
    window = make_window(pages=2, writer=writer)
    queue = type(
        "Prealloc",
        (),
        methods(
            decode,
            "DecodePreallocQueue",
            "add",
            "_send_kv_metadata",
            "_transfer_page_indices",
            "_prealloc_decode_reserve",
            "_required_admission_tokens",
            "_rebootstrap_prefill_len",
            "_submit_prefill_recompute",
            secrets=secrets,
            **room,
            _is_fake_transfer=lambda req: False,
            get_disagg=lambda: NS(
                disaggregation_decode_retraction_backup="recompute",
                disaggregation_decode_allocation_policy="early",
            ),
            CLIP_MAX_NEW_TOKEN=8192,
            KVPoll=NS(Failed=0),
            KVTransferDestination=NS(HOST=object()),
            **methods(srt / "mem_cache/common.py", None, "kv_to_page_indices"),
        ),
    )()
    queue._owner_receive_window = window
    queue.gloo_group = object()
    vote = Mock()
    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    receiver.kv_receiver.init_time = 1.0
    receiver.kv_receiver.conclude_state = None
    queue.token_to_kv_pool = NS(pd_c4_window=window)
    queue.req_to_metadata_buffer_idx_allocator = NS(alloc=lambda: 2)
    queue.transfer_queue = NS(enable_staging=False)
    queue._num_published_destinations = 0
    queue.num_reserved_decode_tokens = 512
    queue._check_if_req_exceed_kv_capacity = lambda req: False
    queue._resolve_prefill_dp_rank = lambda req: None
    queue.pending_reqs = []
    queue.kv_manager = Mock()

    def enqueue(req, is_rebootstrap):
        receiver.is_rebootstrap = is_rebootstrap
        return receiver

    queue._create_receiver_and_enqueue = enqueue
    req = receiver.req
    req.origin_input_ids = list(range(254))
    req.output_ids = [701, 702, 703, 704]
    req.sampling_params = Mock(max_new_tokens=300)
    req.bootstrap_host, req.bootstrap_port = "localhost", 8998
    req.priority = req.extra_key = req.cache_salt = req.routing_key = None
    req.disagg_prefill_dp_rank = 0
    req.seqlen = 258
    req.input_embeds = req.lora_id = req.multimodal_inputs = None
    pool = NS(
        _ulacache_recompute_on_retract=True, pd_receive_window=window, device="cpu"
    )
    backup = methods(srt / "mem_cache/common.py", None, "backup_kv_cache")[
        "backup_kv_cache"
    ]
    assert backup(req, None, None, NS(get_kvcache=lambda: pool), "recompute")
    build = methods(
        srt / "managers/schedule_batch.py", "Req", "build_rebootstrap_payload"
    )["build_rebootstrap_payload"]
    req.build_rebootstrap_payload = lambda: build(req)
    queue.add(req, is_retracted=True)
    assert queue.pending_reqs == [receiver] and receiver.is_rebootstrap
    assert (
        req.output_ids == [701, 702, 703] and req.pd_rebootstrap_forced_output_id == 704
    )
    assert queue._required_admission_tokens(req, 512, 0, 0) == 554
    states = [np.array([91], np.int32), np.array([81, 11], np.int32)]
    queue._send_kv_metadata(
        receiver,
        torch.cat([torch.arange(768, 1024), torch.tensor([256])]),
        256,
        states,
        decode_prefix_len=0,
    )
    vote.assert_called_once()
    attempt = vote.call_args.args[0].item()
    assert attempt > 0 and attempt == receiver.kv_receiver.c4_recompute_attempt
    assert vote.call_args.kwargs == dict(
        op=torch.distributed.ReduceOp.MIN, group=queue.gloo_group
    )
    args, kwargs = receiver.kv_receiver.send_metadata.call_args
    assert args[0].tolist() == [0, 1] and args[2] is states
    assert kwargs["device_kv_indices"].tolist() == [3, 1]
    payload = queue.kv_manager.submit_prefill_recompute.call_args.args[1]
    assert payload["bootstrap_room"] == 107 and req.bootstrap_room == 19
    assert payload["rid"] == f"{req.rid}-c4-{attempt:016x}"
    assert payload["input_ids"] == list(range(254)) + [701, 702, 703]
    assert payload["sampling_params"]["max_new_tokens"] == 1
    assert window.available_records == 0
    writer.assert_not_called()

    commit = methods(
        decode,
        "DecodeTransferQueue",
        "_commit_transfer_to_req",
        _is_fake_transfer=lambda req: False,
        FINISH_ABORT=RuntimeError,
        **room,
    )["_commit_transfer_to_req"]
    buf = (
        torch.tensor([999]),
        torch.zeros(7, dtype=torch.int64),
        *([None] * 11),
        torch.tensor([107]),
    )
    transfer = NS(
        scheduler=NS(kv_checksum_computer=None),
        metadata_buffers=NS(get_buf=lambda _: buf),
        spec_algorithm=NS(is_none=lambda: True),
        _commit_hicache_local_restore_to_req=Mock(),
    )
    if async_copy:
        event = Mock()
        event.query.return_value = False
        window._record_completion = Mock(return_value=event)
        assert commit(transfer, receiver) is False
        assert req.output_ids == [701, 702, 703]
        assert window.available_records == 0
        with pytest.raises(RuntimeError):
            window.require_retired()
        poll = NS(Success=4, Transferring=3, Failed=0)
        gate = methods(
            srt / "disaggregation/utils.py",
            None,
            "_apply_metadata_gate",
            KVPoll=poll,
            **room,
            _is_fake_transfer=lambda _: False,
        )["_apply_metadata_gate"]
        metadata = NS(bootstrap_room=torch.tensor([[107]]))
        receiver.metadata_buffer_index = 0
        states = [poll.Success]
        gate(states, [receiver], metadata)
        assert states == [poll.Transferring]
        event.query.return_value = True
        states = [poll.Success]
        gate(states, [receiver], metadata)
        assert states == [poll.Success]
        gate(states, [receiver], NS(bootstrap_room=torch.tensor([[19]])))
        assert states == [poll.Failed]
        event.synchronize.assert_not_called()
    else:
        assert commit(transfer, receiver) is False
    commit(transfer, receiver)
    assert (
        req.output_ids == [701, 702, 703, 704]
        and req.pd_rebootstrap_forced_output_id is None
    )
    assert writer.call_count == 2 and window.available_records == 512
    assert writer.call_args.args[1].tolist() == list(range(3 * 64, 4 * 64, 4))


def test_abort_waits_for_remote_and_all_tp_ranks(srt, monkeypatch):
    window = make_window(pages=1)
    entry = request(14)
    entry.c4_rebootstrap_room = 217
    entry.c4_window = window
    entry.metadata_buffer_index = 0
    entry.kv_receiver.bootstrap_infos = [object()]
    mgr = entry.kv_receiver.kv_mgr
    window.reserve(entry, np.array([3], np.int32), 91)
    released = []

    def release(req, cache, checkpoint):
        window.require_retired(torch.tensor([3]))
        released.append(req)

    q = type(
        "Transfer",
        (),
        methods(
            srt / "disaggregation/decode.py",
            "DecodeTransferQueue",
            "_defer_release",
            "resolve_deferred_releases",
            "_do_release",
            "_release_request",
            "release_memory_occupation",
            release_kv_cache=release,
            **methods(srt / "disaggregation/utils.py", None, "transfer_room"),
        ),
    )()
    q.enable_host_receive = q.enable_staging = False
    q.tree_cache = q.gloo_group = None
    q.deferred_kv_release_timeout = -1
    q.queue = []
    q._deferred_releases = []
    q.metadata_buffers = NS(bootstrap_room=[217])
    q.req_to_metadata_buffer_idx_allocator = Mock()
    q._observe_deferred_kv_release = Mock()
    q._defer_release(entry)
    with pytest.raises(RuntimeError):
        q.release_memory_occupation()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    peer_ready = False

    def reduce(values, op, group):
        if not peer_ready:
            values.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    for local, peer_ready in [(False, True), (True, False)]:
        mgr.is_abort_release_safe.return_value = local
        q.resolve_deferred_releases()
        assert window.available_records == 0 and not released
    peer_ready = True
    event = Mock()
    window.pending[217].completion = event
    event.query.return_value = False
    q.resolve_deferred_releases()
    assert not released
    event.query.return_value = True
    q.resolve_deferred_releases()
    q.resolve_deferred_releases()
    event.synchronize.assert_not_called()
    assert window.available_records == 256 and released == [entry.req]
    assert q.metadata_buffers.bootstrap_room == [0]
    q.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(0)
    mgr.is_abort_release_safe.assert_called_with(217, 1)
    mgr.clear_deferred_abort_state.assert_called_once_with(217)
    assert entry.req.bootstrap_room == 14


@pytest.mark.parametrize(
    "field,value",
    [
        ("attn_tp_size", 1),
        ("target_tp_ranks", [3]),
        ("page_size", 64),
        ("attn_cp_size", 2),
        ("dp_size", 4),
        ("pp_size", 2),
    ],
)
def test_mismatched_prefill_peer_fails_before_publication(srt, field, value):
    peer = NS(
        attn_tp_size=4,
        attn_cp_size=1,
        dp_size=1,
        pp_size=1,
        page_size=256,
        target_tp_ranks=[2],
        enable_dsa_cache_layer_split=False,
        dsv41_spec_layout=None,
        decode_allocation_policy="early",
    )
    setattr(peer, field, value)
    mgr = Mock(prefill_info_table={"p": peer}, paged_c4_rank=2)
    entry = NS(conclude_state=None, bootstrap_addr="p", bootstrap_room=9, kv_mgr=mgr)
    init = methods(
        srt / "disaggregation/common/conn.py",
        "CommonKVReceiver",
        "init",
        KVPoll=NS(Failed=7),
        get_disagg=lambda: NS(disaggregation_decode_allocation_policy="early"),
    )["init"]
    init(entry, 0)
    assert entry.conclude_state == 7
    mgr.record_failure.assert_called_once()


def test_c4_swa_demand_is_bounded_and_charges_boundary_once(srt):
    fn = methods(
        srt / "disaggregation/decode.py",
        "DecodePreallocQueue",
        "_c4_swa_demand",
        CLIP_MAX_NEW_TOKEN=4096,
    )["_c4_swa_demand"]
    queue = NS(_c4_swa_cap=832)
    req = NS(sampling_params=NS(max_new_tokens=8192), output_ids=[2] * 8189)
    assert fn(queue, req, 260, replay=False) == 832
    assert fn(queue, req, 260, replay=True) == 263


def test_c4_registration_fail_closed(srt):
    native = methods(
        srt / "disaggregation/mooncake/conn.py",
        "MooncakeKVManager",
        "register_buffer_to_engine",
        "_registerable_regions",
    )
    mgr = type("Manager", (), native)()
    mgr.kv_args = NS(
        kv_data_ptrs=[21, 22, 31, 41],
        kv_data_lens=[1024] * 4,
        aux_data_ptrs=[60],
        aux_data_lens=[8],
        state_data_ptrs=[[51], [52]],
        state_data_lens=[[64], [128]],
        require_c4_registration=True,
        requires_direct_kv=False,
    )
    mgr.engine = Mock()
    mgr.engine.batch_register.return_value = -1
    with pytest.raises(RuntimeError, match="registration"):
        mgr.register_buffer_to_engine()
    assert mgr.engine.batch_register.call_args.args[0] == [21, 22, 31, 41, 60, 51, 52]
    mgr.engine.batch_register.return_value = 0
    mgr.register_buffer_to_engine()


def test_native_allocator_release_order_and_page_reuse(srt, monkeypatch):
    from sglang.srt.ulacache.native_sparse_allocator import (
        install_native_sparse_allocator_hooks,
    )

    class Paged:
        def __init__(self):
            self._kvcache = None
            self.free_pages = torch.arange(1, 4)

        def _consume_free_pages(self, count):
            pages, self.free_pages = self.free_pages[:count], self.free_pages[count:]
            return pages

        def alloc_extend(self):
            return self._consume_free_pages(1)

        alloc = alloc_decode = alloc_extend

        def _release_page_ids(self, pages):
            self.free_pages = torch.cat([pages, self.free_pages])

        def clear(self):
            pass

    class SWA:
        def __init__(self, cache):
            self._kvcache = cache
            self.full_attn_allocator = Paged()
            self.swa_attn_allocator = Paged()

    class Adapter:
        def __init__(self):
            self.window = make_window()
            self.live = set()

        def register_native_full_pages(self, pages, *, prefer_device):
            assert not prefer_device and self.live.isdisjoint(pages.tolist())
            self.live.update(pages.tolist())

        def release_native_full_pages(self, pages):
            self.window.require_retired(pages)
            self.live.difference_update(pages.tolist())

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.allocator.paged",
        NS(PagedTokenToKVPoolAllocator=Paged),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.allocator.swa",
        NS(SWATokenToKVPoolAllocator=SWA),
    )
    install_native_sparse_allocator_hooks(sparse_adapter_class=Adapter)
    adapter = Adapter()
    pools = SWA(adapter)
    full = pools.full_attn_allocator
    pages = full.alloc_extend()
    pools.swa_attn_allocator.alloc_extend()
    assert adapter.live == {1}
    req = request(8)
    adapter.window.reserve(req, pages.int().numpy(), 19)
    with pytest.raises(RuntimeError):
        full._release_page_ids(pages)
    assert full.free_pages.tolist() == [2, 3]
    adapter.window.retire(req, transport_quiesced=True)
    full._release_page_ids(pages)
    assert not adapter.live and full.alloc_extend().tolist() == [1]


def test_per_rank_receipts_and_greedy_comparison(monkeypatch, tmp_path):
    check = runpy.run_path(str(SCRIPTS / "validation/check_v4_results.py"))
    monkeypatch.setenv("ULACACHE_C4_AUDIT_DIR", str(tmp_path))
    for rank in range(4):
        window = make_window(rank, writer=Mock())
        for replay in [False, True]:
            entry = request(5)
            entry.is_rebootstrap = replay
            entry.req.retraction_count = int(replay)
            if replay:
                entry.c4_rebootstrap_room = 6
            window.reserve(entry, np.array([1], np.int32), 19 + int(replay))
            assert not window.publish(entry)
            assert window.publish(entry)
    report = dict(
        inputs=[dict(key="x", input_ids=[2] * 19)],
        batch=1,
        rounds=1,
        warmup_tokens=0,
        output_tokens=2,
        retracts=1,
        results=[dict(key="x", rid="5", retracts=1, ids=[5, 6])],
    )
    assert check["publications"](tmp_path, report, True) == dict(transfers=2, replays=1)
    check["compare"](report, report)
    with pytest.raises(ValueError, match="diverged"):
        check["compare"](report, dict(report, results=[dict(key="x", ids=[5, 3])]))
    (tmp_path / "c4-rank-3.jsonl").write_text("")
    with pytest.raises(ValueError, match="Inconsistent"):
        check["publications"](tmp_path, report, True)


@pytest.mark.parametrize("requests", [5, 16, 37, 64, 128, 256])
def test_paged_server_batch_is_independent_of_ingress(requests):
    from ulacache.storage.capacity import CacheMemoryBudget
    from ulacache.storage.v4_capacity import C4Capacity, align

    argv = ["receiver", "--max-running-requests", str(requests)]
    cmd, env = CLI["launch"](CLI["parse"](argv))
    q = align(requests, 4)
    assert cmd[cmd.index("--cuda-graph-max-bs-decode") + 1] == str(q)
    assert env["ULACACHE_C4_RECEIVE_TOKENS"] == "131072"
    assert "ULACACHE_C4_HBM_BYTES" not in env
    assert int(env["ULACACHE_C4_GRAPH_BYTES"]) == 2 << 30
    assert int(env["ULACACHE_C4_COMMUNICATION_BYTES"]) == 1 << 30
    eager, _ = CLI["launch"](CLI["parse"](argv + ["--eager"]))
    assert "--cuda-graph-max-bs-decode" not in eager
    assert eager[eager.index("--cuda-graph-backend-decode") + 1] == "disabled"
    layout = C4Capacity(
        requests,
        131072,
        q,
        512,
        4096,
        8192,
        20,
        PAGE_BYTES,
        132,
        100,
        2 << 30,
        131072,
        2 << 30,
        1 << 30,
        runtime_slack_bytes=12 << 30,
    )
    minimum = layout.minimum_device
    assert minimum // 4 >= 4 * max(q * 513, 8192) + 16
    assert layout.exported >= q * 513
    usage = layout.usage(minimum, 256)
    charges = layout.breakdown(minimum, 256)
    static = ("c4_gpu", "index_keys", "c128", "swa_and_state", "metadata", "workspace")
    assert usage.device_bytes == sum(charges[name] for name in static)
    assert usage.host_bytes == 20 * (512 + 1) * PAGE_BYTES
    exact = CacheMemoryBudget(usage.device_bytes, usage.host_bytes)
    plan = layout.plan(exact)
    # Neither the automatic nor the manual plan may charge runtime slack.
    full = replace(layout, graph_bytes=11 << 30)
    assert full.runtime_breakdown()["remaining"] == 0
    assert full.plan(exact) == full.plan(exact, device=minimum, host=256) == plan
    assert replace(layout, graph_bytes=0).plan(exact) == plan
    with pytest.raises(ValueError, match="runtime slack"):
        replace(full, communication_bytes=(1 << 30) + 1)
    assert plan.device_token_capacity_per_owner == minimum
    assert plan.host_token_capacity_per_owner == 256
    assert plan.usable_history_token_capacity(256) == 4 * (minimum + 256) - 256
    for delta_gpu, delta_host in [(1, 0), (0, 1)]:
        with pytest.raises(ValueError):
            layout.plan(
                CacheMemoryBudget(
                    usage.device_bytes - delta_gpu, usage.host_bytes - delta_host
                ),
                device=minimum,
                host=256,
            )
    with pytest.raises(ValueError):
        layout.plan(exact, device=minimum - 256, host=256)
    with pytest.raises(ValueError):
        CLI["launch"](CLI["parse"](argv + ["--receive-tokens", "130816"]))


@pytest.mark.parametrize("hbm", [12, 14, 16])
def test_profile_uses_limiting_rank_and_binds_native_history(srt, monkeypatch, hbm):
    from contextvars import ContextVar
    from contextlib import contextmanager
    from sglang.srt.ulacache.native_paged_pool import bind_c4_receiver
    from sglang.srt.ulacache.model_configuration import load_model_configuration
    from sglang.srt.ulacache.native_cache_admission import (
        install_native_paged_admission,
    )

    class Native:
        requested_max_running_requests_per_worker = 64
        swa_cap_tokens = 16384
        _unified = is_speculative = False
        c4_shrink_factor = 1
        context_len = 131072
        indexer_bytes_per_token = 132
        bytes_per_swa_token = 65536
        num_layers_total = 43
        ring_sizes = {4: 8, 128: 128}
        disaggregation_mode = "decode"

        def __init__(self, builder):
            pass

        def num_layers(self, ratio):
            return 21

        def _get_paged_kv_bytes_per_token(self, ratio=0):
            return PAGE_BYTES / 64

        def _compressed_bytes_per_full_token(self, ratio):
            return 6.75

        def _get_swa_fixed_bytes(self):
            return self.swa_cap_tokens * self.bytes_per_swa_token

        def _get_c128_state_fixed_bytes(self, n):
            return n * 2**20

        def calculate_pool_sizes(self, available_bytes, page_size):
            raise AssertionError("Unexpected fallback")

        def calculate_pool_sizes_from_max_tokens(self, n, page_size):
            return n

    graph = NS(
        decode=NS(backend="full", bs=[4, 16, 68]), prefill=NS(backend="disabled")
    )
    parallel = NS(attn_tp_group=NS(cpu_group=object()), attn_tp_size=4, attn_tp_rank=0)
    schedule = NS(
        chunked_prefill_size=8192,
        max_prefill_tokens=8192,
        disable_overlap_schedule=hbm == 14,
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        NS(
            get_parallel=lambda: parallel,
            get_schedule=lambda: schedule,
            get_exec=lambda: NS(
                graph=NS(cuda_graph_config=graph),
                overlap=NS(enable_two_batch_overlap=False),
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.pool_configurator",
        NS(DSV4PoolConfigurator=Native),
    )
    snapshot = Mock(return_value=16 << 30)
    base = NS(
        **methods(
            srt / "mem_cache/pool_host/base.py",
            None,
            "host_memory_budget_bytes",
            "host_memory_budget_scope",
            contextmanager=contextmanager,
            _host_memory_budget=ContextVar("host", default=None),
            available_host_memory_bytes=snapshot,
            HICACHE_HOST_MEMORY_RESERVE_BYTES=10 << 30,
            ranks_per_host=lambda: 4,
        ),
        ranks_per_host=lambda: 4,
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.pool_host.base", base)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _: 4)

    def reduce(t, op, group):
        assert (
            op == torch.distributed.ReduceOp.MIN
            and group is parallel.attn_tp_group.cpu_group
        )
        assert t.tolist() == [21 << 30, (16 - 10) * 2**30 // 4, 12 << 30]
        t[0] = hbm << 30
        t[2] = 3 << 30  # Another rank has only enough slack for the defaults.

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    for key in os.environ.copy():
        if key.startswith("ULACACHE_C4_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("ULACACHE_C4_RECEIVE_TOKENS", "131072")
    monkeypatch.setenv("ULACACHE_C4_HBM_BYTES", str(21 << 30))
    install_native_paged_admission(load_model_configuration(CLI["PROFILE"]).pool)
    builder = NS(is_draft_worker=False, _ulacache_runtime_slack_bytes=12 << 30)
    native = Native(builder)
    n = native.calculate_pool_sizes(22 << 30, 256)
    bound = builder._ulacache_paged_configuration
    assert bound.maximum_padded_query_count == 68
    assert bound.maximum_write_record_count == 8192
    plan = bound.allocation_plan
    assert plan.memory_budget.device_bytes == hbm << 30
    assert plan.memory_budget.host_bytes == 1610612736
    ingress = 21 * 512 * PAGE_BYTES
    cache = 21 * (bound.host_full_token_capacity // 256) * PAGE_BYTES
    assert (
        cache + ingress == plan.memory_usage.host_bytes <= plan.memory_budget.host_bytes
    )
    # Run the actual allocator against the same snapshot without pinning RAM.
    allocate = methods(
        srt / "mem_cache/flowkv_host_pool.py",
        "FlowKVHostRecordPool",
        "__init__",
        host_memory_budget_bytes=base.host_memory_budget_bytes,
        alloc_with_host_register=Mock(),
        make_kernel_ptr_table=Mock(),
        HostTensorAllocator=Mock(),
    )["__init__"]
    rc = sys.modules["sglang.srt.runtime_context"]
    rc.get_disagg = lambda: NS(
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_retraction_backup="recompute",
        disaggregation_decode_allocation_policy="early",
        disaggregation_decode_enable_radix_cache=False,
        disaggregation_decode_host_receive_threshold=1.0,
        disaggregation_decode_enable_offload_kvcache=False,
        disaggregation_enable_kv_checksum=False,
    )
    rc.get_memory = lambda: NS(disable_radix_cache=True, enable_unified_memory=False)
    tier = NS(
        kv_buffer=[None] * 21,
        bytes_per_page_padded=PAGE_BYTES,
        native_binding=NS(model_layer_indices=range(21)),
    )
    pool = NS(
        c4_kv_pool=tier,
        full_size=n,
        page_size=256,
        _unified_kv=False,
        kv_layout=NS(value="v4"),
        index_pools={4: 1},
        kv_pools={128: 1},
        compression_ratios=(4,) * 21 + (128,),
    )
    monkeypatch.setattr("ulacache.transfer.paged_c4.PagedC4ReceiveWindow", Mock())
    with base.host_memory_budget_scope(plan.memory_budget.host_bytes):
        allocate(
            NS(),
            layers=21,
            slots=bound.host_full_token_capacity // 256,
            row_bytes=PAGE_BYTES,
            device="cpu",
        )
        bind_c4_receiver(pool, bound)
        assert (
            base.host_memory_budget_bytes()
            == plan.memory_budget.host_bytes - cache - ingress
        )
    snapshot.assert_called_once_with(allow_cgroup_fallback=False)
    with (
        base.host_memory_budget_scope(ingress - 1),
        pytest.raises(ValueError, match="ingress"),
    ):
        bind_c4_receiver(pool, bound)
    assert n == bound.allocation_plan.usable_history_token_capacity(256)
    assert native.calculate_pool_sizes_from_max_tokens(n, 256) == n
    with pytest.raises(ValueError, match="resize"):
        native.calculate_pool_sizes_from_max_tokens(n - 256, 256)
    monkeypatch.setenv("ULACACHE_C4_GRAPH_BYTES", str((2 << 30) + 1))
    with pytest.raises(ValueError, match="runtime slack"):
        native.calculate_pool_sizes(22 << 30, 256)
    # Eager ignores the graph estimate. It needs 64 workspace rows, not
    # the 68-row capture bucket, so its static capacity may also grow.
    graph.decode.backend = "disabled"
    assert native.calculate_pool_sizes(22 << 30, 256) >= n
    assert builder._ulacache_paged_configuration.maximum_padded_query_count == 64
    monkeypatch.setenv("ULACACHE_C4_RECEIVE_TOKENS", "4096")
    with pytest.raises(ValueError, match="full page-aligned"):
        native.calculate_pool_sizes(22 << 30, 256)


def test_replay_publishes_live_count_before_peer_reads(srt):
    from contextlib import nullcontext
    from sglang.srt.ulacache.native_paged_pool import publish_c4_replay

    class Proxy:
        def __init__(self, tensors):
            self.tensors = tensors

    execute = methods(
        srt / "model_executor/runner/decode_cuda_graph_runner.py",
        "DecodeCudaGraphRunner",
        "execute",
        FlowKVSharedIndexAdapter=type(None),
        device_timer_ctx=lambda *_: nullcontext(),
        envs=NS(SGLANG_LOG_DECODE_GRAPH_KEY=NS(get=lambda: False)),
        SharedReadEnds=NS(PRE_REPLAY=1, IN_REPLAY=2, POST_REPLAY=3),
        LogitsProcessorOutput=type(None),
        PPProxyTensors=Proxy,
    )["execute"]
    active = torch.tensor([40], dtype=torch.int32)
    cache = NS(active_query_count_tensor=active)
    pool = NS(prepare_c4_graph_replay=lambda a, p: publish_c4_replay(cache, a, p, 40))
    seen = []

    def load(batch, _):
        runner.raw_bs = batch.batch_size
        runner.bs = batch.padded

    def replay(key, batch):
        assert active.item() == batch.batch_size
        seen.append((active.item(), batch.padded))
        return Proxy({})

    runner = NS(
        model_runner=NS(token_to_kv_pool=pool, device_timer=None),
        _resolve_shared_read_ends=lambda *_: None,
        _replay_attn_backend=lambda: None,
        backend=NS(replay_session=nullcontext, replay=replay),
        _replay_graph_key=0,
        load_batch=load,
        _process_output_after_replay=lambda out, fb: out,
    )
    batches = [(37, 40), (1, 4), (0, 4), (5, 8), (37, 40)]
    for n, p in batches:
        execute(runner, NS(forward_mode=NS(name="DECODE"), batch_size=n, padded=p))
    assert seen == batches
    for n, p in [(-1, 4), (5, 4), (1, 44)]:
        with pytest.raises(ValueError, match="padded"):
            publish_c4_replay(cache, n, p, 40)
    assert active.item() == 37


def test_cancel_during_c4_copy_fences_only_its_event():
    window = make_window(pages=1, writer=Mock())
    req = request(71)
    event = Mock()
    event.query.return_value = False
    window._record_completion = Mock(return_value=event)
    logical = np.array([1], np.int32)
    window.reserve(req, logical, 254)
    assert not window.publish(req)
    assert not window.publish(req)
    assert window.cache.write_native_paged_records.call_count == 2
    with pytest.raises(RuntimeError):
        window.retire(req, transport_quiesced=False)
    event.synchronize.assert_not_called()
    assert window.available_records == 0
    window.retire(req, transport_quiesced=True)
    event.synchronize.assert_called_once()
    next_req = request(71)
    window.reserve(next_req, logical, 254)
    with pytest.raises(ValueError, match="Stale"):
        window.publication_ready(req)
    window.retire(next_req, transport_quiesced=True)


def test_pd_timeouts_are_configurable(monkeypatch):
    for phase, default in [("BOOTSTRAP", "21600"), ("WAITING", "7200")]:
        name = f"SGLANG_DISAGGREGATION_{phase}_TIMEOUT"
        monkeypatch.delenv(name, raising=False)
        for role in ("prefill", "receiver"):
            assert CLI["launch"](CLI["parse"]([role]))[1][name] == default
        monkeypatch.setenv(name, "1234")
        assert CLI["launch"](CLI["parse"](["receiver"]))[1][name] == "1234"
    cmd, _ = CLI["launch"](CLI["parse"](["router", "--request-timeout-secs", "54321"]))
    assert cmd[cmd.index("--request-timeout-secs") + 1] == "54321"


def test_failed_c4_writer_holds_pages_until_its_event():
    writer = Mock(side_effect=[None, RuntimeError("layer write failed")])
    window = make_window(pages=1, writer=writer)
    req = request(72)
    event = Mock()
    event.query.return_value = False
    window._record_completion = Mock(return_value=event)
    window.reserve(req, np.array([1], np.int32), 256)
    assert not window.publish(req)
    assert window.publication_failed(req)
    assert window.available_records == 0 and not window.publication_ready(req)
    assert not window.publish(req)
    assert writer.call_count == 2
    window._record_completion.assert_called_once()
    window.retire(req, transport_quiesced=True)
    event.synchronize.assert_called_once()
    assert window.available_records == 256


def test_missing_cuda_fence_never_authorizes_c4_reuse():
    window = make_window(pages=1)
    req = request(73)
    window.reserve(req, np.array([1], np.int32), 256)
    window.device = torch.device("cuda")
    window._write_stripe = Mock()
    window._record_completion = Mock(side_effect=RuntimeError("cannot record event"))
    with pytest.raises(RuntimeError, match="cannot record event"):
        window.publish(req)
    with pytest.raises(RuntimeError, match="Missing CUDA completion"):
        window.retire(req, transport_quiesced=True)
    assert window.available_records == 0
