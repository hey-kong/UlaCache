"""TP polling and C4 cleanup under owner write failures and lost drain messages."""

from datetime import timedelta
import os
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist


def _worker(rank, root, rendezvous):
    sys.path.insert(0, str(root / "python"))
    from sglang.srt.disaggregation import decode
    from sglang.srt.disaggregation.base.conn import KVPoll
    from scripts.validation.tests.test_v4_paged_tp4 import make_window, request

    assert Path(decode.__file__).resolve().is_relative_to(root.resolve())
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        scheduler = Mock(
            enable_decode_hicache=False,
            enable_hisparse=False,
            kv_checksum_computer=None,
        )
        scheduler.spec_algorithm.is_none.return_value = True
        rooms = torch.tensor([[19]])
        meta = NS(
            bootstrap_room=rooms,
            get_buf=lambda idx: (
                torch.tensor([42]),
                torch.zeros(7, dtype=torch.long),
                *([None] * 11),
                rooms[idx],
            ),
        )
        indices = Mock()
        parallel = NS(tp_rank=rank, attn_tp_group=NS(cpu_group=dist.group.WORLD))
        with (
            patch.object(decode, "get_parallel", return_value=parallel),
            patch.object(
                decode,
                "get_disagg",
                return_value=NS(disaggregation_decode_host_receive_threshold=1.0),
            ),
        ):
            queue = decode.DecodeTransferQueue(indices, meta, scheduler, Mock())
        queue.enable_staging = False
        queue.enable_deferred_kv_release = True
        queue.deferred_kv_release_timeout = -1

        writer = Mock()
        if rank == 3:
            writer.side_effect = [None, RuntimeError("second layer failed")]
        window = make_window(rank, pages=1, writer=writer)
        event = Mock()
        event.query.return_value = rank != 3
        window._record_completion = Mock(return_value=event)

        def enqueue():
            req = request(19).req
            req.bootstrap_host = "127.0.0.1"
            req.output_ids = []
            receiver = Mock(bootstrap_infos=[object()], abort_notified=False)
            receiver.poll.return_value = KVPoll.Success
            receiver.kv_mgr.enable_deferred_decode_kv_release = True
            receiver.ensure_abort_notified.side_effect = lambda **kw: setattr(
                receiver, "abort_notified", True
            )
            transfer = decode.DecodeRequest(req, receiver, metadata_buffer_index=0)
            transfer.c4_window = window
            rooms[0, 0] = 19
            assert window.reserve(transfer, np.array([1], np.int32), 256).tolist() == [
                0
            ]
            queue.add(transfer)
            return transfer, receiver

        failed, receiver = enqueue()
        with patch.object(decode, "release_kv_cache") as release:
            assert queue.pop_transferred() == []
            assert queue.queue == [failed] and not failed.req.output_ids
            assert window.available_records == 0
            if rank == 3:
                receiver.kv_mgr.record_failure.assert_called_once_with(
                    19, "C4 owner write failed on TP rank 3"
                )
            else:
                receiver.kv_mgr.record_failure.assert_not_called()
            assert queue.pop_transferred() == []
            assert not queue.queue and queue.num_pending_deferred_releases() == 1
            assert isinstance(failed.req.finished_reason, decode.FINISH_ABORT)
            assert not failed.req.output_ids and writer.call_count == 2
            scheduler.output_streamer.stream_output.assert_called_once()
            receiver.ensure_abort_notified.assert_called_once_with(force_arm=True)
            # Both remote drain and the slow rank's local event are mandatory.
            for ack, ready in ((True, rank != 3), (rank != 2, True)):
                receiver.kv_mgr.is_abort_release_safe.return_value = ack
                event.query.return_value = ready
                queue.resolve_deferred_releases()
                release.assert_not_called()
                indices.free.assert_not_called()
                assert rooms.item() == 19 and window.available_records == 0
            receiver.kv_mgr.is_abort_release_safe.return_value = True
            queue.resolve_deferred_releases()
            queue.resolve_deferred_releases()
            event.synchronize.assert_not_called()
            release.assert_called_once_with(
                failed.req, queue.tree_cache, checkpoint=False
            )
            indices.free.assert_called_once_with(0)
            assert not queue.has_pending_deferred_releases()
            assert window.available_records == 256 and rooms.item() == 0
            window.require_retired()

            # A new generation may now reuse the room, metadata and physical page.
            writer.side_effect = None
            good, _ = enqueue()
            with pytest.raises(ValueError, match="Stale"):
                window.publish(failed)
            assert queue.pop_transferred() == []
            assert queue.pop_transferred() == [good.req]
            assert good.req.output_ids == [42] and writer.call_count == 4
            assert window.available_records == 256 and indices.free.call_count == 2
        _check_drain_retries(rank, queue, decode)
        _check_glm_replay_drain(rank, queue, decode)
        _check_deferred_flush(rank, queue, decode)
        _check_congested_retries(rank, queue, decode)
        _check_early_rebootstrap(rank, queue, decode)
    finally:
        dist.destroy_process_group()


def _control_peers(rank):
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

    prefill = MooncakeKVManager.__new__(MooncakeKVManager)
    prefill.enable_deferred_decode_kv_release = True
    prefill.request_status = {}
    prefill._staging_outstanding = {}
    prefill._deferred_ack_targets = {}
    prefill._deferred_ack_poisoned_rooms = set()
    prefill.attn_tp_rank = rank
    prefill.pp_size = prefill.attn_cp_size = 1
    prefill.pp_rank = prefill.attn_cp_rank = 0
    manager = MooncakeKVManager.__new__(MooncakeKVManager)
    manager.enable_deferred_decode_kv_release = True
    manager.local_ip, manager.rank_port = "127.0.0.1", 7000 + rank
    manager._deferred_abort_ack_tracker = {}
    manager._deferred_abort_generation = 0
    return prefill, manager


def _check_drain_retries(rank, queue, decode):
    """Run both Mooncake control handlers, replacing only the socket transport."""
    import zmq
    from sglang.srt.disaggregation.common.conn import AbortAck
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVReceiver
    from scripts.validation.tests.test_v4_paged_tp4 import make_window, request

    prefill, manager = _control_peers(rank)
    window = make_window(rank, pages=512, full_pages=512)
    room = 19
    rooms = queue.metadata_buffers.bootstrap_room
    indices = queue.req_to_metadata_buffer_idx_allocator

    for fault in ("abort", "ack", "lost_ack", "outage"):
        aborts, acks, flags_sent = [], [], []
        blocked = rank == 3 and fault == "outage"

        def send_abort(frames, flags=0):
            flags_sent.append(flags)
            aborts.append(frames)
            if blocked or (rank == 3 and fault == "abort" and len(aborts) == 1):
                raise OSError("ABORT failed")
            prefill._handle_abort_notification(frames)

        def send_ack(endpoint, frames, **kwargs):
            acks.append(frames)
            if rank == 3 and len(acks) == 1:
                if fault == "ack":
                    raise OSError("ACK failed")
                if fault == "lost_ack":
                    return
            manager.handle_abort_ack_message(frames)

        prefill._send_multipart_locked = send_ack
        receiver = MooncakeKVReceiver.__new__(MooncakeKVReceiver)
        receiver.kv_mgr = manager
        receiver.bootstrap_room = room
        receiver.init_time = None if fault == "abort" else 1.0
        receiver.abort_notified = False
        receiver._abort_generation = None
        receiver.bootstrap_infos = [dict(rank_ip="127.0.0.1", rank_port=8000 + rank)]
        receiver._connect_to_bootstrap_server = lambda info: (
            NS(send_multipart=send_abort),
            Lock(),
        )
        receiver.clear = Mock()
        transfer = decode.DecodeRequest(
            request(room).req, receiver, metadata_buffer_index=0
        )
        transfer.c4_window = window
        receiver.c4_deferred_release = True
        rooms[0, 0] = room
        indices.reset_mock()
        window.reserve(transfer, np.arange(1, 129, dtype=np.int32), 32768)
        with (
            patch.object(decode, "release_kv_cache") as release,
            patch("time.monotonic", return_value=100.0) as clock,
        ):
            receiver.ensure_abort_notified(force_arm=True)
            generation = receiver._abort_generation
            queue._defer_release(transfer)
            # Stale ACK for the previous occupant cannot unlock this lease.
            manager.handle_abort_ack_message(
                AbortAck(room, rank, generation - 1).to_zmq()
            )
            clock.return_value += 0.5
            for _ in range(100):
                queue.resolve_deferred_releases()
            assert len(aborts) == 1 and window.available_records == 98304
            assert queue.num_pending_deferred_releases() == 1
            if fault == "outage":
                clock.return_value += 3600
                queue.resolve_deferred_releases()
                assert window.available_records == 98304
                assert queue.num_pending_deferred_releases() == 1
                blocked = False
                if rank == 3:
                    prefill._staging_outstanding[room] = 1
            release.assert_not_called()
            indices.free.assert_not_called()
            assert rooms.item() == room
            clock.return_value += 1
            queue.resolve_deferred_releases()
            if fault == "outage":
                assert window.available_records == 98304
                if rank == 3:
                    assert not acks
                    prefill._staging_outstanding.pop(room)
                    prefill._maybe_ack_drained_abort(room)
            queue.resolve_deferred_releases()
            clock.return_value += 10
            queue.resolve_deferred_releases()
            assert window.available_records == 131072 and rooms.item() == 0
            assert not queue.has_pending_deferred_releases()
            expected_retries = 2 if fault == "outage" else 1
            assert len(aborts) == 1 + (expected_retries if rank == 3 else 0)
            assert all(msg == aborts[0] for msg in aborts)
            assert flags_sent == [zmq.DONTWAIT] * len(aborts)
            assert manager._deferred_abort_generation == generation
            assert not manager._deferred_abort_ack_tracker
            assert not prefill._deferred_ack_targets
            release.assert_called_once()
            indices.free.assert_called_once_with(0)
            receiver.clear.assert_called_once()
            window.require_retired()


def _check_glm_replay_drain(rank, queue, decode):
    """A late page64 writer holds all four ranks, even with empty local queues."""
    from scripts.validation.tests.test_v4_paged_tp4 import request

    _, manager = _control_peers(rank)
    manager.request_status = {}
    pre = decode.DecodePreallocQueue.__new__(decode.DecodePreallocQueue)
    pre.kv_manager = manager
    pre.gloo_group = queue.gloo_group
    pre._c4_room_counter = 50 + rank
    old = pre._new_c4_rebootstrap_room(19)
    room = pre._new_c4_rebootstrap_room(19)
    assert room > old > 19
    generation = manager.register_deferred_abort_room(room)
    entry = request(19)
    entry.glm_tp4 = True
    entry.c4_rebootstrap_room = room
    entry.metadata_buffer_index = 0
    entry.kv_receiver.kv_mgr = manager
    entry.kv_receiver.bootstrap_infos = [object()]
    queue.metadata_buffers.bootstrap_room[0, 0] = room
    queue._defer_release(entry)
    if rank != 3:
        manager.note_abort_ack(room, rank, generation)
    with patch.object(decode, "release_kv_cache") as release:
        queue.resolve_deferred_releases()
        release.assert_not_called()
        assert queue.has_pending_deferred_releases()
        if rank == 3:
            entry.kv_receiver.retry_deferred_abort.assert_called_once()
            manager.note_abort_ack(room, rank, generation)
        queue.resolve_deferred_releases()
        release.assert_called_once()
        assert not queue.has_pending_deferred_releases()
        assert not manager._deferred_abort_ack_tracker


def _check_deferred_flush(rank, queue, decode):
    """The transfer queue can be empty while its deferred releases own pages."""
    from sglang.srt.managers.scheduler import Scheduler, DisaggregationMode
    from sglang.srt.mem_cache.allocator.swa import (
        BaseSWAKVPool,
        SWATokenToKVPoolAllocator,
    )
    from scripts.validation.tests.test_v4_paged_tp4 import make_window, request

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.disagg_decode_prealloc_queue = NS(queue=[], retracted_queue=[])
    scheduler.disagg_decode_transfer_queue = queue
    scheduler.waiting_queue = []
    scheduler.running_batch = NS(reqs=[], is_empty=lambda: True)
    scheduler.last_batch = scheduler.chunked_req = scheduler.decode_offload_manager = (
        None
    )
    scheduler.enable_overlap = scheduler.enable_hisparse = False
    scheduler.enable_hierarchical_cache = scheduler.enable_lmcache = False
    scheduler.dllm_manager = NS(any_staging_reqs=lambda: False)
    scheduler._pp_microbatches_drained = lambda: True
    scheduler.tree_cache = Mock()
    scheduler.grammar_manager = Mock(grammar_queue=[])
    scheduler.metrics_reporter = Mock()
    scheduler.draft_worker = None
    rows = scheduler.req_to_token_pool = decode.DecodeReqToTokenPool(
        2, 256, "cpu", False, 0
    )
    cache = Mock(
        spec=BaseSWAKVPool, swa_req_ring_size=None, full_kv_pool=None, swa_kv_pool=None
    )
    pools = scheduler.token_to_kv_pool_allocator = SWATokenToKVPoolAllocator(
        768, 768, 256, torch.uint8, "cpu", cache, False
    )
    swa = pools.swa_attn_allocator
    window = make_window(rank, pages=1, writer=Mock())
    room = 47
    entry = request(room)
    entry.req.kv = NS(holds_kv=False)
    assert rows.alloc([entry.req]) == [1]
    entry.req.kv.holds_kv = True
    full = pools.full_attn_allocator.alloc(256)
    pools.set_full_to_swa_mapping(full, swa.alloc(256))
    entry.metadata_buffer_index = 0
    entry.c4_window = window
    window.reserve(entry, np.array([1], np.int32), 256)
    _, manager = _control_peers(rank)
    generation = manager.register_deferred_abort_room(room)
    entry.kv_receiver.kv_mgr = manager
    entry.kv_receiver.bootstrap_infos = [object()]
    queue.metadata_buffers.bootstrap_room[0, 0] = room
    queue._defer_release(entry)
    if rank != 3:
        manager.note_abort_ack(room, rank, generation)

    def release(req, *args, **kwargs):
        window.require_retired()
        rows.free(req)
        pools.free(full)

    with patch.object(decode, "release_kv_cache", side_effect=release) as free:
        queue.resolve_deferred_releases()
        assert not queue.queue and queue.has_pending_deferred_releases()
        for paused in (False, True):
            scheduler._engine_paused = paused
            assert scheduler.is_fully_idle(for_health_check=True)
            assert not scheduler.is_fully_idle(ignore_waiting=paused)
            assert not scheduler.flush_cache(empty_cache=False)
            scheduler.tree_cache.reset.assert_not_called()
            assert rows.free_slots == [2] and swa.free_pages.tolist() == [2, 3]
            assert window.available_records == 0
        free.assert_not_called()
        if rank == 3:
            manager.note_abort_ack(room, rank, generation)
        queue.resolve_deferred_releases()
        queue.resolve_deferred_releases()
        free.assert_called_once()
        assert sorted(rows.free_slots) == [1, 2]
        assert sorted(swa.free_pages.tolist()) == [1, 2, 3]
        assert scheduler.is_fully_idle()
        assert scheduler.flush_cache(empty_cache=False)
        scheduler.tree_cache.reset.assert_called_once()
        assert rows.free_slots == [1, 2] and swa.free_pages.tolist() == [1, 2, 3]


def _check_congested_retries(rank, queue, decode):
    """Saturate one real PUSH socket while four rooms wait for TP consensus."""
    import time
    import zmq
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVReceiver
    from scripts.validation.tests.test_v4_paged_tp4 import request

    _, manager = _control_peers(rank)
    with zmq.Context() as ctx, ctx.socket(zmq.PUSH) as tx, ctx.socket(zmq.PULL) as rx:
        tx.linger = rx.linger = 0
        tx.sndtimeo = 1000
        tx.sndhwm = rx.rcvhwm = 1
        rx.bind("inproc://busy")
        tx.connect("inproc://busy")
        while tx.poll(0, zmq.POLLOUT):
            tx.send(b"full", zmq.DONTWAIT)
        lock = Lock()
        entries = []
        for room in range(51, 55):
            receiver = MooncakeKVReceiver.__new__(MooncakeKVReceiver)
            receiver.kv_mgr = manager
            receiver.bootstrap_room = room
            receiver.bootstrap_infos = [dict(rank_ip=manager.local_ip, rank_port=8000)]
            receiver._connect_to_bootstrap_server = lambda info: (tx, lock)
            receiver.c4_deferred_release = True
            receiver.init_time = 1
            receiver.abort_notified = False
            receiver._abort_generation = None
            if rank != 3:
                receiver._connect_to_bootstrap_server = lambda info: (Mock(), lock)
            entry = decode.DecodeRequest(
                request(room).req, receiver, metadata_buffer_index=0
            )
            entry.c4_window = Mock()
            entry.c4_window.publication_ready.return_value = True
            entries.append(entry)
        with patch.object(queue, "_do_release") as release:
            dist.barrier()
            start = time.monotonic()
            for entry in entries:
                receiver = entry.kv_receiver
                receiver.ensure_abort_notified(force_arm=True)
                if rank != 3:
                    manager.note_abort_ack(
                        receiver.bootstrap_room, rank, receiver._abort_generation
                    )
                queue._defer_release(entry)
            initial = [e.kv_receiver._next_abort_retry_at for e in entries]
            queue.resolve_deferred_releases()
            assert initial == [e.kv_receiver._next_abort_retry_at for e in entries]
            for entry in entries:
                entry.kv_receiver._next_abort_retry_at = 0
            queue.resolve_deferred_releases()
            deadlines = [e.kv_receiver._next_abort_retry_at for e in entries]
            queue.resolve_deferred_releases()
            elapsed = time.monotonic() - start
            assert elapsed < 1, (rank, elapsed)
            assert deadlines == [e.kv_receiver._next_abort_retry_at for e in entries]
            assert queue.num_pending_deferred_releases() == 4
            assert manager._deferred_abort_generation == 4
            release.assert_not_called()
            if rank == 3:
                # Neither contention nor EAGAIN may change the generation.
                receiver = entries[0].kv_receiver
                busy = Mock()
                busy.acquire.return_value = False
                receiver._connect_to_bootstrap_server = lambda info: (tx, busy)
                receiver.retry_deferred_abort(deadlines[0])
                busy.acquire.assert_called_once_with(blocking=False)
                busy.release.assert_not_called()
                while rx.poll(0):
                    rx.recv()
                assert tx.poll(1000, zmq.POLLOUT)
                receiver._connect_to_bootstrap_server = lambda info: (tx, lock)
                receiver.retry_deferred_abort(receiver._next_abort_retry_at)
                assert rx.poll(1000)
                assert rx.recv_multipart()[-1] == b"1"
                assert not manager.is_abort_release_safe(receiver.bootstrap_room, 1)
            for entry in entries:
                receiver = entry.kv_receiver
                assert manager.is_abort_release_safe(receiver.bootstrap_room, 1) == (
                    rank != 3
                )
                manager.note_abort_ack(
                    receiver.bootstrap_room, rank, receiver._abort_generation
                )
            queue.resolve_deferred_releases()
            assert release.call_count == 4


def _check_early_rebootstrap(rank, queue, decode):
    """Exercise real early metadata, HTTP error handling and room reuse over TP4."""
    from collections import defaultdict

    import zmq
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.common.conn import ABORT_TAG
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVReceiver
    from scripts.validation.tests.test_v4_paged_tp4 import make_window, request

    prefill, manager = _control_peers(rank)
    room = 19
    addr = "127.0.0.1:8998"
    manager.attn_tp_rank = rank
    manager.attn_cp_rank = manager.pp_rank = 0
    manager.defer_decode_allocation = manager.enable_staging = False
    manager.deferred_bootstrap = prefill.deferred_bootstrap = None
    manager._staging_outstanding = {}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager.request_status = {}
    manager.required_prefill_response_num_table = {}
    manager.prefill_response_tracker = defaultdict(set)
    manager.addr_to_rooms_tracker = defaultdict(set)
    manager.connection_lock = Lock()
    manager.failure_lock = Lock()
    manager.failure_records = {}
    manager.waiting_timeout = 60
    manager.get_session_id = lambda: "decode"
    manager.prefill_info_table = {addr: NS(prefill_http_port=30000)}
    manager._get_prefill_recompute_session = Mock()
    manager._get_prefill_recompute_session().post.return_value = NS(
        status_code=503, text="unavailable"
    )
    executor = Mock()
    manager._ensure_prefill_recompute_executor = lambda: executor
    prefill._send_multipart_locked = lambda endpoint, frames, **kw: (
        manager.handle_abort_ack_message(frames)
    )
    window = make_window(rank, pages=512, full_pages=512, writer=Mock())
    pre = decode.DecodePreallocQueue.__new__(decode.DecodePreallocQueue)
    pre.gloo_group = queue.gloo_group
    pre.transfer_queue = queue
    pre.kv_manager = manager
    pre.token_to_kv_pool = NS(pd_c4_window=window)
    pre.req_to_metadata_buffer_idx_allocator = Mock()
    pre.req_to_metadata_buffer_idx_allocator.alloc.return_value = 0
    pre._num_published_destinations = 0
    rooms = queue.metadata_buffers.bootstrap_room
    aborts = []

    def start(req, fail_rank=None, deliver=None):
        def send(frames, flags=0):
            if frames[0] == ABORT_TAG:
                aborts.append(frames)
                if deliver is None:
                    prefill._handle_abort_notification(frames)
            elif rank == fail_rank:
                raise zmq.Again()
            if deliver is not None:
                deliver(frames)

        executor.reset_mock()
        if deliver is None:
            prefill.request_status[room] = KVPoll.Bootstrapping
        receiver = MooncakeKVReceiver(manager, addr, room)
        receiver.bootstrap_infos = [
            dict(rank_ip="127.0.0.1", rank_port=8000 + rank, is_dummy=False)
        ]
        receiver.required_dst_info_num = 1
        receiver._connect_to_bootstrap_server = lambda info: (
            NS(send_multipart=send),
            Lock(),
        )
        manager.update_status(room, KVPoll.WaitingForInput)
        req.bootstrap_host = "127.0.0.1"
        req.origin_input_ids = range(32768)
        req.output_ids = getattr(req, "output_ids", [])
        req.pd_rebootstrap_in_progress = True
        req.pd_rebootstrap_forced_output_id = 123 + len(req.output_ids)
        tokens = len(req.origin_input_ids) + len(req.output_ids)
        ids = torch.arange(256, tokens + 256)
        req.build_rebootstrap_payload = lambda: {"rid": req.rid}
        transfer = decode.DecodeRequest(req, receiver, is_rebootstrap=True)
        with patch.object(
            decode,
            "get_disagg",
            return_value=NS(disaggregation_decode_allocation_policy="early"),
        ):
            pre._send_kv_metadata(transfer, ids, 256)
        assert receiver.c4_deferred_release
        rooms[0, 0] = room
        queue.add(transfer)
        assert window.available_records == 131072 - ((tokens + 255) // 256) * 256
        return receiver

    def http_503(call):
        if rank == 0:
            fn, *args = call.args
            fn(*args)

    for failed_rank, unarmed in ((0, False), (3, False), (0, True), (None, False)):
        generation = manager._deferred_abort_generation
        receiver = start(request(room).req, failed_rank)
        if failed_rank is None:
            # A genuine HTTP failure of the live attempt still aborts all ranks.
            http_503(executor.submit.call_args)
        elif unarmed and rank == failed_rank:
            # Simulate cancellation before a failed send has set init_time.
            receiver.abort()
            assert receiver.abort_notified and receiver._abort_generation is None
        if failed_rank is not None:
            executor.submit.assert_not_called()
        with patch.object(decode, "release_kv_cache") as release:
            assert queue.pop_transferred() == []
            assert queue.num_pending_deferred_releases() == 1
            assert receiver._abort_generation == generation + 1
            assert manager.is_abort_release_safe(room, 1)
            queue.resolve_deferred_releases()
            release.assert_called_once()
        assert not queue.has_pending_deferred_releases()
        assert not manager._deferred_abort_ack_tracker
        assert window.available_records == 131072

    # Park a real HTTP callback until the same request reuses the room.
    aborts.clear()
    req = request(room).req
    for attempt in range(2):
        receiver = start(req)
        assert executor.submit.call_count == int(rank == 0)
        if attempt == 0:
            first = executor.submit.call_args
        else:
            http_503(first)
            assert manager.request_status[room] == KVPoll.WaitingForInput
            assert prefill.request_status[room] == KVPoll.Bootstrapping
        manager.update_status(room, KVPoll.Success)
        if attempt == 1:
            # The control thread has seen success before the scheduler polls.
            http_503(executor.submit.call_args)
        assert queue.pop_transferred() == []
        assert queue.pop_transferred() == [req]
        assert req.output_ids == [123, 124][: attempt + 1]
        assert req.pd_rebootstrap_forced_output_id is None
        assert not receiver._owns_bootstrap_room
        assert not aborts and not manager.failure_records
        assert not manager._deferred_abort_ack_tracker
        assert window.available_records == 131072

    # Deliver actual metadata frames to P without creating a Prefill request.
    # The next recv marks completion of the preceding bootstrap handler.
    from queue import Queue
    from threading import Event
    from sglang.srt.disaggregation.common import conn
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVSender

    incoming, idle = Queue(), Event()

    def recv():
        idle.set()
        return incoming.get(timeout=30)

    def post(frames, flags=0):
        idle.clear()
        incoming.put(frames)
        assert idle.wait(5)

    prefill.request_status.clear()
    prefill.is_dummy_cp_rank = prefill.enable_trace = False
    prefill.defer_decode_allocation = prefill._stopped = False
    prefill.is_mla_backend = True
    prefill.bootstrap_timeout = 60
    prefill.server_args = NS(enable_pd_role_switch=False)
    prefill.server_socket = NS(recv_multipart=recv)
    prefill.transfer_infos = {}
    prefill.req_to_decode_prefix_len = {}
    prefill._worker_threads = []
    prefill.start_prefill_thread()
    try:
        assert idle.wait(5)
        with patch.object(decode, "release_kv_cache") as release:
            for room in range(71, 79):
                receiver = start(request(room).req, 3, post)
                executor.submit.assert_not_called()
                assert (room in prefill.transfer_infos) == (rank != 3)
                if room == 78:
                    # Lose the first ACK. A retry must still work after P has
                    # removed the orphan, without recreating its state.
                    with patch.object(prefill, "_send_multipart_locked"):
                        assert queue.pop_transferred() == []
                    queue.resolve_deferred_releases()
                    assert window.available_records == 98304
                    assert room not in prefill.transfer_infos
                    receiver.retry_deferred_abort(receiver._next_abort_retry_at)
                else:
                    assert queue.pop_transferred() == []
                queue.resolve_deferred_releases()
                assert window.available_records == 131072
            assert release.call_count == 8
        assert not prefill.transfer_infos
        assert not prefill.req_to_decode_prefix_len
        assert not prefill.request_status
        assert not prefill._deferred_ack_targets

        # Even without a sender, pending writes still gate cleanup and ACK.
        room = 79
        draining = start(request(room).req, None, post)
        prefill._staging_outstanding[room] = 1
        draining.abort()
        assert room in prefill.transfer_infos and room in prefill.request_status
        assert not manager.is_abort_release_safe(room, 1)
        prefill._staging_outstanding.pop(room)
        prefill._maybe_ack_drained_abort(room)
        assert manager.is_abort_release_safe(room, 1)
        assert room not in prefill.transfer_infos and room not in prefill.request_status
        with patch.object(decode, "release_kv_cache") as release:
            assert queue.pop_transferred() == []
            queue.resolve_deferred_releases()
            release.assert_called_once()

        # Reuse a previously abandoned room and protect an actual sender,
        # even if the destination is registered before the sender opens.
        room = 71
        with patch.object(conn, "get_parallel", return_value=NS(num_dp_ranks=1)):
            sender = MooncakeKVSender(prefill, addr, room)
            assert sender.poll() == KVPoll.Bootstrapping
            sender.clear()
            live = start(request(room).req, None, post)
            sender = MooncakeKVSender(prefill, addr, room)
            assert sender.poll() == KVPoll.WaitingForInput
            live.abort()
            assert sender.poll() == KVPoll.Failed
            assert room in prefill.transfer_infos
            sender.clear()
            assert not prefill.transfer_infos and not prefill.request_status
            assert not prefill._early_sender_rooms
            with patch.object(decode, "release_kv_cache") as release:
                assert queue.pop_transferred() == []
                queue.resolve_deferred_releases()
                release.assert_called_once()

        # Only the leader dispatches the asynchronous HTTP call. Exercise both
        # sides of the dispatch boundary with a real single-worker executor.
        from concurrent.futures import ThreadPoolExecutor
        from sglang.srt.disaggregation.prefill import (
            PrefillBootstrapQueue,
            SchedulerDisaggregationPrefillMixin,
            TransferBackend,
        )

        prefill.failure_lock = Lock()
        prefill.failure_records = {}
        prefill.bootstrap_timeout = 21600
        indices = Mock()
        indices.alloc.return_value = 3
        scheduler = NS(
            req_to_metadata_buffer_idx_allocator=indices,
            clear_pending_chunk_send=Mock(),
            disagg_prefill_inflight_queue=[],
            scheduler_stage_metrics=None,
            attn_tp_cpu_group=dist.group.WORLD,
            attn_cp_cpu_group=dist.group.WORLD,
            output_streamer=Mock(),
            token_to_kv_pool_allocator=NS(page_size=256),
        )
        bootstrap = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        bootstrap.scheduler = scheduler
        bootstrap.req_to_metadata_buffer_idx_allocator = indices
        bootstrap.max_total_num_tokens = 131072
        bootstrap.kv_manager = prefill
        bootstrap.bootstrap_port = 8998
        bootstrap.transfer_backend = TransferBackend.MOONCAKE

        def create(rid):
            req = request(room).req
            req.rid = rid
            req.origin_input_ids = range(32768)
            req.bootstrap_host = "127.0.0.1"
            req.disagg_prefill_dp_rank = 0
            req.sampling_params = NS()
            req.metadata_buffer_index = -1
            req.kv = NS(holds_kv=False, holds_mamba=False)
            with patch.object(conn, "get_parallel", return_value=NS(num_dp_ranks=1)):
                assert bootstrap.create_sender(req, 1)
            return req

        def cancel_waiting(req):
            SchedulerDisaggregationPrefillMixin.release_aborted_prefill_waiting_req(
                scheduler, req
            )
            assert scheduler.disagg_prefill_inflight_queue == [req]
            SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue(
                scheduler
            )
            if room in prefill._staging_outstanding:
                assert req.metadata_buffer_index == 3
                assert scheduler.disagg_prefill_inflight_queue == [req]
            else:
                assert req.metadata_buffer_index == -1 and not req.pending_bootstrap

        def drain():
            with patch.object(decode, "release_kv_cache") as release:
                assert queue.pop_transferred() == []
                queue.resolve_deferred_releases()
                release.assert_called_once()
            assert window.available_records == 131072

        def check_clean():
            assert not prefill._early_sender_rooms
            assert not prefill.transfer_infos and not prefill.request_status
            assert not prefill.req_to_decode_prefix_len and not prefill.failure_records
            assert not prefill._deferred_ack_targets

        for room in range(81, 89):
            receiver = start(request(room).req, None, post)
            req = create(str(room))
            assert bootstrap.finalize_bootstrap(req)
            if room == 88:
                prefill._staging_outstanding[room] = 1
            if room % 2:
                receiver.abort()
            cancel_waiting(req)
            if not room % 2:
                receiver.abort()
            if room == 88:
                assert not manager.is_abort_release_safe(room, 1)
                assert room in prefill._deferred_ack_targets
                prefill._staging_outstanding.pop(room)
                prefill._maybe_ack_drained_abort(room)
                SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue(
                    scheduler
                )
                assert req.metadata_buffer_index == -1
            drain()
        assert indices.free.call_count == 8
        check_clean()
        reused = create(str(room)).disagg_kv_sender
        assert reused.poll() == KVPoll.Bootstrapping
        reused.clear()

        session = manager._get_prefill_recompute_session()
        for in_flight in (False, True):
            room += 1
            sent, unblock = Event(), Event()

            def slow_http(*args, **kwargs):
                sent.set()
                assert unblock.wait(20)
                return NS(status_code=503, text="late")

            session.post.reset_mock()
            session.post.side_effect = slow_http
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    if not in_flight:
                        pool.submit(unblock.wait, 20)
                    receiver = start(request(room).req, None, post)
                    if rank == 0:
                        pool.submit(*executor.submit.call_args.args)
                        if in_flight:
                            assert sent.wait(5)
                    dist.barrier()
                    receiver.abort()
                    drain()
                finally:
                    unblock.set()
            check_clean()
            assert session.post.call_count == int(rank == 0 and in_flight)

        # Deliver the already-sent POST to all P ranks after the ABORT/ACK.
        # It must fail immediately, including when the room has been reused.
        payload = [session.post.call_args.kwargs["json"] if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        old_rid = payload[0]["rid"]
        old_abort = aborts[-1]
        late = create(old_rid).disagg_kv_sender
        assert late.poll() == KVPoll.Failed
        with pytest.raises(conn.KVTransferError):
            late.failure_exception()
        check_clean()
        receiver = start(request(room).req, None, post)
        current = [executor.submit.call_args.args[-1]["rid"] if rank == 0 else None]
        dist.broadcast_object_list(current, src=0)
        assert current[0] != old_rid
        req = create(current[0])
        assert req.disagg_kv_sender.poll() == KVPoll.WaitingForInput
        post(old_abort)
        assert req.disagg_kv_sender.poll() == KVPoll.WaitingForInput
        stale = create(old_rid).disagg_kv_sender
        assert stale.poll() == KVPoll.Failed
        with pytest.raises(conn.KVTransferError):
            stale.failure_exception()
        assert req.disagg_kv_sender.poll() == KVPoll.WaitingForInput
        assert bootstrap.finalize_bootstrap(req)
        cancel_waiting(req)
        receiver.abort()
        drain()
        check_clean()
        _check_success_rebootstrap(
            rank, queue, decode, pre, prefill, manager, post, executor
        )
    finally:
        prefill._stopped = True
        incoming.put(None)
        prefill._worker_threads[0].join(5)
        assert not prefill._worker_threads[0].is_alive()


def _check_success_rebootstrap(
    rank, queue, decode, pre, prefill, manager, post, executor
):
    """Run consecutive transfers under the four P/D scheduling orderings."""
    from collections import defaultdict
    from queue import SimpleQueue

    from sglang.srt.disaggregation import prefill as pf
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.disaggregation.common import conn
    from sglang.srt.disaggregation.common.utils import TransferKVChunk
    from scripts.validation.tests.test_v4_paged_tp4 import request

    window = pre.token_to_kv_pool.pd_c4_window
    rooms = queue.metadata_buffers.bootstrap_room
    manager.get_session_id = lambda: "decode:7000"
    pre.transfer_backend = pf.TransferBackend.MOONCAKE
    pre.queue = []
    pre.pending_reqs = []
    pre._check_if_req_exceed_kv_capacity = Mock(return_value=False)
    pre._resolve_prefill_dp_rank = Mock(return_value=None)
    prefill.enable_staging = False
    prefill._staging_outstanding = defaultdict(int)
    prefill.session_lock = Lock()
    prefill.failed_sessions = set()
    prefill.state_layout_rejections = {}
    prefill.kv_args = NS(kv_data_ptrs=[1])
    prefill.kv_item_lens_sum = prefill.state_item_lens_sum = 1
    prefill.decode_kv_args_table = {
        "decode:7000": NS(
            requires_dcp_relayout=False,
            requires_direct_kv=False,
            dst_kv_ptrs=[1],
            dst_kv_layer_ids=[0],
            dst_kv_item_len=16,
            dst_attn_tp_size=4,
            dst_aux_ptrs=[2],
        )
    }
    prefill._get_dsa_cache_transfer_skip_flags = lambda reg: (False, False)
    prefill.send_kvcache = Mock(return_value=0)
    prefill.bootstrap_port = 8998
    prefill.send_kv_status_message = lambda **kw: manager.apply_prefill_status(
        bootstrap_room=kw["bootstrap_room"], status=kw["status"], prefill_rank=rank
    )

    def send_aux(peer, *_):
        rooms[0, 0] = peer.room
        return 0

    prefill.send_aux = send_aux
    indices = Mock()
    indices.alloc.return_value = 1
    scheduler = Mock(
        attn_tp_cpu_group=dist.group.WORLD,
        attn_cp_cpu_group=dist.group.WORLD,
        req_to_metadata_buffer_idx_allocator=indices,
        token_to_kv_pool_allocator=NS(page_size=256),
    )
    bootstrap = pf.PrefillBootstrapQueue.__new__(pf.PrefillBootstrapQueue)
    bootstrap.scheduler = scheduler
    bootstrap.scheduler_stage_metrics = None
    bootstrap.pp_size = 1
    bootstrap.queue = []
    bootstrap.req_to_metadata_buffer_idx_allocator = indices
    bootstrap.max_total_num_tokens = 131072
    bootstrap.kv_manager = prefill
    bootstrap.bootstrap_port = 8998
    bootstrap.transfer_backend = pre.transfer_backend

    def publish(req, replay):
        executor.reset_mock()
        pre.add(req, is_retracted=replay)
        entry = pre.pending_reqs.pop()
        assert pre.queue.pop() is entry and entry.is_rebootstrap == replay
        receiver = entry.kv_receiver
        room = receiver.bootstrap_room
        receiver.bootstrap_infos = [dict(is_dummy=False)]
        receiver.required_dst_info_num = 1
        receiver._connect_to_bootstrap_server = lambda _: (
            NS(send_multipart=post),
            Lock(),
        )
        manager.required_prefill_response_num_table[room] = 1
        manager.update_status(room, KVPoll.WaitingForInput)
        req.build_rebootstrap_payload = lambda: {
            "rid": req.rid,
            "bootstrap_room": req.bootstrap_room,
        }
        ids = torch.arange(256, 256 + len(req.origin_input_ids) + len(req.output_ids))
        pre._send_kv_metadata(entry, ids, 256)
        queue.add(entry)
        if not replay:
            executor.submit.assert_not_called()
            return dict(rid=req.rid, bootstrap_room=req.bootstrap_room)
        args = [executor.submit.call_args.args[-1] if rank == 0 else None]
        dist.broadcast_object_list(args, src=0)
        assert args[0]["bootstrap_room"] == room
        assert room in window.pending and room in prefill.transfer_infos
        return args[0]

    def intake(payload, tokens, *, duplicate=False):
        req = request(payload["bootstrap_room"]).req
        req.rid = payload["rid"]
        req.bootstrap_host = "127.0.0.1"
        req.disagg_prefill_dp_rank = 0
        req.origin_input_ids = range(tokens)
        req.metadata_buffer_index = -1
        req.sampling_params = NS()
        req.to_finish = None
        req.cache_request_handle = None
        req.return_routed_experts = False
        req.time_stats.compute_and_observe_kv_transfer_metrics.return_value = {}
        bootstrap.add(req, 1)
        if duplicate:
            req.kv = NS(holds_kv=False, holds_mamba=False)
            assert bootstrap.pop_bootstrapped() == []
            assert isinstance(req.finished_reason, pf.FINISH_ABORT)
            assert req.metadata_buffer_index == -1 and not bootstrap.queue
            return req
        assert bootstrap.pop_bootstrapped() == [req]
        assert not bootstrap.queue
        return req

    def reject_duplicate(source):
        room = source.bootstrap_room
        owner = source.disagg_kv_sender
        status = owner.poll()
        peers = prefill.transfer_infos.get(room)
        # A rejection must not consume room-scoped state from the owner.
        prefill.req_to_decode_prefix_len[room] = 256
        prefill.failure_records[room] = "owner reason"
        allocations = indices.alloc.call_count
        contender = intake(
            dict(rid="duplicate", bootstrap_room=room), 32768, duplicate=True
        )
        rejected = contender.disagg_kv_sender
        assert not rejected._owns_bootstrap_room
        assert rejected.poll() == KVPoll.Failed
        assert rejected.poll_pp_consensus() == KVPoll.Failed
        assert indices.alloc.call_count == allocations
        rejected.abort()
        rejected.clear()
        rejected.clear_after_terminal_abort()
        with pytest.raises(conn.KVTransferError, match="Duplicate"):
            rejected.pop_decode_prefix_len()
        with pytest.raises(conn.KVTransferError, match="Duplicate"):
            rejected.send(np.arange(128, dtype=np.int32))
        assert owner.poll() == prefill.request_status[room] == status
        assert room in prefill._early_sender_rooms
        assert prefill.transfer_infos.get(room) is peers
        assert prefill.req_to_decode_prefix_len.pop(room) == 256
        assert prefill.failure_records.pop(room) == "owner reason"

    def transfer(source, req):
        work = SimpleQueue()
        pages = source.disagg_kv_sender.num_kv_indices
        work.put(
            TransferKVChunk(
                source.bootstrap_room,
                np.arange(pages, dtype=np.int32),
                slice(0, pages),
                True,
                source.metadata_buffer_index,
                None,
            )
        )
        work.put(None)
        prefill.transfer_worker(work, Mock())
        assert len(prefill.send_kvcache.call_args.args[3]) == pages
        assert source.disagg_kv_sender.poll() == KVPoll.Success
        assert queue.pop_transferred() == []
        assert queue.pop_transferred() == [req]
        assert not window.pending and window.available_records == 131072

    def retire(source, delay=False):
        scheduler.disagg_prefill_inflight_queue = [source]
        original = source.disagg_kv_sender.clear
        if delay:
            source.disagg_kv_sender.clear = Mock()
        process = (
            pf.SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue
        )
        assert process(scheduler) == [source]
        return original if delay else lambda: None

    with (
        patch.object(pf, "release_kv_cache"),
        patch.object(pf, "should_force_retry", return_value=False),
        patch.object(conn, "get_parallel", return_value=NS(num_dp_ranks=1)),
        patch.object(
            decode,
            "get_disagg",
            return_value=NS(
                disaggregation_decode_allocation_policy="early",
                disaggregation_decode_retraction_backup="recompute",
            ),
        ),
    ):
        scheduler.metrics_reporter.enable_metrics = False
        scheduler.clear_pending_chunk_send = Mock()
        scheduler.handle_bootstrap_failure = lambda req: (
            pf.SchedulerDisaggregationPrefillMixin.handle_bootstrap_failure(
                scheduler, req
            )
        )
        for origin, order in enumerate(("before", "metadata", "http", "rank3"), 101):
            req = request(origin).req
            req.bootstrap_host, req.bootstrap_port = "127.0.0.1", 8998
            req.origin_input_ids = range(32768)
            req.output_ids = []
            req.to_finish = None
            source = intake(publish(req, False), len(req.origin_input_ids))
            assert source.bootstrap_room == origin
            if order == "before":
                with patch.object(pf, "get_parallel", return_value=NS(tp_rank=rank)):
                    reject_duplicate(source)
            transfer(source, req)
            if order == "before":
                with patch.object(pf, "get_parallel", return_value=NS(tp_rank=rank)):
                    reject_duplicate(source)  # Success, but the sender is still live.
                assert prefill.send_kvcache.call_count == 1
            assert req.output_ids == [42]
            # Replay the last emitted token twice, first without and then
            # with another committed output in the prefix.
            seen = {origin}
            for step in range(2):
                if order == "before":
                    retire(source)
                elif order == "rank3":
                    clear = retire(source, delay=rank == 3)
                req.output_ids.append(80 + step)
                expected = list(req.output_ids)
                payload = publish(req, True)
                assert req.output_ids == expected[:-1]
                assert req.pd_rebootstrap_forced_output_id == expected[-1]
                if order == "metadata":
                    retire(source)
                elif order == "rank3":
                    clear()
                next_source = intake(
                    payload, len(req.origin_input_ids) + len(req.output_ids)
                )
                if order == "http":
                    retire(source)
                room = next_source.bootstrap_room
                assert room not in seen and 0 < room < 2**63
                seen.add(room)
                assert req.rid == str(origin) and req.bootstrap_room == origin
                assert prefill.request_status[room] == KVPoll.WaitingForInput
                assert room in prefill.transfer_infos
                transfer(next_source, req)
                assert req.output_ids == expected
                assert req.pd_rebootstrap_forced_output_id is None
                source = next_source
            retire(source)
            assert not prefill.transfer_infos and not prefill.request_status
            assert not prefill._early_sender_rooms and not prefill.failure_records
            assert (
                not manager.request_status and not manager._deferred_abort_ack_tracker
            )
        assert prefill.send_kvcache.call_count == indices.free.call_count == 12

        # Only rank 3 still holds an ACK tracker for the next candidate.
        # Also rule out the original client room and a live rank-1 receiver.
        blocked = pre._c4_room_counter + 1
        if rank == 3:
            manager.register_deferred_abort_room(blocked)
        if rank == 1:
            manager.request_status[blocked + 1] = KVPoll.Bootstrapping
        assert pre._new_c4_rebootstrap_room(blocked + 2) == blocked + 3
        manager.clear_deferred_abort_state(blocked)
        manager.request_status.pop(blocked + 1, None)

        # Rank 3 cancels while all four workers still read the source. Exercise
        # both a late failing peer and a late peer that did not receive ABORT.
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        process = (
            pf.SchedulerDisaggregationPrefillMixin.process_disagg_prefill_inflight_queue
        )
        scheduler.handle_inflight_transfer_failure = lambda src: (
            pf.SchedulerDisaggregationPrefillMixin.handle_inflight_transfer_failure(
                scheduler, src
            )
        )
        scheduler.metrics_reporter.enable_metrics = False
        prefill.disaggregation_mode = pf.DisaggregationMode.PREFILL
        for late in (3, 0):
            room = 250 + late
            req = request(room).req
            req.bootstrap_host, req.bootstrap_port = "127.0.0.1", 8998
            req.origin_input_ids = range(32768)
            req.output_ids = []
            req.to_finish = None
            source = intake(publish(req, False), len(req.origin_input_ids))
            scheduler.disagg_prefill_inflight_queue = [source]
            indices.free.reset_mock()
            work = SimpleQueue()
            prefill.transfer_queues = [work]
            started, resume = Event(), Event()
            physical = ["A"]
            observed = []

            def read_source(*args, **kwargs):
                started.set()
                assert resume.wait(20)
                observed.append((physical[0], source.metadata_buffer_index))
                return 0

            prefill.send_kvcache = Mock(side_effect=read_source)

            def reuse_page(*args, **kwargs):
                physical[0] = "B"

            def enqueue(last):
                prefill.add_transfer_request(
                    room,
                    np.arange(64, dtype=np.int32),
                    slice(0, 64),
                    last,
                    aux_index=source.metadata_buffer_index,
                )

            last = late == 3
            enqueue(last)
            assert prefill._staging_outstanding[room] == 1
            with (
                ThreadPoolExecutor(max_workers=1) as pool,
                patch.object(pf, "release_kv_cache", side_effect=reuse_page) as release,
                patch.object(pf, "get_parallel", return_value=NS(tp_rank=rank)),
            ):
                worker = pool.submit(prefill.transfer_worker, work, Mock())
                try:
                    assert started.wait(10)
                    if not last:
                        enqueue(True)  # Queued behind the reader, must be discarded.
                    assert prefill._staging_outstanding[room] == (1 if last else 2)
                    dist.barrier()
                    if rank == 3:
                        queue.queue[0].kv_receiver.abort()
                        assert prefill.request_status[room] == KVPoll.Failed
                        assert not manager.is_abort_release_safe(room, 1)
                    assert process(scheduler) == []
                    assert prefill.request_status[room] == KVPoll.Failed
                    enqueue(True)
                    assert prefill._staging_outstanding[room] == (1 if last else 2)
                    work.put(None)
                    if rank != late:
                        resume.set()
                        worker.result(timeout=10)
                    assert process(scheduler) == []
                    assert scheduler.disagg_prefill_inflight_queue == [source]
                    release.assert_not_called()
                    indices.free.assert_not_called()
                    assert room in prefill._early_sender_rooms
                finally:
                    resume.set()
                worker.result(timeout=10)
                assert observed == [("A", 1)]
                assert room not in prefill._staging_outstanding
                # An unconfirmed backend write still owns the source after the
                # worker returns. Clear the injected fault only in this test.
                if rank == late:
                    prefill.poison_deferred_ack_room(room)
                assert process(scheduler) == []
                release.assert_not_called()
                indices.free.assert_not_called()
                prefill._deferred_ack_poisoned_rooms.discard(room)
                assert process(scheduler) == [source]
                assert process(scheduler) == []
                release.assert_called_once()
                indices.free.assert_called_once_with(1)
                assert physical == ["B"]
                assert not prefill._early_sender_rooms and not prefill.failure_records
                assert not prefill.request_status and not prefill.transfer_infos
            with patch.object(decode, "release_kv_cache") as free:
                assert queue.pop_transferred() == []
                queue.resolve_deferred_releases()
                free.assert_called_once()
            assert window.available_records == 131072


def test_c4_failure_is_collective(tmp_path, monkeypatch):
    root = os.environ.get("HISPARSE_NATIVE_SOURCE_ROOT")
    if not root or not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Requires the patched SGLang checkout and Gloo")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("ULACACHE_C4_AUDIT_DIR", raising=False)
    torch.multiprocessing.spawn(
        _worker,
        args=(Path(root).resolve(), (tmp_path / "rendezvous").as_uri()),
        nprocs=4,
    )
