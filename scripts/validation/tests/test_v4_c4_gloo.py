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
    from sglang.srt.disaggregation.common.conn import AbortAck
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVReceiver
    from scripts.validation.tests.test_v4_paged_tp4 import make_window, request

    prefill, manager = _control_peers(rank)
    window = make_window(rank, pages=512, full_pages=512)
    room = 19
    rooms = queue.metadata_buffers.bootstrap_room
    indices = queue.req_to_metadata_buffer_idx_allocator

    for fault in ("abort", "ack", "lost_ack", "outage"):
        aborts, acks = [], []
        blocked = rank == 3 and fault == "outage"

        def send_abort(frames):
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
            assert manager._deferred_abort_generation == generation
            assert not manager._deferred_abort_ack_tracker
            assert not prefill._deferred_ack_targets
            release.assert_called_once()
            indices.free.assert_called_once_with(0)
            receiver.clear.assert_called_once()
            window.require_retired()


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

    def start(req, fail_rank=None):
        def send(frames):
            if frames[0] == ABORT_TAG:
                aborts.append(frames)
                prefill._handle_abort_notification(frames)
            elif rank == fail_rank:
                raise zmq.Again()

        executor.reset_mock()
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
