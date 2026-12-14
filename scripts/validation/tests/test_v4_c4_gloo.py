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
    finally:
        dist.destroy_process_group()


def _check_drain_retries(rank, queue, decode):
    """Run both Mooncake control handlers, replacing only the socket transport."""
    from sglang.srt.disaggregation.common.conn import AbortAck
    from sglang.srt.disaggregation.mooncake.conn import (
        MooncakeKVManager,
        MooncakeKVReceiver,
    )
    from scripts.validation.tests.test_v4_paged_tp4 import make_window, request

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
