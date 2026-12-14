"""Real TP polling and cleanup with a failed C4 layer and simulated CUDA fences."""

from datetime import timedelta
import os
from pathlib import Path
import sys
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
    finally:
        dist.destroy_process_group()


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
