"""Bounded ingress for native, segment-major V4 pages.

Transport uses full-token page numbers. Only the committed compressed records
are published, through the same global-ID writer as a local compressor.
"""

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

from .receive_window import ReceivePageAllocator, ReceivePageLease

logger = logging.getLogger(__name__)


@dataclass
class _Transfer:
    lease: ReceivePageLease
    request: object
    logical_pages: tuple[int, ...]
    tokens: int
    completion: torch.cuda.Event | None = None
    submitted: bool = False
    failed: bool = False


class PagedC4ReceiveWindow:
    page_size = 256  # Queue budgets and native metadata use full tokens.
    degree = 4
    records_per_page = 64

    def __init__(self, pool, rank, full_size, receive_tokens):
        if type(rank) is not int or not 0 <= rank < self.degree:
            raise ValueError("Invalid C4 owner rank")
        if not 0 < receive_tokens <= full_size or receive_tokens % self.page_size:
            raise ValueError("C4 receive tokens must fit the full pool in whole pages")
        if full_size % self.page_size or pool.page_size != self.records_per_page:
            raise ValueError("Expected 256 full tokens and 64 C4 records per page")
        spec = pool.native_binding.cache_specification
        capacity = spec.capacity_plan
        if (
            capacity.logical_record_capacity * self.degree
            != (full_size + self.page_size) // 4
        ):
            raise ValueError("Inconsistent owner namespace or guard page")
        self.chunk_pages = capacity.maximum_write_record_count // self.records_per_page
        if not self.chunk_pages:
            raise ValueError("C4 publication requires at least one page per write")
        self.rank = rank
        self.audit = None
        if directory := os.environ.get("ULACACHE_C4_AUDIT_DIR"):
            self.audit = Path(directory) / f"c4-rank-{rank}.jsonl"
            self.audit.parent.mkdir(parents=True, exist_ok=True)
        self.cache = pool.memory_cache
        self.record_capacity = receive_tokens
        self.full_pages = full_size // self.page_size
        self.pages = ReceivePageAllocator(receive_tokens // self.page_size)
        self.pending = {}
        self._busy = set()
        self.page_bytes = pool.bytes_per_page_padded
        self.device = torch.device(pool.device)
        self.buffers = [
            torch.empty(
                (self.pages.available_pages, self.page_bytes),
                dtype=torch.uint8,
                device="cpu",
                pin_memory=self.device.type == "cuda",
            )
            for _ in pool.native_binding.model_layer_indices
        ]
        # Reserve a leading scratch page so no copy reads the padding slot.
        self.scratch = torch.empty(
            (self.chunk_pages + 1, self.page_bytes),
            dtype=torch.uint8,
            device=self.device,
        )

    @property
    def available_records(self):
        return self.pages.available_pages * self.page_size

    def registration(self, native_infos, c4_views):
        """Substitute only leading C4 pointers. Keep Index and C128 in place."""
        ptrs, sizes, widths = map(list, native_infos)
        count = len(self.buffers)
        if (
            not count
            or len(c4_views) != count
            or len(ptrs) != len(sizes)
            or len(ptrs) != len(widths)
            or len(ptrs) <= count
            or ptrs[:count] != [view.data_ptr() for view in c4_views]
            or widths[:count] != [self.page_bytes] * count
        ):
            raise ValueError("Unexpected native C4 wire order or page geometry")
        ptrs[:count] = [buf.data_ptr() for buf in self.buffers]
        sizes[:count] = [buf.nbytes for buf in self.buffers]
        return ptrs, sizes, widths

    @staticmethod
    def _room(request):
        # A retract owns a new wire destination even while the client Req
        # retains its original routing identity.
        return getattr(request, "c4_rebootstrap_room", None) or request.req.bootstrap_room

    def reserve(self, request, logical_pages, tokens):
        room = self._room(request)
        if (
            logical_pages.dtype != np.int32
            or logical_pages.ndim != 1
            or tokens <= 0
            or len(logical_pages) != (tokens + self.page_size - 1) // self.page_size
        ):
            raise ValueError("Invalid native C4 destination page vector")
        logical = tuple(logical_pages.tolist())
        if (
            len(set(logical)) != len(logical)
            or not 0 < min(logical)
            or max(logical) > self.full_pages
            or self._busy.intersection(logical)
        ):
            raise ValueError("C4 destinations must be live, distinct full pages")
        lease = self.pages.reserve(room, len(logical))
        self.pending[room] = _Transfer(lease, request, logical, tokens)
        self._busy.update(logical)
        return np.asarray(lease.pages, dtype=np.int32)

    def _transfer(self, request):
        transfer = self.pending.get(self._room(request))
        if transfer is None or transfer.request is not request:
            raise ValueError("Stale C4 transfer")
        return transfer

    def require_retired(self, full_pages=None):
        if self.pending and (
            full_pages is None or self._busy.intersection(full_pages.tolist())
        ):
            raise RuntimeError("C4 transfer still owns native pages")

    def publication_failed(self, request):
        return self._transfer(request).failed

    def publication_ready(self, request):
        """Local writers have drained. A failed stripe can drain but never commit."""
        transfer = self._transfer(request)
        event = transfer.completion
        if event is None and transfer.submitted and self.device.type == "cuda":
            raise RuntimeError("Missing CUDA completion event for submitted C4 writes")
        return event is None or event.query()

    def retire(self, request, *, transport_quiesced):
        transfer = self._transfer(request)
        if transport_quiesced is True and not self.publication_ready(request):
            # Exceptional cancellation/drain can bypass the normal TP poll.
            # Wait for this lease's last local writer before releasing either pool.
            transfer.completion.synchronize()
        self.pages.release(transfer.lease, transport_quiesced=transport_quiesced)
        self._busy.difference_update(transfer.logical_pages)
        del self.pending[transfer.lease.key]

    def _record_completion(self):
        if self.device.type != "cuda":
            return None
        return torch.cuda.current_stream(self.device).record_event()

    def _write_stripe(self, transfer):
        rows = self.records_per_page
        valid = transfer.tokens // 4
        # Avoid a blocking CPU-to-device tensor construction between DMA runs.
        page_ids = torch.tensor(
            transfer.logical_pages,
            dtype=torch.long,
            device="cpu",
            pin_memory=self.device.type == "cuda",
        ).to(self.device, non_blocking=True)
        for start in range(0, len(transfer.logical_pages), self.chunk_pages):
            stop = min(start + self.chunk_pages, len(transfer.logical_pages))
            count = min(valid - start * rows, (stop - start) * rows)
            if count <= self.rank:
                break
            # The owner writer maps global IDs to its local directory. Select
            # only our stripe here, preserving source page offsets across gaps.
            offsets = torch.arange(self.rank, count, self.degree, device=self.device)
            logical = page_ids[start:stop]
            ids = (logical[offsets // rows] * rows + offsets % rows).int()
            sources = offsets + rows
            pages = transfer.lease.pages[start:stop]
            # Coalesce contiguous DMA runs. A cancellation can leave gaps.
            runs = []
            begin = 0
            for end in range(1, len(pages) + 1):
                if end == len(pages) or pages[end] != pages[end - 1] + 1:
                    runs.append(
                        (
                            slice(begin + 1, end + 1),
                            slice(pages[begin], pages[end - 1] + 1),
                        )
                    )
                    begin = end
            for layer, buffer in enumerate(self.buffers):
                for dst, src in runs:
                    self.scratch[dst].copy_(buffer[src], non_blocking=True)
                self.cache.write_native_paged_records(layer, ids, self.scratch, sources)

    def publish(self, request) -> bool:
        """Enqueue once after the room gate. Finish after TP agrees on readiness."""
        transfer = self._transfer(request)
        if transfer.failed:
            return False
        if not transfer.submitted:
            transfer.submitted = True
            try:
                self._write_stripe(transfer)
            except Exception:
                # A later layer can fail after earlier DMA was queued. Preserve
                # the lease and vote Failed on the next TP metadata poll.
                transfer.failed = True
                logger.exception(
                    "C4 owner write failed rank=%d room=%s generation=%d",
                    self.rank,
                    transfer.lease.key,
                    transfer.lease.generation,
                )
            # Fence errors must propagate. Without a valid fence the local
            # writer cannot be considered drained.
            transfer.completion = self._record_completion()
            # Even immediate completion must wait for the other owners' votes.
            return False
        if not self.publication_ready(request):
            return False
        written = len(range(self.rank, transfer.tokens // 4, self.degree))
        self.retire(request, transport_quiesced=True)
        if self.audit is not None:
            event = dict(
                rank=self.rank,
                rid=request.req.rid,
                retraction_count=request.req.retraction_count,
                room=int(transfer.lease.key),
                generation=transfer.lease.generation,
                rebootstrap=request.is_rebootstrap,
                tokens=transfer.tokens,
                rows_per_layer=written,
                layers=len(self.buffers),
            )
            with self.audit.open("a") as stream:
                print(json.dumps(event), file=stream)
        logger.info(
            "UlaCache C4 published rank=%d room=%s generation=%d rebootstrap=%s "
            "tokens=%d owner_rows_per_layer=%d layers=%d",
            self.rank,
            transfer.lease.key,
            transfer.lease.generation,
            request.is_rebootstrap,
            transfer.tokens,
            written,
            len(self.buffers),
        )
        return True
