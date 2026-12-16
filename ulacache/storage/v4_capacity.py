"""Per-rank capacity accounting for V4's existing four striped C4 owners."""

from dataclasses import dataclass
from math import ceil

from ulacache.eviction.lru import presence_metadata_bytes
from ulacache.storage.capacity import (
    CacheCapacityPlan,
    CacheMemoryUsage,
    plan_cache_capacity,
    shared_host_workspace_bytes,
)

PAGE = 256
OWNERS = 4
RATIO = 4
ROWS = PAGE // RATIO


def align(n, width=PAGE):
    return (n + width - 1) // width * width


@dataclass(frozen=True)
class C4Capacity:
    """The native configurator supplies actual layout, layers and SWA/state sizes."""

    requests: int
    context: int
    queries: int
    topk: int
    writes: int
    prefill_rows: int
    layers: int
    page_bytes: int
    index_bytes_per_row: float
    c128_bytes_per_token: float
    swa_and_state_bytes: int
    receive_tokens: int
    graph_bytes: int
    communication_bytes: int
    runtime_slack_bytes: int

    def __post_init__(self):
        if (
            min(
                self.requests,
                self.context,
                self.topk,
                self.prefill_rows,
                self.layers,
                self.page_bytes,
                self.index_bytes_per_row,
                self.c128_bytes_per_token,
                self.swa_and_state_bytes,
            )
            <= 0
            or self.queries < self.requests
            or self.writes < max(ROWS, self.queries)
            or min(self.graph_bytes, self.communication_bytes, self.receive_tokens) < 0
        ):
            raise ValueError("Invalid V4 TP4 capacity geometry")
        if self.graph_bytes + self.communication_bytes > self.runtime_slack_bytes:
            raise ValueError(
                f"C4 runtime estimates (graph={self.graph_bytes}, "
                f"communication={self.communication_bytes}) exceed SGLang "
                f"runtime slack ({self.runtime_slack_bytes} bytes) outside "
                "--mem-fraction-static"
            )
        if self.receive_tokens and (
            self.receive_tokens % PAGE or self.receive_tokens < self.context
        ):
            raise ValueError("PD receive window must fit one full page-aligned context")
        if max(self.exported * OWNERS, self.context * (self.requests + 1)) >= 2**31:
            raise ValueError("V4 request or owner workspace exceeds int32 indexing")

    @property
    def exported(self):
        return max(self.queries * (self.topk + 1), self.prefill_rows)

    @property
    def minimum_device(self):
        # Even disjoint Top-k results on four peers can all target one owner.
        # The reserved full page stripes over all four owners.
        return align((self.exported * OWNERS + ROWS // OWNERS) * RATIO)

    def runtime_breakdown(self):
        """Estimates for future allocations within SGLang's existing slack."""
        return dict(
            slack=self.runtime_slack_bytes,
            graph=self.graph_bytes,
            communication=self.communication_bytes,
            remaining=self.runtime_slack_bytes
            - self.graph_bytes
            - self.communication_bytes,
        )

    def breakdown(self, device, host):
        """Static device and pinned host allocations only, in bytes per rank."""
        gpu, cpu = device // RATIO, host // RATIO
        full = (device + host) * OWNERS
        banks, q, k = self.layers, self.queries, self.topk
        gather = max(q * k, self.prefill_rows)
        # RecordOwnerPagedResidency exports all padded consumers before
        # deduplication. NativePagedResidency also reserves a current row.
        union = max(self.exported * OWNERS + 1, gpu + 1, self.writes)
        directory = banks * (16 * (gpu + cpu) + 12 * gpu + 8 * cpu + 16)
        rings = banks * presence_metadata_bytes(gpu)
        # Two remap banks, owner IPC inputs, lookup scratch and writer indices.
        lookup = 4 * (
            2 * banks * q * k
            + (OWNERS + 1) * self.exported
            + 2 * gather
            + self.prefill_rows
            + 5 * self.writes
        )
        # One attention workspace reused in serial C4 layer order. Each
        # independent native compressor has a staging bank and padding slot.
        scratch_pages = align(gather, ROWS) // ROWS + banks * (self.writes // ROWS + 1)
        if self.receive_tokens:
            scratch_pages += self.writes // ROWS + 1
        # Include native physical-page padding, full-to-SWA map, allocator,
        # req_to_token, IPC descriptors, counters, frames and alignment slack.
        # SGLang gets the usable history (one owner-striped page reserved).
        # Each native pool adds one logical page of *its own* compressed rows.
        native_tokens = full - PAGE
        tables = (
            16 * full
            + 8 * (self.requests + 1) * (self.context + PAGE)
            + 32 * q
            + 4096 * banks
            + 2**20
        )
        return dict(
            c4_gpu=banks * (device // PAGE) * self.page_bytes,
            index_keys=ceil(
                (native_tokens // RATIO + PAGE) * banks * self.index_bytes_per_row
            ),
            c128=ceil((native_tokens + PAGE * 128) * self.c128_bytes_per_token),
            swa_and_state=self.swa_and_state_bytes,
            metadata=tables + directory + rings,
            workspace=lookup
            + scratch_pages * self.page_bytes
            + shared_host_workspace_bytes(union, banks, gpu),
            c4_host=banks * (host // PAGE) * self.page_bytes,
            receive_host=banks * (self.receive_tokens // PAGE) * self.page_bytes,
        )

    def usage(self, device, host):
        charges = self.breakdown(device, host)
        pinned = charges.pop("c4_host") + charges.pop("receive_host")
        return CacheMemoryUsage(sum(charges.values()), pinned)

    def plan(
        self, budget, *, device=None, host=None, device_floor=PAGE, host_floor=PAGE
    ):
        minimum = max(self.minimum_device, device_floor)
        if (
            device_floor < PAGE
            or host_floor < PAGE
            or device_floor % PAGE
            or host_floor % PAGE
        ):
            raise ValueError("V4 owner capacity floors must use full pages")
        # Bound history by the full request table, allowing the working set
        # to exceed that bound for short-context correctness runs.
        limit = min(
            (2**31 - 1) // OWNERS // PAGE * PAGE,
            max(
                minimum + host_floor,
                align(ceil(self.requests * align(self.context) / OWNERS) + PAGE),
            ),
        )
        if device is None and host is None:
            plan = plan_cache_capacity(
                memory_budget=budget,
                measure_memory_usage=self.usage,
                minimum_device_token_capacity=minimum,
                minimum_host_token_capacity=host_floor,
                maximum_token_capacity_per_owner=limit,
                page_size=PAGE,
                storage_owner_count=OWNERS,
            )
        else:
            if (
                device is None
                or host is None
                or device < minimum
                or host < host_floor
                or device % PAGE
                or host % PAGE
                or (device + host) * OWNERS >= 2**31
            ):
                raise ValueError(
                    f"Use paired page256 owner capacities, device >= {minimum}, host >= {host_floor}"
                )
            plan = CacheCapacityPlan(
                device, host, OWNERS, self.usage(device, host), budget
            )
        plan.validate_memory_budget()
        if plan.usable_history_token_capacity(PAGE) < max(
            self.receive_tokens, align(self.context)
        ):
            raise ValueError("Insufficient KV for one full context and its rebootstrap")
        return plan
