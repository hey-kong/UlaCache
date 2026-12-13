"""Identity of a canonical native GLM TP4 prefix prior to owner-striped restore."""

import re


def validate_tp4_prefix(meta, fingerprint):
    if not re.fullmatch(
        r"gpustack/GLM-5\.3-W4A8@[0-9a-f]{40}:w4a8-tp4:kv-scaled656-page64", fingerprint
    ):
        raise ValueError("A pinned GLM W4A8 TP4 snapshot identity is required")
    expected = {
        "complete": True,
        "model_fingerprint": fingerprint,
        "world_size": 4,
        "attn_tp_size": 4,
        "source_rank": 0,
        "row_bytes": 656,
        "page_size": 64,
        "draft": None,
    }
    for field, value in expected.items():
        actual = meta.get(field, object())
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Incompatible TP4 prefix {field}")


def check_restore_reports(rows, keys):
    """Every owner must finish publication of the same canonical inputs."""
    if len(rows) != 4 or {r["global_rank"] for r in rows} != set(range(4)):
        raise ValueError("Expected one restore receipt per TP4 rank")
    for row in rows:
        if (
            row["world_size"] != 4
            or row["attn_dp_rank"] != 0
            or row["mtp"]
            or row["model_prefill_forwards"]
            or row["restored_bytes"] <= 0
            or sorted(r["key"] for r in row["native_requests"]) != sorted(keys)
        ):
            raise ValueError("Incomplete TP4 target prefix restore")
