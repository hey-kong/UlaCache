"""Reconcile completed C4 publications with the native greedy client."""

import io
import json
from types import SimpleNamespace

import pytest

from scripts.validation import glm53_h20
from scripts.validation.check_v4_results import publications


def receipts(directory, attempts):
    # Different wire room for each transfer, even on the same Decode request.
    for rank in range(4):
        with (directory / f"c4-rank-{rank}.jsonl").open("w") as stream:
            for generation, (rid, count, tokens) in enumerate(attempts, start=1):
                event = dict(
                    rank=rank,
                    rid=rid,
                    room=100 + generation,
                    generation=generation,
                    retraction_count=count,
                    rebootstrap=count > 0,
                    tokens=tokens,
                    layers=21,
                    rows_per_layer=len(range(rank, tokens // 4, 4)),
                )
                print(json.dumps(event), file=stream)


@pytest.mark.parametrize(
    "retracts,attempts,error",
    [
        (0, [], None),
        (2, [(1, 19), (2, 22)], None),
        (2, [(1, 20), (2, 20)], None),
        (2, [(1, 20)], "Missing"),
        (2, [(1, 20), (2, 21), (3, 22)], "Unexpected"),
        (0, [(1, 20)], "Unexpected"),
        (2, [(1, 20), (3, 21)], "Missing"),
        (2, [(1, 20), (1, 21)], "Duplicate"),
        (2, [(1, 20), (2, 23)], "prefix length"),
        (2, [(1, 18), (2, 22)], "prefix length"),
        (2, [(1, 21), (2, 20)], "prefix length"),
    ],
)
def test_exact_replays_and_boundary_token(tmp_path, retracts, attempts, error):
    report = dict(
        inputs=[dict(key="x", input_ids=[2] * 19)],
        batch=1,
        rounds=1,
        warmup_tokens=0,
        output_tokens=4,
        retracts=retracts,
        results=[dict(key="x", rid="a", ids=[1, 2, 3, 4], retracts=retracts)],
    )
    receipts(tmp_path, [("a", 0, 19)] + [("a", i, n) for i, n in attempts])
    if error:
        with pytest.raises(ValueError, match=error):
            publications(tmp_path, report, False)
    else:
        assert publications(tmp_path, report, False) == dict(
            transfers=1 + retracts, replays=retracts
        )


def test_audit_matches_server_ids_across_rounds_and_separates_warmup(
    tmp_path, monkeypatch
):
    dataset = tmp_path / "input.jsonl"
    dataset.write_text(json.dumps(dict(key="same", input_ids=[1] * 19)))
    replies = iter([("warmup", 1), ("first", 0), ("second", 1)])

    def respond(request, timeout):
        rid, count = next(replies)
        tokens = json.loads(request.data)["sampling_params"]["max_new_tokens"]
        meta = dict(id=rid, num_retractions=count, completion_tokens=tokens)
        body = dict(output_ids=[7] * tokens, meta_info=meta)
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(glm53_h20, "urlopen", respond)
    args = SimpleNamespace(
        dataset=dataset, batch=1, rounds=2, warmup=2, output=4, url="http://local"
    )
    report = glm53_h20.benchmark(args)
    assert report["output_tokens"] == 8 and report["retracts"] == 1
    initial = [
        ("warmup", 0, 19),
        ("warmup", 1, 19),
        ("first", 0, 19),
        ("second", 0, 19),
    ]
    receipts(tmp_path, initial + [("second", 1, 20)])
    assert publications(tmp_path, report, True) == dict(transfers=5, replays=2)
    with pytest.raises(ValueError, match="total"):
        publications(tmp_path, dict(report, retracts=2), False)
    # Same total and identical prompts, but a replay credited to the wrong round.
    receipts(tmp_path, initial + [("first", 1, 20)])
    with pytest.raises(ValueError, match="Missing"):
        publications(tmp_path, report, True)
    receipts(tmp_path, initial)
    report["results"][1]["retracts"] = report["retracts"] = 0
    assert publications(tmp_path, report, False) == dict(transfers=4, replays=1)
    with pytest.raises(ValueError, match="timed"):
        publications(tmp_path, report, True)


@pytest.mark.parametrize(
    "field,value,error",
    [("layers", 1, "layer count"), ("room", 101, "Reused"), ("room", 102, "Reused")],
)
def test_replay_preserves_layers_and_never_recycles_a_room(
    tmp_path, field, value, error
):
    report = dict(
        inputs=[dict(key="x", input_ids=[2] * 19)],
        batch=1,
        rounds=1,
        warmup_tokens=0,
        output_tokens=4,
        retracts=2,
        results=[dict(key="x", rid="a", ids=[1, 2, 3, 4], retracts=2)],
    )
    receipts(tmp_path, [("a", 0, 19), ("a", 1, 20), ("a", 2, 21)])
    assert publications(tmp_path, report, True) == dict(transfers=3, replays=2)
    for path in tmp_path.glob("c4-rank-*.jsonl"):
        items = list(map(json.loads, path.read_text().splitlines()))
        items[-1][field] = value  # All owners agree, generation is still distinct.
        path.write_text("".join(json.dumps(item) + "\n" for item in items))
    with pytest.raises(ValueError, match=error):
        publications(tmp_path, report, True)
