"""CPU workload and HTTP contracts for fixed-length V4 streaming measurements."""

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from scripts.validation import v4_sharegpt as client


def test_packed_sharegpt_prompts_have_no_padding_or_wraparound():
    data = [{"conversations": [{"value": "ABC"}, {"value": "DEF"}]}]
    tokenizer = NS(encode=lambda text, add_special_tokens: list(text.encode()))
    rows = list(client.prompts(data, tokenizer, 4, 2, 0))
    assert bytes(rows[0]["input_ids"] + rows[1]["input_ids"]) == b"ABC\nDEF\n"
    with pytest.raises(ValueError, match="Only 2"):
        list(client.prompts(data, tokenizer, 4, 3, 0))


@pytest.mark.parametrize(
    "fault,count,length,output,retractions,burst_size",
    [
        (None, 256, 3, 3, (0,), 256),
        (None, 256, 3, 3, (0, 1), 256),
        (None, 256, 3, 3, (1,), 256),
        (None, 2, 32768, 8192, (0,), 256),
        (None, 2, 32768, 8192, (0,), 8192),
        ("prompt", 2, 3, 3, (0,), 256),
        ("draft", 2, 3, 3, (0,), 256),
        ("truncated", 2, 3, 3, (0,), 256),
    ],
)
def test_v4_streaming_http_contract(
    tmp_path, fault, count, length, output, retractions, burst_size
):
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    dataset = tmp_path / "test.jsonl"
    dataset.write_text(
        "".join(
            json.dumps(dict(key=i, input_ids=[i] * length)) + "\n" for i in range(count)
        )
    )
    args = NS(
        input=length,
        output=output,
        count=count,
        concurrency=count,
        dataset=dataset,
        stream_output_mode="incremental",
        warmup=1,
        timeout=30,
        report=tmp_path / "report.json",
    )
    calls = []
    request_ids = []

    async def serve(request):
        body = await request.json()
        params = body["sampling_params"]
        assert body["stream"] and params["ignore_eos"] and params["temperature"] == 0
        n = params["max_new_tokens"]
        calls.append(n)
        request_ids.append(body["rid"])
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        key = body["input_ids"][0]
        end = n - int(n > 1 and fault == "truncated")
        for start in range(0, end, burst_size):
            stop = min(start + burst_size, end)
            meta = dict(
                id=body["rid"],
                prompt_tokens=2 if n > 1 and fault == "prompt" else length,
                completion_tokens=stop,
                num_retractions=retractions[key % len(retractions)],
                spec_num_proposed_drafts=int(n > 1 and fault == "draft"),
                finish_reason={"type": "length"} if stop == n else None,
            )
            if key % 2 == 0:
                meta["cached_tokens"] = length
            await resp.write(
                b"data: "
                + json.dumps(
                    dict(output_ids=list(range(start, stop)), meta_info=meta)
                ).encode()
                + b"\n\n"
            )
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def exercise():
        app = web.Application()
        app.router.add_post("/generate", serve)
        async with TestServer(app) as server:
            args.url = str(server.make_url("/"))
            await client.benchmark(args)

    if fault:
        with pytest.raises(
            ValueError, match="request/rank/count|speculative|output budget"
        ):
            asyncio.run(exercise())
        assert not args.report.exists()
        return
    asyncio.run(exercise())
    result = json.loads(args.report.read_text())
    assert calls == [1] + [output] * count
    # SGLang uses startswith in its running, transfer and preallocation queues.
    assert set(request_ids[1:]) == {row["rid"] for row in result["results"]}
    for rid in request_ids:
        assert [other for other in request_ids if other.startswith(rid)] == [rid]
    assert result["requests"] == count and result["retracts"] == sum(
        retractions
    ) * count // len(retractions)
    assert (
        result["output_tokens"] == count * output
        and result["output_tokens_per_second"] > 0
    )
    assert "prefix_cache" not in result
    assert result["ttft_mean_seconds"] >= 0 and result["ttft_p90_seconds"] >= 0
    # HTTP writes may be coalesced into fewer client reads.
    observable = sum(row["observed_token_bursts"] > 1 for row in result["results"])
    stats = ("mean", "p50", "p95", "token_weighted")
    if observable:
        assert all(result[f"tpot_{name}_seconds"] > 0 for name in stats)
    else:
        assert all(result[f"tpot_{name}_seconds"] is None for name in stats)
    assert result["tpot_valid_requests"] == observable
    assert result["tpot_unobservable_requests"] == count - observable
    for row in result["results"]:
        assert row["input_tokens"] == length and row["output_tokens"] == output
        assert row["cached_prefix_tokens"] == (length if row["key"] % 2 == 0 else 0)
        assert (
            1 <= row["observed_token_bursts"] <= (output + burst_size - 1) // burst_size
        )
        if row["observed_token_bursts"] == 1:
            assert row["tpot_seconds"] is None
            continue
        assert row["tpot_seconds"] == pytest.approx(
            (row["last_token_seconds"] - row["ttft_seconds"]) / (output - 1)
        )
