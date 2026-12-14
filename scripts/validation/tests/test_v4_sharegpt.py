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


@pytest.mark.parametrize("fault", [None, "prompt", "draft", "truncated"])
def test_v4_streaming_http_contract(tmp_path, fault):
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    dataset = tmp_path / "test.jsonl"
    dataset.write_text(
        "".join(json.dumps(dict(key=i, input_ids=[5, 6, 7])) + "\n" for i in range(2))
    )
    args = NS(
        input=3,
        output=3,
        count=2,
        concurrency=2,
        dataset=dataset,
        stream_output_mode="incremental",
        warmup=1,
        timeout=5,
        report=tmp_path / "report.json",
    )
    calls = []

    async def serve(request):
        body = await request.json()
        params = body["sampling_params"]
        assert body["stream"] and params["ignore_eos"] and params["temperature"] == 0
        n = params["max_new_tokens"]
        calls.append(n)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for i in range(n - int(n > 1 and fault == "truncated")):
            meta = dict(
                id=body["rid"],
                prompt_tokens=2 if n > 1 and fault == "prompt" else 3,
                completion_tokens=i + 1,
                num_retractions=1,
                spec_num_proposed_drafts=int(n > 1 and fault == "draft"),
                finish_reason={"type": "length"} if i == n - 1 else None,
            )
            await resp.write(
                b"data: "
                + json.dumps(dict(output_ids=[100 + i], meta_info=meta)).encode()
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
    assert calls == [1, 3, 3]
    assert result["requests"] == 2 and result["retracts"] == 2
    assert result["output_tokens"] == 6 and result["output_tokens_per_second"] > 0
    assert result["ttft_mean_seconds"] >= 0 and result["tpot_mean_seconds"] >= 0
    for row in result["results"]:
        assert row["input_tokens"] == 3 and row["output_tokens"] == 3
        assert row["tpot_seconds"] == pytest.approx(
            (row["last_token_seconds"] - row["ttft_seconds"]) / 2
        )
