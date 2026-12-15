"""Verify launcher flags with the installed SGLang v0.5.22 and router parsers."""

import argparse
from pathlib import Path
import runpy

import sglang
from sglang.srt.server_args import ServerArgs


def main():
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "v4_tp4.py"))
    parser = argparse.ArgumentParser(allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    for role in ("plain", "serve", "prefill", "receiver"):
        for eager in (False, True):
            cmd, _ = cli["launch"](
                cli["parse"](
                    [
                        role,
                        "--dry-run",
                        "--ib",
                        "mlx5_0",
                        "--max-running-requests",
                        "37",
                    ]
                    + (["--eager"] if eager else [])
                )
            )
            raw = parser.parse_args(cmd[3:])
            assert raw.tp_size == raw.moe_dense_tp_size == 4
            assert (
                raw.attn_dp_size
                == raw.dp_size
                == raw.attn_cp_size
                == raw.dcp_size
                == raw.ep_size
                == raw.pp_size
                == 1
            )
            assert raw.kv_cache_dtype == "fp8_e4m3" and raw.page_size == 256
            assert raw.stream_interval == 1 and raw.incremental_streaming_output
            assert raw.speculative_algorithm is None
            assert raw.dsv4_prefill_backend == "flashmla_sparse"
            graph = role != "prefill" and not eager
            assert raw.cuda_graph_backend_decode == ("full" if graph else "disabled")
            assert raw.cuda_graph_backend_prefill == "disabled"
            if graph:
                assert raw.cuda_graph_max_bs_decode == 40
            assert raw.max_running_requests == 37
            assert raw.context_length == 131072 and raw.chunked_prefill_size == 4096
            assert (
                raw.mem_fraction_static == 0.85 and raw.moe_runner_backend == "marlin"
            )
            assert raw.disable_radix_cache
            assert raw.disable_overlap_schedule == (role not in ("prefill", "receiver"))
            if role == "receiver":
                assert raw.disaggregation_decode_retraction_backup == "recompute"
                assert raw.disaggregation_decode_allocation_policy == "early"
            print(role, raw.cuda_graph_backend_decode, "parsed")
    for role in ("prefill", "receiver"):
        for disabled in (False, True):
            argv = [
                role,
                "--input",
                "32768",
                "--output",
                "8192",
                "--max-running-requests",
                "256",
                "--dry-run",
            ]
            if disabled:
                argv.append("--disable-overlap-schedule")
            cmd, env, *_ = cli["launch"](cli["parse"](argv))
            raw = parser.parse_args(cmd[3:])
            assert raw.disable_overlap_schedule is disabled
            assert env["ULACACHE_PD_OVERLAP"] == str(int(not disabled))
            assert (
                not raw.enable_two_batch_overlap and raw.speculative_algorithm is None
            )
            assert raw.disable_radix_cache and raw.max_running_requests == 256
            assert raw.cuda_graph_backend_prefill == "disabled"
            assert raw.cuda_graph_backend_decode == (
                "disabled" if role == "prefill" else "full"
            )
            if role == "receiver":
                assert raw.cuda_graph_max_bs_decode == 256
            print(role, "TP4", "overlap", not disabled, "parsed at 256")
    root = Path(sglang.__file__).resolve().parents[2]
    path = root / "sgl-model-gateway/bindings/python/src/sglang_router/router_args.py"
    router = runpy.run_path(str(path))["RouterArgs"]
    parser = argparse.ArgumentParser(allow_abbrev=False)
    router.add_cli_args(parser)
    cmd, _ = cli["launch"](cli["parse"](["router", "--dry-run"]))
    raw = router.from_cli_args(parser.parse_args(cmd[3:]))
    assert raw.pd_disaggregation and raw.prefill_urls == [
        ("http://127.0.0.1:31000", 8998)
    ]
    assert raw.request_timeout_secs == 86400
    print("PD router parsed")


if __name__ == "__main__":
    main()
