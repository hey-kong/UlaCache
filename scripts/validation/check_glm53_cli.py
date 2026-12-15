"""Parse the actual H20 server argv with the installed v0.5.22 parser."""

import argparse
import runpy
from pathlib import Path

import sglang
from sglang.srt.server_args import ServerArgs


def main():
    launcher = runpy.run_path(str(Path(__file__).resolve().parents[1] / "h20_tp4.py"))
    parser = argparse.ArgumentParser(allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    root = Path(sglang.__file__).resolve().parents[2]
    router_path = (
        root / "sgl-model-gateway/bindings/python/src/sglang_router/router_args.py"
    )
    router = runpy.run_path(str(router_path))["RouterArgs"]
    router_parser = argparse.ArgumentParser(allow_abbrev=False)
    router.add_cli_args(router_parser)
    args = launcher["parse"](["router", "--dry-run", "--bootstrap", "9099"])
    cmd, _, _ = launcher["launch"](args, "")
    parsed = router.from_cli_args(router_parser.parse_args(cmd[4:]))
    assert parsed.pd_disaggregation and parsed.prefill_urls == [
        ("http://127.0.0.1:31000", 9099)
    ]
    print("PD router parsed")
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
            cmd, env, *_ = launcher["launch"](launcher["parse"](argv), "0" * 40)
            raw = parser.parse_args(cmd[4:])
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
    for role in ("plain", "serve", "fill", "decode", "prefill", "receiver"):
        for eager in (True, False):
            args = launcher["parse"](
                [role, "--output", "512", "--dry-run", "--ib", "mlx5_0"]
                + (["--eager"] if eager else [])
            )
            cmd, _, _ = launcher["launch"](args, "0" * 40)
            raw = parser.parse_args(cmd[cmd.index("sglang.srt.ulacache.entry") + 1 :])
            assert raw.tp_size == raw.moe_dense_tp_size == 4
            assert raw.context_length == args.input + args.output + (
                6 if role == "prefill" else 2
            )
            if role == "receiver":
                assert raw.disaggregation_decode_retraction_backup == "recompute"
                assert raw.disaggregation_decode_allocation_policy == "early"
            else:
                assert raw.disaggregation_decode_retraction_backup is None
            assert (
                raw.attn_dp_size
                == raw.attn_cp_size
                == raw.dp_size
                == raw.ep_size
                == raw.pp_size
                == 1
            )
            assert (
                raw.speculative_algorithm is None
                and raw.speculative_draft_model_path is None
            )
            assert raw.kv_cache_dtype == "fp8_e4m3" and raw.page_size == 64
            print(role, "eager" if eager or role == "prefill" else "graph", "parsed")


if __name__ == "__main__":
    main()
