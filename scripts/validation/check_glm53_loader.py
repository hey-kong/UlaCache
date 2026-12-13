"""Exercise the installed GLM loader, including actual async shard dispatch, on CPU."""

import json
from pathlib import Path
from types import SimpleNamespace
import torch
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.ulacache.v0522_fp8_loading import install


class TinyGLM(DeepseekV2WeightLoaderMixin):
    def __init__(self):
        fixture = Path(__file__).with_name("tests") / "glm53_mixed.json"
        self.config = SimpleNamespace(**json.loads(fixture.read_text()))
        self.config.hidden_size = 128
        self.config.q_lora_rank = 128
        self.quant_config = CompressedTensorsConfig.from_config(
            self.config.quantization_config
        )
        self.num_fused_shared_experts = 0
        self.model = SimpleNamespace()
        self.params = {}
        self.writes = []
        self.finished = False

    def named_parameters(self):
        return self.params.items()

    def post_load_weights(self, **kwargs):
        self.finished = True

    def add(self, name, shape, dtype):
        value = torch.empty(shape, dtype=dtype)

        def load(param, data, *args, **kwargs):
            shard = kwargs.get("shard_id", args[0] if args else None)
            self.writes.append((name, shard))
            if not kwargs:
                target = param if shard is None else param.chunk(2)[shard]
                target.copy_(data)

        value.weight_loader = load
        self.params[name] = value


def exercise():
    print(install())
    model = TinyGLM()
    prefix = "model.layers.3."
    data = []
    fp8 = torch.float8_e4m3fn
    for stem, sources in (
        ("mlp.gate_up_proj", ("mlp.gate_proj", "mlp.up_proj")),
        (
            "mlp.shared_experts.gate_up_proj",
            ("mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"),
        ),
        (
            "self_attn.fused_qkv_a_proj_with_mqa",
            ("self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"),
        ),
        ("self_attn.kv_b_proj", ("self_attn.kv_b_proj",)),
    ):
        model.add(prefix + stem + ".weight", (128 * len(sources), 128), fp8)
        model.add(prefix + stem + ".weight_scale_inv", (len(sources), 1), torch.float32)
        for i, source in enumerate(sources):
            data.append((prefix + source + ".weight_scale", torch.tensor([[i + 1.0]])))
            data.append((prefix + source + ".weight", torch.ones(128, 128).to(fp8)))
    for bank in ("w13", "w2"):
        model.add(
            prefix + f"mlp.experts.{bank}_weight_packed", (1, 128, 16), torch.int32
        )
        model.add(
            prefix + f"mlp.experts.{bank}_weight_scale", (1, 128, 1), torch.float32
        )
    for projection in ("gate_proj", "up_proj", "down_proj"):
        path = prefix + f"mlp.experts.0.{projection}."
        data.append((path + "weight_packed", torch.ones(128, 16, dtype=torch.int32)))
        data.append((path + "weight_scale", torch.ones(128, 1)))
    indexer = prefix + "self_attn.indexer."
    fused = indexer + "wk_weights_proj.weight"
    model.add(fused, (160, 128), torch.bfloat16)
    data.extend(
        [
            (indexer + "wk.weight_scale", torch.tensor([[2.0]])),
            (
                indexer + "weights_proj.weight",
                torch.ones(32, 128, dtype=torch.bfloat16),
            ),
            (indexer + "wk.weight", torch.ones(128, 128).to(fp8)),
        ]
    )
    model.do_load_weights(iter(data))
    assert model.finished and len(set(model.writes)) == len(model.writes) == 18
    assert torch.all(model.params[fused][:128] == 2) and torch.all(
        model.params[fused][128:] == 1
    )
    for key, value in model.params.items():
        if key.endswith("weight_scale_inv") and value.shape[0] == 2:
            assert value.flatten().tolist() == [1.0, 2.0]
    print("Mixed GLM shard dispatch and fused Index dequantization passed")


if __name__ == "__main__":
    exercise()
