"""Original Falcon attention ownership and checkpoint filtering."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from transformers import FalconConfig

from xpool.integrations.sglang.falcon import model as falcon
from xpool.integrations.sglang.shim import FfnShimModule


def test_checkpoint_loading_keeps_ffn_weights_out_of_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    config = FalconConfig(hidden_size=16, num_attention_heads=1, num_hidden_layers=2, vocab_size=32)
    monkeypatch.setattr(falcon, "FalconAttention", lambda config, layer_id: nn.Linear(16, 16, bias=False))
    monkeypatch.setattr(falcon, "VocabParallelEmbedding", nn.Embedding)
    model = falcon.FalconForCausalLM.__new__(falcon.FalconForCausalLM)
    nn.Module.__init__(model)
    model.config = config
    model.model = falcon.FalconModel(config)
    model.lm_head = nn.Linear(16, 32, bias=False)
    parameters = dict(model.named_parameters())
    checkpoint = [
        (
            name.replace("model.layers.", "transformer.h.")
            .replace("model.", "transformer.")
            .replace(".self_attn.", ".self_attention."),
            torch.ones_like(parameter),
        )
        for name, parameter in parameters.items()
    ]
    checkpoint.extend(
        (f"transformer.h.{layer_id}.mlp.{projection}.weight", torch.empty((0,)))
        for layer_id in range(2)
        for projection in ("dense_h_to_4h", "dense_4h_to_h")
    )

    assert model.load_weights(checkpoint) == set(parameters)
    assert all(torch.equal(parameter, torch.ones_like(parameter)) for parameter in model.parameters())
    for layer in model.model.layers:
        assert isinstance(layer.mlp, FfnShimModule)
        assert tuple(layer.mlp.parameters()) == ()
        assert tuple(layer.mlp.buffers()) == ()
    assert not any(".mlp." in name for name in model.state_dict())

    with pytest.raises(ValueError, match="missing Falcon attention checkpoint tensors"):
        model.load_weights(checkpoint[1:])
    with pytest.raises(ValueError, match="unexpected Falcon checkpoint tensor"):
        model.load_weights([("transformer.unrecognized.weight", torch.ones(1))])
