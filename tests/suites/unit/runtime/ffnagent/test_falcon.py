from __future__ import annotations

import pytest
import torch

from xpool import ffn
from xpool.model import ModelId
from xpool.runtime.ffnagent import architecture, preparation
from xpool.runtime.ffnagent.models.falcon import FalconAdapter


def falcon_config(**changes: object) -> architecture.FfnSourceConfig:
    return architecture.FfnSourceConfig(
        {
            "model_type": "falcon",
            "layer_norm_epsilon": 1e-5,
            "torch_dtype": "bfloat16",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "alibi": False,
            "bias": False,
            "new_decoder_architecture": False,
            "parallel_attn": True,
            "multi_query": True,
            "apply_residual_connection_post_layernorm": False,
            **changes,
        }
    )


def test_falcon_compile_roundtrip_and_true_tp_storage() -> None:
    model = FalconAdapter.compile(
        model_id=ModelId("tiiuae/falcon-7b"), model_config=falcon_config(), checkpoint_keys=()
    )
    restored = ffn.FfnModelSpec.model_validate_json(model.model_dump_json())
    assert restored == model and restored.digest() == model.digest()
    assert model.layers[0].tensor_keys() == (
        "transformer.h.0.mlp.dense_h_to_4h.weight",
        "transformer.h.0.mlp.dense_4h_to_h.weight",
    )
    layouts = tuple(
        preparation.prepare_ffn_layer(model, layer_ordinal=0, payload_dtype=torch.bfloat16, tp_size=2, tp_rank=rank)
        for rank in range(2)
    )
    for rank, layout in enumerate(layouts):
        assert isinstance(layout, preparation.DenseFfnLayerLayout)
        assert layout.source_start == rank * 128 and layout.source_length == 128
        assert layout.i_proj.values.shape == (128, 64)
        assert layout.o_proj.values.shape == (64, 128)
        assert sum(layout.weight_allocation_bytes()) == 2 * 128 * 64 * 2


@pytest.mark.parametrize(
    "changes",
    [
        {"alibi": True},
        {"layer_norm_epsilon": 0.0},
        {"rope_theta": 20000.0},
        {"rope_scaling": {"type": "linear", "factor": 2.0}},
        {"bias": True},
        {"parallel_attn": False},
        {"multi_query": False},
        {"new_decoder_architecture": True},
        {"activation": "gelu_new"},
        {"torch_dtype": "float32"},
        {"quantization_config": {}},
        {"num_ln_in_parallel_attn": 2},
        {"ffn_hidden_size": 128},
    ],
)
def test_falcon_rejects_unsupported_math_before_loading(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        FalconAdapter.compile(
            model_id=ModelId("tiiuae/falcon-7b"), model_config=falcon_config(**changes), checkpoint_keys=()
        )
