"""Original bias-free parallel-attention Falcon FFN compilation."""

from __future__ import annotations

from collections.abc import Collection

from xpool import ffn
from xpool.model import ModelId
from xpool.native.ffn import LayerKind
from xpool.runtime.ffnagent import architecture


def validate_falcon_profile(config: architecture.FfnSourceConfig) -> None:
    """Reject unsupported Falcon mathematics before loading or device work."""

    if config.get("model_type", str) != "falcon":
        raise ValueError("Falcon requires model_type='falcon'")
    for name, expected in (
        ("alibi", False),
        ("bias", False),
        ("new_decoder_architecture", False),
        ("parallel_attn", True),
        ("multi_query", True),
        ("apply_residual_connection_post_layernorm", False),
    ):
        if config.get(name, bool) is not expected:
            raise ValueError(f"unsupported Falcon {name}; requires {expected}")
    if config.optional("activation", str) not in (None, "gelu"):
        raise ValueError("Falcon requires exact GELU")
    if config.get("torch_dtype" if "torch_dtype" in config.values else "dtype", str) not in ("bfloat16", "float16"):
        raise ValueError("Falcon requires BF16 or FP16 checkpoint weights")
    if config.optional("quantization_config", dict, allow_none=True) is not None:
        raise ValueError("Falcon quantization is unsupported")
    config.get("layer_norm_epsilon", float, gt=0)
    if config.optional("rope_scaling", dict, allow_none=True) is not None:
        raise ValueError("Falcon RoPE scaling is unsupported")
    theta = config.optional("rope_theta", float)
    rope = config.optional("rope_parameters", dict, allow_none=True)
    if theta not in (None, 10000.0) or (
        rope is not None
        and (rope.get("rope_theta", 10000.0) != 10000.0 or rope.get("rope_type", "default") != "default")
    ):
        raise ValueError("Falcon requires the original unscaled RoPE base")
    hidden = config.get("hidden_size", int, ge=1)
    if config.optional("num_ln_in_parallel_attn", int, allow_none=True) not in (None, 1):
        raise ValueError("Falcon requires one shared parallel-attention LayerNorm")
    if config.optional("ffn_hidden_size", int, allow_none=True) not in (None, 4 * hidden):
        raise ValueError("Falcon requires intermediate width 4 * hidden_size")
    if hidden % config.get("num_attention_heads", int, ge=1):
        raise ValueError("Falcon hidden size must be divisible by attention heads")


class FalconAdapter(architecture.FfnModelAdapter):
    """Compile original Falcon unary GELU Dense projections."""

    architecture_name = "FalconForCausalLM"

    @classmethod
    def compile(
        cls, *, model_id: ModelId, model_config: architecture.FfnSourceConfig, checkpoint_keys: Collection[str]
    ) -> ffn.FfnModelSpec:
        """Retain exact checkpoint keys and the model's unary activation."""

        del checkpoint_keys
        validate_falcon_profile(model_config)
        hidden = model_config.get("hidden_size", int, ge=1)
        return ffn.FfnModelSpec(
            model_id=model_id,
            hidden_size=hidden,
            activation=ffn.GeluActivation(approximate="none"),
            layers=tuple(
                ffn.DenseFfnSpec(
                    kind=LayerKind.DENSE,
                    layer_id=index,
                    intermediate_size=4 * hidden,
                    projections=ffn.UngatedProjectionSpec(
                        up=model_config.projection(f"transformer.h.{index}.mlp.dense_h_to_4h"),
                        down=model_config.projection(f"transformer.h.{index}.mlp.dense_4h_to_h"),
                    ),
                )
                for index in range(model_config.get("num_hidden_layers", int, ge=1))
            ),
        )

    @classmethod
    def checkpoint_prefixes(cls, layer: ffn.FfnLayerSpec) -> tuple[str, ...]:
        return (f"transformer.h.{layer.layer_id}.mlp.",)
