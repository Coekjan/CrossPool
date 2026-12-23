"""Bias-free original Falcon with SGLang attention and CrossPool unary FFNs."""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import torch
from sglang.srt.distributed import get_pp_group
from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_parallel
from torch import nn
from transformers import FalconConfig, PreTrainedConfig

from xpool.integrations.sglang.shim import FfnShimModule
from xpool.native.ffn import LayerKind
from xpool.runtime.ffnagent.architecture import FfnSourceConfig
from xpool.runtime.ffnagent.models.falcon import validate_falcon_profile


class FalconAttention(nn.Module):
    """Original MQA with contiguous query, key, value checkpoint ordering."""

    def __init__(self, config: FalconConfig, layer_id: int) -> None:
        super().__init__()
        self.q_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.query_key_value = QKVParallelLinear(
            config.hidden_size, self.head_dim, config.num_attention_heads, 1, bias=False
        )
        self.dense = RowParallelLinear(config.hidden_size, config.hidden_size, bias=False)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=10000,
            is_neox_style=True,
        )
        self.attn = RadixAttention(
            config.num_attention_heads, self.head_dim, self.head_dim**-0.5, num_kv_heads=1, layer_id=layer_id
        )

    def forward(self, positions: torch.Tensor, hidden: torch.Tensor, batch: ForwardBatch) -> torch.Tensor:
        qkv, _ = self.query_key_value(hidden)
        q, k, v = qkv.split((self.q_size, self.head_dim, self.head_dim), dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attended = self.attn(q, k, v, batch)
        output, _ = self.dense(attended)
        return output


class FalconDecoderLayer(nn.Module):
    """Share normalized input and preserve (MLP + attention) + residual rounding."""

    def __init__(self, config: FalconConfig, layer_id: int) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=cast(float, config.layer_norm_epsilon))
        self.self_attn = FalconAttention(config, layer_id)
        self.mlp = FfnShimModule(layer_id=layer_id, hidden_size=config.hidden_size, layer_kind=LayerKind.DENSE)

    def forward(self, positions: torch.Tensor, hidden: torch.Tensor, batch: ForwardBatch) -> torch.Tensor:
        normalized = self.input_layernorm(hidden)
        attention = self.self_attn(positions, normalized, batch)
        mlp = self.mlp(normalized, forward_batch=batch)
        return (mlp + attention) + hidden


class FalconModel(nn.Module):
    """Attention-resident embeddings, decoder layers and final LayerNorm."""

    def __init__(self, config: FalconConfig) -> None:
        super().__init__()
        self.config = config
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers
        self.word_embeddings = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(FalconDecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.ln_f = nn.LayerNorm(config.hidden_size, eps=cast(float, config.layer_norm_epsilon))

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.word_embeddings(input_ids) if input_embeds is None else input_embeds
        for layer in self.layers:
            hidden = layer(positions, hidden, batch)
        return self.ln_f(hidden)


class FalconForCausalLM(nn.Module):
    """Installed SGLang Falcon serving with parameter-free CrossPool FFN shims."""

    def __init__(
        self, config: PreTrainedConfig, quant_config: QuantizationConfig | None = None, prefix: str = ""
    ) -> None:
        super().__init__()
        del prefix
        if quant_config is not None or get_parallel().tp_size != 1 or get_pp_group().world_size != 1:
            raise ValueError("xpool Falcon requires unquantized attention TP1/PP1")
        validate_falcon_profile(FfnSourceConfig(config.to_dict()))
        config = FalconConfig.from_dict(config.to_dict())
        self.config = config
        self.model = FalconModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        self.logits_processor = LogitsProcessor(config)
        self.start_layer = 0
        self.end_layer = config.num_hidden_layers

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
    ) -> LogitsProcessorOutput:
        """Evaluate decoder rows and let SGLang select request logits."""

        if get_embedding or pp_proxy_tensors is not None:
            raise ValueError("xpool Falcon supports causal generation without pipeline proxies")
        hidden = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load only attention-side tensors; FFN weights remain on FfnAgents."""

        parameters = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, value in weights:
            if name.startswith("transformer.h.") and ".mlp." in name:
                continue
            if name.endswith("rotary_emb.inv_freq"):
                continue
            name = name.replace("transformer.h.", "model.layers.").replace("transformer.", "model.")
            name = name.replace(".self_attention.", ".self_attn.")
            if name not in parameters:
                raise ValueError(f"unexpected Falcon checkpoint tensor {name!r}")
            parameter = parameters[name]
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            loader(parameter, value)
            loaded.add(name)
        if self.config.tie_word_embeddings and "lm_head.weight" not in loaded:
            default_weight_loader(parameters["lm_head.weight"], parameters["model.word_embeddings.weight"].data)
            loaded.add("lm_head.weight")
        missing = parameters.keys() - loaded
        if missing:
            raise ValueError(f"missing Falcon attention checkpoint tensors: {sorted(missing)}")
        return loaded


EntryClass = FalconForCausalLM
