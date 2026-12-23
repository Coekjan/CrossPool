"""Original Falcon model admission and complete FFN shim validation."""

from __future__ import annotations

from sglang.srt.environ import envs
from sglang.srt.model_executor.model_runner import ModelRunner

from xpool.integrations.sglang.adapter import SglangShimAdapter, model_runner_architectures
from xpool.integrations.sglang.falcon.model import FalconForCausalLM
from xpool.integrations.sglang.hooks.registry import SglangHook
from xpool.integrations.sglang.shim import FfnShimModule
from xpool.native.ffn import LayerKind
from xpool.runtime.ffnagent.architecture import FfnSourceConfig
from xpool.runtime.ffnagent.models.falcon import validate_falcon_profile


class FalconShimAdapter(SglangShimAdapter):
    """Admit original Falcon with one Dense shim per decoder layer."""

    name = "falcon"

    def hooks(self) -> tuple[SglangHook, ...]:
        """The registered Falcon model constructs its shims directly."""

        return ()

    def matches(self, model_runner: ModelRunner) -> bool:
        return "FalconForCausalLM" in model_runner_architectures(model_runner)

    def validate_before_load(self, model_runner: ModelRunner) -> None:
        super().validate_before_load(model_runner)
        config = model_runner.model_config.hf_config
        validate_falcon_profile(FfnSourceConfig(config.to_dict()))
        # Original Falcon's 71-head MQA decode plan exceeds the upstream 384 MiB default.
        envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set(max(envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(), 512 * 1024 * 1024))
        if model_runner.ps.tp_size != 1 or model_runner.ps.dp_size != 1:
            raise ValueError("xpool Falcon requires attention TP1/DP1")

    def validate_after_load(self, model_runner: ModelRunner) -> None:
        model = model_runner.model
        if not isinstance(model, FalconForCausalLM):
            raise ValueError("xpool Falcon requires its registered SGLang model")
        self.require_ffn_shims(
            model,
            expected_layer_kinds=(LayerKind.DENSE,) * model.config.num_hidden_layers,
            allowed_shim_types=(FfnShimModule,),
        )
