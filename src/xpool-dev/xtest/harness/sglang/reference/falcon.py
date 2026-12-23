"""Independent full-model Falcon prediction-distribution qualification."""

from pathlib import Path

import safetensors.torch
import torch

from xkit.child import PythonChildProcess
from xkit.results import write_json
from xpool.model import ModelId
from xtest.harness.runner.requirements import ResolvedConfig
from xtest.harness.sglang.reference.falcon_child import FalconLogitCompleted, FalconLogitJob, run_falcon_logits
from xtest.harness.sglang.serving.alignment import PREFILL_DISTRIBUTION_KL_LIMIT
from xtest.harness.sglang.serving.server import PROMPT


def compare_full_model_distribution(config: ResolvedConfig, tmp_path: Path, artifact_dir: Path | None) -> None:
    """Compare terminal-Prefill distributions against an independent Transformers model."""

    root = artifact_dir if artifact_dir is not None else tmp_path / "numerical"
    model_id = ModelId("tiiuae/falcon-7b")
    actual_path = root / "decode-disabled-prefill-disabled" / model_id.uri_encode() / "generation.logprobs.safetensors"
    workdir = tmp_path / "full-reference"
    workdir.mkdir()
    output_path = workdir / "transformers-logits.safetensors"
    process = PythonChildProcess(
        "falcon-full-reference",
        run_falcon_logits,
        FalconLogitJob(config.config.model_path_of(model_id), PROMPT, output_path),
        log_path=workdir / "child.log",
    )
    try:
        process.start()
        process.receive(FalconLogitCompleted, timeout_seconds=600)
        process.wait(timeout_seconds=30)
    finally:
        if process.process.is_alive():
            PythonChildProcess.terminate_all((process,))
        process.close()
    expected = safetensors.torch.load_file(output_path)["logits"].double()
    actual = safetensors.torch.load_file(actual_path)["logprobs"][:1].double()
    if expected.shape != actual.shape or not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise AssertionError("Falcon reference requires finite equal-width distributions")
    expected = torch.log_softmax(expected, dim=-1)
    actual = torch.log_softmax(actual, dim=-1)
    kl = (expected.exp() * (expected - actual)).sum().item()
    write_json(
        root / "falcon-full-model-reference.json",
        {
            "reference": "transformers.models.falcon.FalconForCausalLM",
            "prompt": PROMPT,
            "kl_divergence": kl,
            "kl_limit": PREFILL_DISTRIBUTION_KL_LIMIT,
        },
    )
    assert kl <= PREFILL_DISTRIBUTION_KL_LIMIT, kl
