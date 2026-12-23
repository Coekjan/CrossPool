"""Explicit SGLang numerical and graph qualification for tiiuae/falcon-7b."""

from __future__ import annotations

from pathlib import Path

import torch
from tests import TEST_CATALOG_PATH

import xtest
from xkit.deployment import resolve_deployment_path
from xkit.serving.sglang.graph import SglangGraphMode
from xpool.model import ModelId
from xtest.harness.runner.requirements import ResolvedConfig
from xtest.harness.sglang import numerical
from xtest.harness.sglang.catalog import E2eFfnInputMatrix, E2eFfnNumericalCase, E2eServingCase
from xtest.harness.sglang.reference.falcon import compare_full_model_distribution
from xtest.harness.sglang.serving import qualification

pytest_plugins = ("xtest.harness.support.config",)

MODEL = ModelId("tiiuae/falcon-7b")
DEPLOYMENTS = tuple(
    resolve_deployment_path(TEST_CATALOG_PATH, (MODEL,), name) for name in ("atn1-ffn1-lanes1", "atn1-ffn2-lanes1")
)
NUMERICAL_CASES = tuple(
    E2eFfnNumericalCase(
        description="Original Transformers FalconMLP parity with true FFN TP ownership.",
        deployment=deployment,
        model_id=MODEL,
        layer_ids=(0, 31),
        reference="transformers_falcon",
        input_matrix=E2eFfnInputMatrix(seed=17, row_counts=(1, 32, 4096), payload_dtype=torch.bfloat16),
        estimated_duration_seconds=180,
        timeout_seconds=1800,
    )
    for deployment in DEPLOYMENTS
)
SERVING_CASES = tuple(
    E2eServingCase(
        description="Original Falcon installed serving and cross-mode graph qualification.",
        deployment=deployment,
        models=(MODEL,),
        graph_modes=(SglangGraphMode.EAGER, SglangGraphMode.DECODE_FULL, SglangGraphMode.DECODE_FULL_PREFILL_BREAKABLE),
        estimated_duration_seconds=180,
        timeout_seconds=1800,
    )
    for deployment in DEPLOYMENTS
)


@xtest.parameterize(
    "case",
    tuple(numerical.case_parameter(case) for case in NUMERICAL_CASES),
)
@xtest.requirements(numerical.requirements_of)
def test_ffn_numerical(
    case: E2eFfnNumericalCase,
    e2e_base_config: ResolvedConfig,
    tmp_path: Path,
    task_artifact_dir: Path | None,
) -> None:
    """Compare installed FFN with the independent Transformers FalconMLP."""

    numerical.run_numerical_case(case, e2e_base_config, tmp_path, task_artifact_dir)


@xtest.parameterize("case", SERVING_CASES, rows=qualification.model_rows)
@xtest.requirements(qualification.requirements_of)
def test_serving_graph(
    case: E2eServingCase,
    e2e_base_config: ResolvedConfig,
    tmp_path: Path,
    task_artifact_dir: Path | None,
) -> None:
    qualification.run_model_case(case, e2e_base_config, tmp_path, task_artifact_dir)
    compare_full_model_distribution(e2e_base_config, tmp_path, task_artifact_dir)
