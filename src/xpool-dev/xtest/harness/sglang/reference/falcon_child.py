"""Independent Transformers Falcon references in plugin-isolated child processes."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path

import safetensors.torch
import torch

from xtest.harness.sglang.reference.ffn_protocol import FfnReferenceJob


@dataclass(frozen=True, slots=True)
class FalconLogitJob:
    """One exact token sequence and independent full-model logit destination."""

    model_path: Path
    prompt: str
    output_path: Path


@dataclass(frozen=True, slots=True)
class FalconLogitCompleted:
    """Reference logits are persisted and the reference model has retired."""

    token_count: int


def isolate_reference() -> None:
    """Require the process to be free of production Falcon and FFN execution."""

    os.environ["SGLANG_PLUGINS"] = "__xpool_falcon_reference_no_plugins__"
    if any(name.startswith(("xpool.integrations.sglang", "xpool.runtime.ffnagent")) for name in sys.modules):
        raise RuntimeError("production Falcon/FFN code was imported before reference isolation")


def run_falcon_ffn(job: FfnReferenceJob) -> None:
    """Load unsharded upstream FalconMLP weights directly, without production mapping."""

    isolate_reference()
    from transformers import FalconConfig
    from transformers.models.falcon.modeling_falcon import FalconMLP

    config = FalconConfig.from_pretrained(job.model_path, local_files_only=True)
    index = json.loads((job.model_path / "model.safetensors.index.json").read_text())["weight_map"]
    torch.cuda.set_device(0)
    with torch.inference_mode():
        for layer_id in dict.fromkeys(case.layer_id for case in job.cases):
            cases = tuple(case for case in job.cases if case.layer_id == layer_id)
            first = safetensors.torch.load_file(cases[0].input_path)["hidden_states"]
            mlp = FalconMLP(config).to(device="cuda", dtype=first.dtype).eval()
            for name, parameter in mlp.named_parameters():
                key = f"transformer.h.{layer_id}.mlp.{name}"
                with safetensors.safe_open(job.model_path / index[key], framework="pt", device="cpu") as source:
                    parameter.copy_(source.get_tensor(key))
            for case in cases:
                hidden = safetensors.torch.load_file(case.input_path)["hidden_states"].to("cuda")
                output = mlp(hidden).cpu().contiguous()
                safetensors.torch.save_file({"hidden_states": output}, case.output_path)
            del mlp
    torch.cuda.synchronize()


def run_falcon_logits(connection: Connection, job: FalconLogitJob) -> None:
    """Evaluate final prompt logits with the original full Transformers model."""

    isolate_reference()
    from transformers import AutoTokenizer, FalconForCausalLM, PreTrainedTokenizerBase

    torch.cuda.set_device(0)
    tokenizer = AutoTokenizer.from_pretrained(job.model_path, local_files_only=True, trust_remote_code=False)
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError("Falcon reference requires a Transformers tokenizer")
    model = FalconForCausalLM.from_pretrained(
        job.model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    )
    torch.nn.Module.to(model, device=torch.device("cuda"))
    model.eval()
    inputs = tokenizer(job.prompt, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False).logits[:, -1, :].float().cpu().contiguous()
    safetensors.torch.save_file({"logits": logits, "input_ids": inputs.input_ids.cpu()}, job.output_path)
    token_count = inputs.input_ids.numel()
    del model, inputs
    torch.cuda.synchronize()
    connection.send(FalconLogitCompleted(token_count))
