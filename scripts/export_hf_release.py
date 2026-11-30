"""Build a standalone Hugging Face directory from a native Base Soup or DPO checkpoint."""

import argparse
import hashlib
import inspect
import json
import shutil
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.eval.hf_wrapper import ScratchConfig, ScratchLM
from src.model import gpt
from src.model.gpt import GPTConfig


def export_release(checkpoint, directory, tokenizer_dir):
    directory, tokenizer_dir = Path(directory), Path(tokenizer_dir)
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    signature = hashlib.sha256(
        (tokenizer_dir / "tokenizer.json").read_bytes()
    ).hexdigest()
    if state["inventory"]["tokenizer"] != signature:
        raise ValueError(
            "Checkpoint tokenizer signature differs from release tokenizer"
        )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    config = ScratchConfig(gpt=state["model_config"])
    if config.vocab_size != len(tokenizer):
        raise ValueError("Model vocabulary and tokenizer size differ")
    with torch.device("meta"):
        wrapper = ScratchLM(config)
    wrapper.model.load_state_dict(state["model"], assign=True)
    wrapper.tie_weights()
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Release directory already contains files: {directory}")
    with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp) / "release"
        wrapper.save_pretrained(staging, save_original_format=False)
        tokenizer.save_pretrained(staging)
        # Bundle the exact native decoder and wrapper used for training and local evaluation.
        shutil.copyfile(inspect.getfile(gpt), staging / "native_gpt.py")
        (staging / "configuration_embodied_gpt.py").write_text(
            "from dataclasses import asdict\n"
            "from transformers import PreTrainedConfig\n"
            "from .native_gpt import GPTConfig\n\n" + inspect.getsource(ScratchConfig)
        )
        (staging / "modeling_embodied_gpt.py").write_text(
            "from typing import ClassVar\n"
            "from transformers import DynamicCache, GenerationMixin, PreTrainedModel\n"
            "from transformers.modeling_outputs import CausalLMOutputWithPast\n"
            "from .configuration_embodied_gpt import ScratchConfig\n"
            "from .native_gpt import GPTConfig, GPTForCausalLM\n\n"
            + inspect.getsource(ScratchLM)
        )
        cfg_path = staging / "config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["auto_map"] = {
            "AutoConfig": "configuration_embodied_gpt.ScratchConfig",
            "AutoModelForCausalLM": "modeling_embodied_gpt.ScratchLM",
        }
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
        if (
            GPTConfig(**config.gpt).tie_embeddings
            and wrapper.model.embed.weight is not wrapper.model.head.weight
        ):
            raise ValueError("Weight tying lost during export")
        staging.replace(directory)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run", action="store_true", help="Local export only (default)"
    )
    group.add_argument(
        "--upload", action="store_true", help="Explicitly upload the exported directory"
    )
    parser.add_argument("--repo-id")
    args = parser.parse_args()
    if args.upload and not args.repo_id:
        parser.error("--upload requires --repo-id")
    output = export_release(args.checkpoint, args.output, args.tokenizer)
    if args.upload:
        from huggingface_hub import HfApi

        HfApi().upload_folder(repo_id=args.repo_id, folder_path=output)
    print(output)


if __name__ == "__main__":
    main()
