"""Load native weights and format the shared ChatML generation prefix."""

import hashlib
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.model.gpt import GPTConfig, GPTForCausalLM


def load_model(checkpoint, device="cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        model = GPTForCausalLM(GPTConfig(**state["model_config"]))
    model.load_state_dict(state["model"], assign=True)
    # Nonpersistent rotary buffers are constructed on first use.
    model = model.to(
        device=device,
        dtype=torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32,
    )
    model.tokenizer_signature = state.get("inventory", {}).get("tokenizer")
    return model.eval()


def load_tokenizer(path, model):
    signature = hashlib.sha256((Path(path) / "tokenizer.json").read_bytes()).hexdigest()
    if model.tokenizer_signature and model.tokenizer_signature != signature:
        raise ValueError("Checkpoint and inference tokenizer differ")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def chat_prompt(messages):
    if messages and messages[-1]["role"] == "assistant":
        messages = messages[:-1]
    return (
        "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        + "<|im_start|>assistant\n"
    )
