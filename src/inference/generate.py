"""Native checkpoint decoding and paired inference benchmarks."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch

from src.data.pretrain_dataset import Shards
from src.eval.validation import validation_batch_size, validation_metrics
from src.inference.checkpoint import (
    chat_prompt,
    load_model,
    load_tokenizer,
)

__all__ = [
    "bench_rope",
    "bench_speed",
    "chat_prompt",
    "load_model",
    "load_tokenizer",
    "sample",
    "stream_text",
    "stream_tokens",
]


def sample(logits, history, temperature, top_k, top_p, repetition_penalty):
    logits = logits.float().clone()
    if repetition_penalty != 1:
        seen = history.unique()
        values = logits[seen]
        logits[seen] = torch.where(
            values < 0, values * repetition_penalty, values / repetition_penalty
        )
    if temperature == 0:
        return logits.argmax()
    logits /= temperature
    if top_k:
        threshold = logits.topk(min(top_k, logits.numel())).values[-1]
        logits.masked_fill_(logits < threshold, -torch.inf)
    if top_p < 1:
        ordered, indices = logits.sort(descending=True)
        probs = ordered.softmax(-1)
        logits[indices[probs.cumsum(-1) - probs >= top_p]] = -torch.inf
    return torch.multinomial(logits.softmax(-1), 1)[0]


def stream_tokens(
    model,
    input_ids,
    *,
    max_new_tokens=256,
    temperature=0.0,
    top_k=0,
    top_p=1.0,
    repetition_penalty=1.0,
    stop_ids=(),
    use_cache=True,
):
    if (
        not all(map(math.isfinite, (temperature, top_p, repetition_penalty)))
        or temperature < 0
        or top_k < 0
        or not 0 < top_p <= 1
        or repetition_penalty <= 0
        or max_new_tokens < 0
    ):
        raise ValueError("Invalid generation parameters")
    history = torch.as_tensor(
        input_ids, dtype=torch.long, device=model.embed.weight.device
    )
    if history.ndim != 1 or not 0 < len(history) <= model.config.max_seq_len:
        raise ValueError("Prompt must fit in the model context")
    inputs, cache = history, None
    for _ in range(min(max_new_tokens, model.config.max_seq_len - len(history) + 1)):
        with torch.inference_mode():
            output = model(inputs[None], use_cache=use_cache, past_key_values=cache)
            token = sample(
                output.logits[0, -1],
                history,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
            )
            value = token.item()
            if value in stop_ids:
                return
            history = torch.cat((history, token.reshape(1)))
            inputs = token.reshape(1) if use_cache else history
            cache = output.past_key_values
        yield value


def stream_text(model, tokenizer, prompt, **sampling):
    vocab = tokenizer.get_vocab()
    stop = {vocab[v] for v in ("<|im_end|>", "<|endoftext|>") if v in vocab}
    ids = tokenizer.encode(prompt, add_special_tokens=False) or [tokenizer.eos_token_id]
    generated, emitted = [], 0
    for token in stream_tokens(model, ids, stop_ids=stop, **sampling):
        generated.append(token)
        decoded = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
        stable = decoded.rstrip("\ufffd")
        if len(stable) > emitted:
            yield stable[emitted:]
            emitted = len(stable)
    if generated and emitted < len(decoded):
        yield decoded[emitted:]


@torch.inference_mode()
def bench_speed(model, ids, decode_steps=32):
    device = model.embed.weight.device
    prompt = torch.as_tensor(ids, device=device).reshape(1, -1)
    if (
        decode_steps < 1
        or not ids
        or len(ids) + decode_steps > model.config.max_seq_len
    ):
        raise ValueError("Benchmark prompt and decode steps must fit the context")

    def timestamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter()

    result = {}
    for cached in (False, True):
        model(prompt, use_cache=cached)  # Warm up kernels before timing.
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = timestamp()
        output = model(prompt, use_cache=cached)
        split = timestamp()
        history = prompt
        for _ in range(decode_steps):
            token = output.logits[:, -1].argmax(-1, keepdim=True)
            history = torch.cat((history, token), dim=-1)
            output = model(
                token if cached else history,
                past_key_values=output.past_key_values,
                use_cache=cached,
            )
        end = timestamp()
        result["cached" if cached else "uncached"] = {
            "prefill_tokens_s": len(ids) / (split - start),
            "decode_tokens_s": decode_steps / (end - split),
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            "prefill_tokens": len(ids),
            "decode_tokens": decode_steps,
        }
        del output
    return result


def bench_rope(model, val_root, lengths=(2048, 4096), *, batch_size=None):
    if model.position is not None or model.config.rope_theta != 100000:
        raise ValueError("RoPE extrapolation requires a rotary model with theta 100000")
    result = {}
    original = model.config.max_seq_len
    device = model.embed.weight.device
    try:
        for length in lengths:
            model.config.max_seq_len = length
            model.reset_rope(device)
            result[str(length)] = {}
            for lang in ("en", "zh"):
                data = Shards(Path(val_root) / f"val_{lang}")
                if (
                    model.tokenizer_signature
                    and data.manifest["tokenizer"] != model.tokenizer_signature
                ):
                    raise ValueError(f"Validation tokenizer differs for {lang}")
                byte_count = sum(s["bytes"] for s in data.manifest["shards"])
                result[str(length)][lang] = validation_metrics(
                    model,
                    data.parts,
                    byte_count,
                    device,
                    batch_size=validation_batch_size(device, length, batch_size),
                )
    finally:
        model.config.max_seq_len = original
        model.reset_rope(device)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", required=True)
    cli.add_argument("--tokenizer", default="checkpoints/tokenizer")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--prompt", default="Once upon a time")
    cli.add_argument("--temperature", type=float, default=0.0)
    cli.add_argument("--top-k", type=int, default=0)
    cli.add_argument("--top-p", type=float, default=1.0)
    cli.add_argument("--repetition-penalty", type=float, default=1.0)
    cli.add_argument("--max-new-tokens", type=int, default=256)
    cli.add_argument("--bench-speed", action="store_true")
    cli.add_argument("--bench-rope", action="store_true")
    cli.add_argument("--decode-steps", type=int, default=32)
    cli.add_argument(
        "--batch-size", type=int, help="Override RoPE validation sequences per batch"
    )
    cli.add_argument("--val-root", default="data/processed")
    cli.add_argument(
        "--output", type=Path, default=Path("outputs/inference_bench.json")
    )
    args = cli.parse_args()
    model = load_model(args.checkpoint, args.device)
    tokenizer = load_tokenizer(args.tokenizer, model)
    if args.bench_speed or args.bench_rope:
        report = {"checkpoint": args.checkpoint, "device": args.device}
        if args.output.exists():
            previous = json.loads(args.output.read_text())
            if all(previous.get(k) == v for k, v in report.items()):
                report.update(previous)
        if args.bench_speed:
            report["speed"] = bench_speed(
                model,
                tokenizer.encode(args.prompt, add_special_tokens=False),
                args.decode_steps,
            )
        if args.bench_rope:
            report["rope"] = bench_rope(
                model, args.val_root, batch_size=args.batch_size
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        for chunk in stream_text(
            model,
            tokenizer,
            args.prompt,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            max_new_tokens=args.max_new_tokens,
        ):
            print(chunk, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
