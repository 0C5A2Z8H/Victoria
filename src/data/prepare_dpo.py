"""Collect scored on-policy preference pairs from a held-out embodied instruction pool."""

import argparse
import hashlib
import json
import random
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import torch
import yaml

from src.eval.eval_embodied import score
from src.training.posttrain import digest


def draw(logits, temperature, top_p, generator):
    if temperature == 0:
        return logits.argmax(-1)
    scaled = logits.float() / temperature
    if top_p == 1:
        return torch.multinomial(scaled.softmax(-1), 1, generator=generator).squeeze(1)
    ordered, ids = scaled.sort(dim=-1, descending=True)
    probs = ordered.softmax(-1)
    probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0.0)
    return ids.gather(1, torch.multinomial(probs, 1, generator=generator)).squeeze(1)


@torch.inference_mode()
def sample_group(model, tok, prompt, cfg, seed):
    """Prefill once and decode the K independent draws together with native KV cache."""
    device = model.embed.weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    ids = tok.encode(prompt, add_special_tokens=False)
    count = cfg["samples_per_prompt"]
    # Leave space for the supervised ChatML stop token and trailing newline.
    budget = min(cfg["max_new_tokens"], model.config.max_seq_len - len(ids) - 2)
    if budget < 1 or not ids:
        return [""] * count
    temperature, top_p = cfg["temperature"], cfg["top_p"]
    if not (count > 0 and 0 <= temperature < float("inf") and 0 < top_p <= 1):
        raise ValueError("Invalid DPO sampling parameters")
    hidden, cache = model.hidden_states(
        torch.tensor([ids], device=device), use_cache=True
    )
    logits = model.head(hidden[:, -1]).expand(count, -1)
    cache = tuple(tuple(x.expand(count, -1, -1, -1) for x in kv) for kv in cache)
    stop = torch.tensor(
        [tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")],
        device=device,
    )
    done = torch.zeros(count, dtype=torch.bool, device=device)
    generated = []
    for step in range(budget):
        tokens = draw(logits, temperature, top_p, generator)
        done |= torch.isin(tokens, stop)
        generated.append(tokens.masked_fill(done, -1))
        if done.all() or step + 1 == budget:
            break
        hidden, cache = model.hidden_states(
            tokens[:, None], past_key_values=cache, use_cache=True
        )
        logits = model.head(hidden[:, -1])
    return [
        tok.decode([t for t in row if t != -1], clean_up_tokenization_spaces=False)
        for row in torch.stack(generated, dim=1).tolist()
    ]


def select_pair(row, candidates, fits):
    ref = row["reference"]

    def passed(metrics):
        return metrics["executable"] if ref["feasible"] else metrics["refusal_correct"]

    good, bad = [], []
    for candidate in candidates:
        metrics = score(row["scene"], candidate, ref, row["goal_state"])
        (good if passed(metrics) else bad).append((candidate, metrics))
    if not bad:
        return None, "all_correct"
    source = "on_policy" if good else "reference_fallback"
    if not good:
        ref_text = json.dumps(ref, ensure_ascii=False, separators=(",", ":"))
        ref_metrics = score(row["scene"], ref_text, ref, row["goal_state"])
        if not passed(ref_metrics):
            raise ValueError("Reference failed embodied scoring")
        good = [(ref_text, ref_metrics)]
    prompt = row["messages"]
    if prompt[-1]["role"] == "assistant":
        prompt = prompt[:-1]
    # Prefer concise, high-F1 valid plans and valid-JSON physical/semantic hard negatives.
    good.sort(key=lambda item: (-item[1]["step_f1"], len(item[0])))
    bad.sort(
        key=lambda item: (not item[1]["json_valid"], -item[1]["step_f1"], len(item[0]))
    )
    chosen = next((text for text, _ in good if fits(prompt, text)), None)
    rejected = next(
        (text for text, _ in bad if text.strip() and fits(prompt, text)), None
    )
    if chosen is None or rejected is None:
        return None, "empty_or_overlength"
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "source": source,
    }, source


def cached_draws(db, ordinal, row, sample, seed, count, *, recovery=False):
    column = "recovery_candidates" if recovery else "candidates"
    cached = db.execute(
        f"SELECT {column} FROM samples WHERE ordinal=?", (ordinal,)
    ).fetchone()
    if cached and cached[0] is not None:
        return json.loads(cached[0])
    seed_key = f"{seed}/{ordinal}" + ("/recovery" if recovery else "")
    prompt_seed = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:8], "big")
    candidates = list(sample(row, prompt_seed))
    if len(candidates) != count:
        raise ValueError("Wrong candidate count")
    encoded = json.dumps(candidates, ensure_ascii=False)
    if recovery:
        db.execute(
            "UPDATE samples SET recovery_candidates=? WHERE ordinal=?",
            (encoded, ordinal),
        )
    else:
        db.execute(
            "INSERT INTO samples (ordinal, candidates) VALUES (?,?)", (ordinal, encoded)
        )
    db.commit()
    return candidates


def collect(pool, output_dir, sample, cfg, seed, provenance, fits, *, resample=None):
    if not 0 < cfg["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be inside (0, 1)")
    pairs, seen = [], set()
    eligible = []
    recovery_counts = Counter()
    threshold = cfg.get("recovery_threshold", 2000)
    temperature = cfg.get("recovery_temperature", 1.0)

    def add_pair(pair):
        key = json.dumps(pair["prompt"], sort_keys=True, ensure_ascii=False)
        if key in seen:
            raise ValueError("Duplicate DPO prompt")
        seen.add(key)
        pairs.append(pair)

    counts = Counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    signature = {
        **provenance,
        "sampling": cfg,
        "seed": seed,
        "pool_sha256": digest(pool),
        "sampler": "batched_kv_v1",
    }
    with (
        closing(sqlite3.connect(output_dir / "sampling.sqlite3")) as db,
        pool.open() as f,
    ):
        db.execute(
            "CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, signature TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS samples (ordinal INTEGER PRIMARY KEY, candidates TEXT NOT NULL)"
        )
        if "recovery_candidates" not in {
            col[1] for col in db.execute("PRAGMA table_info(samples)")
        }:
            db.execute("ALTER TABLE samples ADD COLUMN recovery_candidates TEXT")
        signature_json = json.dumps(signature, sort_keys=True)
        db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (signature_json,))
        if (
            db.execute("SELECT signature FROM metadata WHERE id=1").fetchone()[0]
            != signature_json
        ):
            raise ValueError(
                "Sampling cache belongs to different inputs or configuration"
            )
        db.commit()
        for ordinal, line in enumerate(f):
            row = json.loads(line)
            candidates = cached_draws(
                db, ordinal, row, sample, seed, cfg["samples_per_prompt"]
            )
            counts["prompts_sampled"] += 1
            pair, status = select_pair(row, candidates, fits)
            counts[status] += 1
            if status == "all_correct":
                eligible.append((ordinal, row, candidates))
            if pair is not None:
                add_pair(pair)
                if len(pairs) == cfg["max_pairs"]:
                    break
        first_pairs = len(pairs)
        if first_pairs < min(threshold, cfg["max_pairs"]):
            for ordinal, row, original in eligible:
                candidates = cached_draws(
                    db,
                    ordinal,
                    row,
                    resample or sample,
                    seed,
                    cfg["samples_per_prompt"],
                    recovery=True,
                )
                # The first round supplies sampled valid completions even if round two has none.
                pair, status = select_pair(row, [*original, *candidates], fits)
                recovery_counts[status] += 1
                if pair is not None:
                    add_pair(pair)
                    if len(pairs) == cfg["max_pairs"]:
                        break
    if len(pairs) < max(2, cfg["min_pairs"]):
        raise ValueError(
            f"Only {len(pairs)} preference pairs eligible; need {cfg['min_pairs']}"
        )
    random.Random(seed).shuffle(pairs)
    nval = max(1, min(len(pairs) - 1, round(len(pairs) * cfg["validation_fraction"])))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        **signature,
        "counts": dict(counts),
        "recovery": {
            "threshold": threshold,
            "temperature": temperature,
            "first_round_pairs": first_pairs,
            "eligible_prompts": len(eligible),
            "prompts_resampled": sum(recovery_counts.values()),
            "pairs_added": len(pairs) - first_pairs,
            "outcomes": dict(recovery_counts),
        },
        "splits": {},
    }
    for split, rows in (("train", pairs[nval:]), ("val", pairs[:nval])):
        dest = output_dir / f"{split}.jsonl"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w") as stream:
            for pair in rows:
                stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
        tmp.replace(dest)
        manifest["splits"][split] = {"count": len(rows), "sha256": digest(dest)}
    tmp = output_dir / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(output_dir / "manifest.json")
    return manifest


def main(argv=None):
    from src.inference.checkpoint import (
        chat_prompt,
        load_model,
        load_tokenizer,
    )

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/dpo_embodied.yaml"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--pool",
        type=Path,
        default=Path("data/processed/sft_embodied/dpo_pool_4k.jsonl"),
    )
    p.add_argument(
        "--output-dir", type=Path, default=Path("data/processed/dpo_embodied")
    )
    p.add_argument("--tokenizer", type=Path, default=Path("checkpoints/tokenizer"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    torch.manual_seed(args.seed)
    model = load_model(args.checkpoint, args.device)
    tok = load_tokenizer(args.tokenizer, model)

    def sample(row, seed):
        return sample_group(model, tok, chat_prompt(row["messages"]), cfg, seed)

    recovery_cfg = {**cfg, "temperature": cfg.get("recovery_temperature", 1.0)}

    def resample(row, seed):
        return sample_group(
            model, tok, chat_prompt(row["messages"]), recovery_cfg, seed
        )

    def fits(prompt, completion):
        messages = [*prompt, {"role": "assistant", "content": completion}]
        ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False)
        return len(ids) <= model.config.max_seq_len

    collect(
        args.pool,
        args.output_dir,
        sample,
        cfg,
        args.seed,
        {
            "checkpoint": str(args.checkpoint),
            "device": args.device,
            "checkpoint_sha256": digest(args.checkpoint),
            "tokenizer_sha256": digest(args.tokenizer / "tokenizer.json"),
        },
        fits,
        resample=resample,
    )


if __name__ == "__main__":
    main()
