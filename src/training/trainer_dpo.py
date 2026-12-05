import json
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F

from src.data.sft_dataset import chat_example
from src.training.posttrain import arguments, autocast, batch_tensors, save_pt, train
from src.training.trainer_pretrain import head_loss


def completion_logps(logits, labels):
    target = labels[:, 1:]
    score = -F.cross_entropy(
        logits[:, :-1].transpose(1, 2).float(),
        target,
        reduction="none",
        ignore_index=-100,
    )
    return score.sum(-1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1):
    margin = (policy_chosen - policy_rejected) - (ref_chosen - ref_rejected).detach()
    return -F.logsigmoid(beta * margin).mean()


def preference_loss(policy, reference, input_ids, labels, beta=0.1):
    """Stack chosen examples first, followed by the matched rejected examples."""
    if input_ids.shape[0] % 2 or (labels[:, 1:] != -100).sum(1).min() == 0:
        raise ValueError("Each preference pair needs two nonempty completions")
    chosen, rejected = completion_logps(policy(input_ids).logits, labels).chunk(2)
    reference.eval()
    with torch.no_grad():
        good, bad = completion_logps(reference(input_ids).logits, labels).chunk(2)
    return dpo_loss(chosen, rejected, good, bad, beta)


def read_split(path, tok, max_length):
    pairs = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            sides = []
            for key in ("chosen", "rejected"):
                messages = [*row["prompt"], {"role": "assistant", "content": row[key]}]
                if not row[key].strip():
                    raise ValueError(f"Empty {key} in {path}")
                encoded = tok.apply_chat_template(
                    messages, tokenize=True, return_dict=False
                )
                if len(encoded) > max_length:
                    raise ValueError(f"Overlength {key} in {path}")
                example = chat_example(tok, messages, max_length, last_reply_only=True)
                if example is None:
                    raise ValueError(f"No supervised {key} in {path}")
                sides.append(example)
            if sides[0] == sides[1]:
                raise ValueError("Identical preference completions after tokenization")
            pairs.append(sides)
    return pairs


def objective(args, model, tok, splits, identity):
    def logps(split, indices):
        rows = [splits[split][i][side] for side in (0, 1) for i in indices]
        ids, labels = batch_tensors(rows, tok.pad_token_id, args.device)
        hidden, _ = model.hidden_states(ids[:, :-1])
        # Evaluate the vocabulary projection in fused/chunked form per completion.
        sums = torch.stack(
            [
                -head_loss(model.head.weight, h.unsqueeze(0), y.unsqueeze(0))
                for h, y in zip(hidden, labels[:, 1:], strict=True)
            ]
        )
        good, bad = sums.chunk(2)
        counts = (labels[: len(indices), 1:] != -100).sum(-1)
        return good, bad, counts

    cache_path = args.output_dir / "reference.pt"
    signature = {k: identity[k] for k in ("checkpoint", "tokenizer", "train", "val")}
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cache["signature"] != signature:
            raise ValueError("Reference cache belongs to different weights or data")
        refs = cache["logps"]
    else:
        refs = {}
        model.eval()
        with torch.no_grad(), autocast(args.device):
            for split, pairs in splits.items():
                chunks = []
                for i in range(0, len(pairs), args.batch_size):
                    indices = range(i, min(i + args.batch_size, len(pairs)))
                    good, bad, _ = logps(split, indices)
                    chunks.append(torch.stack((good, bad), 1).cpu().float())
                refs[split] = torch.cat(chunks)
        save_pt(cache_path, {"signature": signature, "logps": refs})
    for split, pairs in splits.items():
        if refs[split].shape != (len(pairs), 2) or not refs[split].isfinite().all():
            raise ValueError("Invalid reference log probabilities")

    def loss(split, indices):
        good, bad, counts = logps(split, indices)
        ref_good, ref_bad = refs[split][indices].to(args.device).unbind(1)
        margin = args.beta * ((good - ref_good) - (bad - ref_bad))
        value = dpo_loss(good, bad, ref_good, ref_bad, args.beta)
        value -= args.nll_weight * (good / counts).mean()
        return (
            value,
            len(indices),
            {
                "reward_margin": margin.detach().mean().item(),
                "accuracy": (margin > 0).float().mean().item(),
            },
        )

    return loss, {
        k: [max(len(side[0]) for side in pair) for pair in pairs]
        for k, pairs in splits.items()
    }


def main(argv=None):
    p = arguments(dpo=True)
    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs/dpo_embodied.yaml").read_text()
    )
    p.set_defaults(
        mode="dpo",
        lr=cfg["lr"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        weight_decay=cfg.get("weight_decay", 0.0),
        neftune_alpha=cfg.get("neftune_alpha", 0.0),
    )
    p.add_argument("--beta", type=float, default=cfg["beta"])
    p.add_argument("--nll-weight", type=float, default=cfg["nll_weight"])
    args = p.parse_args(argv)
    train(args, read_split, objective)


if __name__ == "__main__":
    main()
