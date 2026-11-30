"""Full-parameter or low-rank instruction tuning on ChatML JSONL."""

import json
from array import array

from src.data.sft_dataset import chat_example
from src.training.posttrain import arguments, batch_tensors, train
from src.training.trainer_pretrain import head_loss


def read_split(path, tokenizer, max_length):
    examples = []
    with path.open() as stream:
        for line in stream:
            item = chat_example(tokenizer, json.loads(line)["messages"], max_length)
            if item is None:
                raise ValueError(f"Truncated or empty supervision in {path}")
            examples.append(tuple(array("i", values) for values in item))
    return examples


def objective(args, model, tok, splits, identity):
    def loss(split, indices):
        rows = [splits[split][i] for i in indices]
        ids, labels, mask = batch_tensors(rows, tok.pad_token_id, args.device)
        hidden, _ = model.hidden_states(ids[:, :-1], attention_mask=mask[:, :-1])
        targets = labels[:, 1:]
        count = (targets != -100).sum().item()
        return head_loss(model.head.weight, hidden, targets) / count, count, {}

    return loss, {k: [len(x[0]) for x in rows] for k, rows in splits.items()}


def main(argv=None):
    p = arguments()
    p.add_argument("--mode", choices=("full", "lora"), default="full")
    args = p.parse_args(argv)
    if args.lr is None:
        args.lr = 1e-4 if args.mode == "lora" else 2e-5
    train(args, read_split, objective)


if __name__ == "__main__":
    main()
