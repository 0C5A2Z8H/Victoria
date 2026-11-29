"""ChatML inputs and labels, with the role prefix and padding excluded from loss."""

import torch
from torch.nn.utils.rnn import pad_sequence


def chat_example(tokenizer, messages, max_length, last_reply_only=False):
    text = ""
    spans = []
    for i, message in enumerate(messages):
        role = message["role"]
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Unknown role: {role}")
        text += f"<|im_start|>{role}\n"
        start = len(text)
        text += message["content"] + "<|im_end|>"
        if role == "assistant" and (not last_reply_only or i == len(messages) - 1):
            spans.append((start, len(text)))
        text += "\n"
    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_length,
    )
    labels = [
        token if any(a <= left < right <= b for a, b in spans) else -100
        for token, (left, right) in zip(enc.input_ids, enc.offset_mapping, strict=True)
    ]
    # The causal LM shifts labels by one. Skip prompts whose reply was truncated.
    if all(label == -100 for label in labels[1:]):
        return None
    return enc.input_ids, labels


def collate(examples, pad_id=1):
    examples = [example for example in examples if example is not None]
    if not examples:
        raise ValueError("Batch has no supervised assistant tokens")
    ids, labels = zip(*examples, strict=True)
    return (
        pad_sequence(
            [torch.tensor(x) for x in ids], batch_first=True, padding_value=pad_id
        ),
        pad_sequence(
            [torch.tensor(x) for x in labels], batch_first=True, padding_value=-100
        ),
    )
