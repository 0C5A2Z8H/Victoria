"""Language-model loss per text token and per original UTF-8 byte."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def validation_batch_size(device, length, batch_size=None):
    """Use up to 16k context tokens per CUDA validation batch."""
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError("Validation batch size must be positive")
        return batch_size
    if torch.device(device).type == "cuda":
        return max(1, min(8, 16384 // length))
    return 1


@torch.inference_mode()
def validation_metrics(model, parts, byte_count, device, batch_size=1, forward=None):
    """Score whole shards with an EOS prefix and one prediction per text token."""
    training = model.training
    model.eval()
    seq = model.config.max_seq_len
    capacity = batch_size * seq
    nll = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    try:
        for tokens in parts:
            for start in range(0, len(tokens), capacity):
                real = tokens[start : start + capacity]
                # Every row starts with the token preceding its first target.
                history = np.zeros(capacity + 1, dtype=np.int64)
                history[0] = tokens[start - 1] if start else 0
                history[1 : len(real) + 1] = real
                ids = torch.from_numpy(history).to(device)
                x = ids[:-1].reshape(batch_size, seq)
                targets = ids[1:].reshape(batch_size, seq)
                y = targets.masked_fill(targets == 0, -100)
                count += np.count_nonzero(real)
                if forward is None:
                    logits = model(x).logits
                    batch_nll = F.cross_entropy(
                        logits.flatten(0, 1).float(), y.flatten(), reduction="sum"
                    )
                else:
                    batch_nll = forward(model, x, y)
                nll += batch_nll.double()
    finally:
        model.train(training)
    if count < 1 or byte_count < 1:
        raise ValueError("Validation needs text tokens and source bytes")
    total = nll.item()
    loss = total / count
    if not math.isfinite(loss) or loss > 709:
        raise FloatingPointError(f"Invalid validation loss {loss}")
    return {
        "tokens": int(count),
        "bytes": int(byte_count),
        "loss": loss,
        "ppl": math.exp(loss),
        "bpb": total / (math.log(2) * byte_count),
    }
