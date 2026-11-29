import torch
from torch.nn import functional as F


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
