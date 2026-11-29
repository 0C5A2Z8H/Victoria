import math

import torch

from src.data.sft_dataset import chat_example, collate
from src.tokenizer.train_tokenizer import train
from src.training.trainer_dpo import completion_logps, dpo_loss


def test_assistant_mask_and_preference_gradient(tmp_path):
    tok = train(["你好 hello 再说一次 hi"], tmp_path, 300)
    msgs = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "再说一次"},
        {"role": "assistant", "content": "hi"},
    ]
    ex = chat_example(tok, msgs, 2048)
    assert ex[0] == tok.apply_chat_template(msgs, tokenize=True, return_dict=False)
    assert tok.decode([t for t in ex[1] if t != -100]) == "hello<|im_end|>hi<|im_end|>"
    assert chat_example(tok, msgs, 2) is None
    last = chat_example(tok, msgs, 2048, last_reply_only=True)
    assert tok.decode([t for t in last[1] if t != -100]) == "hi<|im_end|>"
    ids, labels = collate([ex, chat_example(tok, msgs[:2], 2048)], tok.pad_token_id)
    assert (labels[ids == tok.pad_token_id] == -100).all()
    logits = torch.zeros(1, 3, 4)
    logp = completion_logps(logits, torch.tensor([[-100, -100, 2]]))
    torch.testing.assert_close(logp, torch.tensor([-math.log(4)]))
    pc = torch.tensor([1.0], requires_grad=True)
    pr = torch.tensor([1.0], requires_grad=True)
    ref = torch.tensor([1.0], requires_grad=True)
    loss = dpo_loss(pc, pr, ref, ref)
    assert abs(loss.item() - math.log(2)) < 1e-6
    loss.backward()
    assert pc.grad < 0 and pr.grad > 0 and ref.grad is None
