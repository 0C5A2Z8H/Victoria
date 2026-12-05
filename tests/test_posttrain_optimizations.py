import json
from copy import deepcopy
from dataclasses import asdict

import pytest
import torch

from scripts.average_checkpoints import blend, grid
from src.data.prepare_dpo import select_pair
from src.model.gpt import GPTConfig, GPTForCausalLM
from src.model.lora import inject_lora, merge_and_unload
from src.tokenizer.train_tokenizer import train
from src.training import trainer_sft
from src.training.posttrain import (
    digest,
    export_state_dict,
    load_base,
    register_neftune,
)


def test_dpo_select_pair_prefers_high_f1_chosen_and_hard_negative():
    scene = {
        "location": "table",
        "objects": {
            "table": {"surface": True},
            "apple": {"at": "table", "portable": True, "sliceable": True},
        },
    }
    ref = {
        "feasible": True,
        "goal": "inspect apple",
        "plan": [{"step": 1, "action": "inspect", "target": "apple"}],
    }
    row = {
        "scene": scene,
        "goal_state": {"objects": {"apple": {"inspected": True}}},
        "reference": ref,
        "messages": [
            {"role": "user", "content": "Inspect apple"},
            {"role": "assistant", "content": json.dumps(ref)},
        ],
    }
    redundant_good = json.dumps(
        {
            "feasible": True,
            "goal": "inspect apple",
            "plan": [
                {"step": 1, "action": "inspect", "target": "table"},
                {"step": 2, "action": "inspect", "target": "apple"},
            ],
        }
    )
    optimal_good = json.dumps(ref)
    syntax_bad = "{broken json"
    hard_negative = json.dumps(
        {
            "feasible": True,
            "goal": "inspect apple",
            "plan": [{"step": 1, "action": "slice", "target": "apple"}],
        }
    )
    pair, status = select_pair(
        row,
        [redundant_good, syntax_bad, optimal_good, hard_negative],
        lambda _p, _t: True,
    )
    assert status == "on_policy"
    assert pair["chosen"] == optimal_good
    assert pair["rejected"] == hard_negative


def test_soup_grid_includes_tail_and_recency_weights():
    candidates = list(grid(5))
    assert candidates[0] == pytest.approx([0.2] * 5)
    assert [0.0, 0.0, 0.0, 0.5, 0.5] in candidates
    assert [0.05, 0.1, 0.15, 0.3, 0.4] in candidates
    assert candidates[-1] == [0.0, 0.0, 0.0, 0.0, 1.0]
    for weights in candidates:
        assert sum(weights) == pytest.approx(1.0)
    states = [
        {"model": {"embed.weight": torch.full((2, 2), float(i)), "head.weight": torch.full((2, 2), float(i))}}
        for i in range(1, 6)
    ]
    sd = blend(states, [0.0, 0.0, 0.0, 0.5, 0.5], tie_embeddings=True)
    torch.testing.assert_close(sd["embed.weight"], torch.full((2, 2), 4.5))
    assert sd["head.weight"] is sd["embed.weight"]


def test_export_state_dict_neftune_best_checkpoint_and_lora_rank(tmp_path):
    torch.manual_seed(7)
    tok_dir = tmp_path / "tok"
    tok = train(["hello world inspect apple ok"], tok_dir, 290)
    sig = digest(tok_dir / "tokenizer.json")
    cfg = GPTConfig(
        vocab_size=len(tok),
        d_model=16,
        d_ff=24,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        max_seq_len=64,
    )
    model = GPTForCausalLM(cfg)
    base = tmp_path / "base.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(cfg),
            "inventory": {"tokenizer": sig},
        },
        base,
    )

    # Verify non-mutating LoRA export matches merge_and_unload bit-for-bit.
    lora_model = deepcopy(model)
    inject_lora(lora_model, r=4, alpha=8.0, dropout=0.0)
    for name, p in lora_model.named_parameters():
        if name.endswith(".B"):
            torch.nn.init.ones_(p)
    exported = export_state_dict(lora_model)
    merged = merge_and_unload(deepcopy(lora_model)).state_dict()
    assert exported.keys() == merged.keys()
    for k in merged:
        torch.testing.assert_close(exported[k], merged[k], rtol=0, atol=0)

    # Verify NEFTune hook only perturbs training forward pass, never eval().
    x = torch.tensor([[2, 3, 4]])
    model.eval()
    clean = model.embed(x).clone()
    hook = register_neftune(model, 5.0)
    try:
        torch.testing.assert_close(model.embed(x), clean, rtol=0, atol=0)
        model.train()
        noisy = model.embed(x)
        assert not torch.equal(noisy, clean)
    finally:
        hook.remove()

    # Verify SFT saves best.pt, custom LoRA rank, weight_decay, and resumes deterministically.
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"hello {i}"},
                {"role": "assistant", "content": "world ok"},
            ]
        }
        for i in range(4)
    ]
    for split in ("train", "val"):
        (data_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    common = [
        "--checkpoint",
        str(base),
        "--data-dir",
        str(data_dir),
        "--tokenizer",
        str(tok_dir),
        "--mode",
        "lora",
        "--batch-size",
        "2",
        "--epochs",
        "2",
        "--eval-every",
        "1",
        "--weight-decay",
        "0.01",
        "--neftune-alpha",
        "5.0",
        "--lora-r",
        "4",
        "--lora-alpha",
        "8",
        "--lora-dropout",
        "0.05",
    ]
    resumed_dir = tmp_path / "resumed"
    trainer_sft.main([*common, "--output-dir", str(resumed_dir), "--stop-after", "2"])
    trainer_sft.main([*common, "--output-dir", str(resumed_dir), "--resume"])
    assert (resumed_dir / "best.pt").is_file()
    assert (resumed_dir / "best_adapter.pt").is_file()
    adapter = torch.load(resumed_dir / "adapter.pt", weights_only=True)
    assert adapter["config"] == {"r": 4, "alpha": 8.0, "dropout": 0.05}
    best_model, _ = load_base(resumed_dir / "best.pt", sig)
    assert best_model.config == cfg
    metrics = [
        json.loads(line)
        for line in (resumed_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert metrics[-1]["best_val_loss"] == min(r["val_loss"] for r in metrics)
    continuous_dir = tmp_path / "continuous"
    trainer_sft.main([*common, "--output-dir", str(continuous_dir)])
    for a, b in zip(
        load_base(continuous_dir / "final.pt", sig)[0].parameters(),
        load_base(resumed_dir / "final.pt", sig)[0].parameters(),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
