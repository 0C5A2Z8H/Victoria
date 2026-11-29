"""Register the native decoder with Hugging Face for local checkpoints and lm-eval."""

from dataclasses import asdict
from typing import ClassVar

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    DynamicCache,
    GenerationMixin,
    PreTrainedConfig,
    PreTrainedModel,
)
from transformers.conversion_mapping import register_checkpoint_conversion_mapping
from transformers.core_model_loading import Chunk, Concatenate, WeightConverter
from transformers.modeling_outputs import CausalLMOutputWithPast

from src.model.gpt import GPTConfig, GPTForCausalLM


class ScratchConfig(PreTrainedConfig):
    model_type = "embodied_gpt"
    gpt: dict | None = None
    use_cache: bool = True
    eos_token_id: int = 0
    pad_token_id: int = 1
    bos_token_id: int = 0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        c = GPTConfig(**(self.gpt or {}))
        self.gpt = asdict(c)
        self.vocab_size = c.vocab_size
        self.max_position_embeddings = c.max_seq_len
        self.num_hidden_layers = c.n_layers
        self.hidden_size = c.d_model
        self.num_attention_heads = c.n_heads
        self.num_key_value_heads = c.n_kv_heads
        self.tie_word_embeddings = c.tie_embeddings


class ScratchLM(PreTrainedModel, GenerationMixin):
    config_class = ScratchConfig
    base_model_prefix = "model"
    _tied_weights_keys: ClassVar = {"model.head.weight": "model.embed.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = GPTForCausalLM(GPTConfig(**config.gpt))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GPTForCausalLM) and module.rope_cos is not None:
            # HF materializes non-persistent buffers as empty placeholders on load.
            module.reset_rope(module.rope_cos.device)

    def get_input_embeddings(self):
        return self.model.embed

    def get_output_embeddings(self):
        return self.model.head

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        cache=None,
        use_cache=False,
        **kwargs,
    ):
        past = None
        if cache is not None and cache.get_seq_length():
            past = tuple((layer.keys, layer.values) for layer in cache.layers)
        result = self.model(input_ids, labels, past, use_cache, attention_mask)
        cache = DynamicCache(result.past_key_values) if use_cache else None
        return CausalLMOutputWithPast(
            logits=result.logits, loss=result.loss, cache=cache
        )


AutoConfig.register(ScratchConfig.model_type, ScratchConfig)
AutoModelForCausalLM.register(ScratchConfig, ScratchLM)


class SplitQKV(Chunk):
    """Restore the original checkpoint layout, including narrower GQA K/V rows."""

    def convert(self, input_dict, source_patterns, target_patterns, config, **kwargs):
        (tensor,) = input_dict[source_patterns[0]]
        width = config.hidden_size
        kv = width // config.num_attention_heads * config.num_key_value_heads
        return dict(zip(target_patterns, tensor.split((width, kv, kv))))


class PackQKV(Concatenate):
    @property
    def reverse_op(self):
        return SplitQKV()


# Transformers streams shards directly into parameters, bypassing native load hooks.
register_checkpoint_conversion_mapping(
    ScratchConfig.model_type,
    [
        *[
            WeightConverter(
                [f"attn.{key}.{field}" for key in "qkv"],
                f"attn.qkv.{field}",
                [PackQKV()],
            )
            for field in ("weight", "bias")
        ],
        WeightConverter(
            [r"\.gate.weight", r"\.up.weight"], ".gate_up.weight", [Concatenate()]
        ),
    ],
)


def export_native(checkpoint, directory, tokenizer_dir):
    import hashlib
    from pathlib import Path

    import torch
    from transformers import AutoTokenizer

    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    signature = hashlib.sha256(
        (Path(tokenizer_dir) / "tokenizer.json").read_bytes()
    ).hexdigest()
    if state["inventory"]["tokenizer"] != signature:
        raise ValueError("Checkpoint and export tokenizer differ")
    with torch.device("meta"):
        wrapper = ScratchLM(ScratchConfig(gpt=state["model_config"]))
    wrapper.model.load_state_dict(state["model"], assign=True)
    wrapper.tie_weights()
    wrapper.save_pretrained(directory)
    AutoTokenizer.from_pretrained(tokenizer_dir).save_pretrained(directory)
