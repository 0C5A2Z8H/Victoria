"""Local streaming Gradio demo. Supply named native (merged for LoRA) checkpoints."""

import argparse
import json

from src.inference.chat_cli import embodied_prompt, plan_trace
from src.inference.generate import chat_prompt, load_model, load_tokenizer, stream_text

NAMES = ["Base Soup", "Chat-SFT", "Embodied Full", "LoRA", "DPO"]


def build_demo(paths, tokenizer_dir, device):
    import gradio as gr

    loaded = {}

    def respond(
        name, mode, user, scene_text, temperature, top_k, top_p, penalty, budget
    ):
        if name not in loaded:
            loaded.clear()
            model = load_model(paths[name], device)
            loaded[name] = model, load_tokenizer(tokenizer_dir, model)
        model, tokenizer = loaded[name]
        scene = None
        prompt = user
        if mode == "embodied":
            scene = json.loads(scene_text)
            prompt = embodied_prompt(user, scene)
        elif mode == "chat":
            prompt = chat_prompt([{"role": "user", "content": user}])
        answer = ""
        for piece in stream_text(
            model,
            tokenizer,
            prompt,
            temperature=temperature,
            top_p=top_p,
            top_k=int(top_k),
            repetition_penalty=penalty,
            max_new_tokens=int(budget),
        ):
            answer += piece
            yield (
                answer,
                plan_trace(answer, scene, partial=True) if scene is not None else [],
            )
        yield answer, plan_trace(answer, scene) if scene is not None else []

    with gr.Blocks() as demo:
        gr.Markdown("# Household planning")
        with gr.Row():
            model = gr.Dropdown(
                list(paths), value=next(iter(paths)), label="Checkpoint"
            )
            mode = gr.Radio(
                ["base", "chat", "embodied"], value="embodied", label="Mode"
            )
        user = gr.Textbox(label="Prompt")
        scene = gr.Textbox(
            label="Scene JSON",
            value='{"location":"kitchen","objects":{"kitchen":{},"cup":{"at":"kitchen","portable":true}}}',
        )
        with gr.Row():
            temperature = gr.Slider(0, 2, value=0, label="Temperature")
            top_k = gr.Slider(0, 100, value=0, step=1, label="Top k")
            top_p = gr.Slider(0.01, 1, value=1, label="Top p")
            penalty = gr.Slider(0.5, 2, value=1, label="Repetition penalty")
            budget = gr.Slider(1, 1024, value=512, step=1, label="New tokens")
        submit = gr.Button("Generate")
        answer = gr.Textbox(label="Completion")
        trace = gr.HighlightedText(
            label="Step execution",
            color_map={"valid": "green", "error": "red", "refusal": "yellow"},
        )
        submit.click(
            respond,
            [model, mode, user, scene, temperature, top_k, top_p, penalty, budget],
            [answer, trace],
            concurrency_limit=1,
        )
    return demo


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("base-soup", "chat-sft", "embodied-full", "lora", "dpo"):
        cli.add_argument("--" + flag)
    cli.add_argument("--tokenizer", default="checkpoints/tokenizer")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    paths = {
        name: path
        for name, path in zip(
            NAMES,
            (args.base_soup, args.chat_sft, args.embodied_full, args.lora, args.dpo),
            strict=True,
        )
        if path
    }
    if not paths:
        cli.error("Supply one or more named checkpoints")
    build_demo(paths, args.tokenizer, args.device).queue().launch(
        server_name="127.0.0.1", share=False
    )


if __name__ == "__main__":
    main()
