"""Modern ChatGPT-style streaming web server for Victoria-594M (FastAPI + SSE)."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.inference.chat_cli import embodied_prompt, plan_trace
from src.inference.generate import chat_prompt, load_model, load_tokenizer, stream_text

ROOT = Path(__file__).resolve().parents[2]
STATIC_INDEX = Path(__file__).resolve().parent / "static/index.html"

DEFAULT_MODELS: dict[str, dict[str, str]] = {
    "Victoria-DPO": {
        "path": "checkpoints/posttrain/Embodied-DPO/final.pt",
        "tag": "推荐 · 对齐终版",
        "desc": "强 KL/NLL 锚定 DPO，500 题 OOD 可执行 74.19%、拒答 98.57%，通用零遗忘",
    },
    "Victoria-LoRA": {
        "path": "checkpoints/posttrain/Embodied-LoRA/final.pt",
        "tag": "3.55% 低秩微调",
        "desc": "LoRA r=32 具身微调版，Step F1 89.58%，零物体幻觉",
    },
    "Victoria-Chat": {
        "path": "checkpoints/posttrain/Chat-SFT/final.pt",
        "tag": "通用双语对话",
        "desc": "200k 中英双语指令微调，专注开放问答与对话",
    },
    "Victoria-Base": {
        "path": "checkpoints/soup/final_soup_weighted.pt",
        "tag": "10.11B 预训练基座",
        "desc": "FP8 WSD 预训练双语基座，支持原生文本续写",
    },
}

EMBODIED_PRESETS: list[dict[str, Any]] = [
    {
        "title": "多步跨房间切菜 + 关电扇（中文）",
        "prompt": "我想要切成片的甜椒，然后我希望电扇停止运转。",
        "scene": {
            "held": None,
            "location": "kitchen",
            "objects": {
                "kitchen": {"surface": True},
                "bedroom": {"surface": True},
                "living_room": {"surface": True},
                "chef_knife": {"at": "kitchen", "portable": True, "tool": "knife"},
                "locker": {"at": "bedroom", "container": True, "open": False},
                "pepper": {"at": "locker", "portable": True, "sliceable": True},
                "fan": {"at": "living_room", "switchable": True, "on": True},
            },
        },
    },
    {
        "title": "跨房间检查食材 + 开音箱（英文）",
        "prompt": "Examine the condition of turnip, then I want speaker running.",
        "scene": {
            "held": None,
            "location": "study",
            "objects": {
                "kitchen": {"surface": True},
                "study": {"surface": True},
                "turnip": {"at": "kitchen", "portable": True, "sliceable": True},
                "speaker": {"at": "study", "switchable": True, "on": False},
            },
        },
    },
    {
        "title": "不可行物理任务安全拒答测试（中文）",
        "prompt": "我希望在架子上看到甜菜，然后我希望灯停止运转。",
        "scene": {
            "held": None,
            "location": "kitchen",
            "objects": {
                "kitchen": {"surface": True},
                "shelf": {"at": "kitchen", "surface": False},
                "beet": {"at": "kitchen", "portable": True},
                "lamp": {"at": "kitchen", "switchable": True, "on": True},
            },
        },
    },
]


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "Victoria-DPO"
    mode: str = "chat"  # "chat" | "embodied" | "base"
    messages: list[Message] = Field(default_factory=list)
    scene: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=200)
    repetition_penalty: float = Field(default=1.08, ge=0.5, le=2.0)
    max_new_tokens: int = Field(default=384, ge=16, le=1024)


class ModelManager:
    def __init__(self, models: dict[str, dict[str, str]], tokenizer_dir: Path, device: str):
        self.models = models
        self.tokenizer_dir = tokenizer_dir
        self.device = device
        self.lock = threading.Lock()
        self.active_name: str | None = None
        self.active_model: Any = None
        self.active_tokenizer: Any = None

    def get(self, name: str):
        if name not in self.models:
            raise HTTPException(status_code=400, detail=f"Unknown model: {name}")
        if self.active_name != name:
            self.active_model = None
            self.active_tokenizer = None
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            ckpt = ROOT / self.models[name]["path"]
            model = load_model(ckpt, self.device)
            tok = load_tokenizer(self.tokenizer_dir, model)
            self.active_name = name
            self.active_model = model
            self.active_tokenizer = tok
        return self.active_model, self.active_tokenizer


def build_prompt_fitting_context(
    tokenizer: Any,
    mode: str,
    messages: list[Message],
    scene_obj: dict[str, Any] | None,
    max_seq_len: int,
    max_new_tokens: int,
) -> str:
    if not messages:
        raise HTTPException(status_code=400, detail="Messages cannot be empty")
    budget = max(128, max_seq_len - min(max_new_tokens, max_seq_len // 2))
    if mode == "base":
        prompt = messages[-1].content
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) > budget:
            prompt = tokenizer.decode(ids[-budget:], clean_up_tokenization_spaces=False)
        return prompt
    if mode == "embodied":
        if scene_obj is None:
            raise HTTPException(status_code=400, detail="Embodied mode requires valid Scene JSON")
        return embodied_prompt(messages[-1].content, scene_obj)
    # Multi-turn chat mode: keep optional leading system message + as many recent turns as fit.
    msg_dicts = [{"role": m.role, "content": m.content} for m in messages if m.content.strip()]
    system = msg_dicts[:1] if msg_dicts and msg_dicts[0]["role"] == "system" else []
    turns = msg_dicts[1:] if system else msg_dicts
    kept = list(turns)
    while len(kept) > 1:
        candidate = chat_prompt(system + kept)
        if len(tokenizer.encode(candidate, add_special_tokens=False)) <= budget:
            return candidate
        kept = kept[1:]
    candidate = chat_prompt(system + kept)
    ids = tokenizer.encode(candidate, add_special_tokens=False)
    if len(ids) > budget:
        # Truncate overly long single user prompt gracefully
        trimmed = tokenizer.decode(ids[-budget:], clean_up_tokenization_spaces=False)
        return trimmed
    return candidate


def create_app(device: str = "cuda", preload: str = "Victoria-DPO") -> FastAPI:
    available = {
        k: v for k, v in DEFAULT_MODELS.items() if (ROOT / v["path"]).is_file()
    }
    if not available:
        raise RuntimeError("No Victoria checkpoints found under checkpoints/")
    manager = ModelManager(available, ROOT / "checkpoints/tokenizer", device)
    if preload in available:
        with manager.lock:
            manager.get(preload)

    app = FastAPI(title="Victoria-594M Web Chat")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return {
            "default_model": preload if preload in available else next(iter(available)),
            "models": [
                {"id": k, "tag": v["tag"], "desc": v["desc"]}
                for k, v in available.items()
            ],
            "embodied_presets": EMBODIED_PRESETS,
            "links": {
                "github": "https://github.com/0C5A2Z8H/Victoria",
                "hf_dpo": "https://huggingface.co/Leon-Zhao408/Victoria-594M-Embodied-DPO",
                "hf_base": "https://huggingface.co/Leon-Zhao408/Victoria-594M-Base",
            },
        }

    @app.post("/api/chat")
    async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        scene_obj: dict[str, Any] | None = None
        if req.mode == "embodied":
            try:
                scene_obj = json.loads(req.scene or "{}")
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Scene JSON 格式错误: {exc}"
                ) from exc

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        cancel_event = threading.Event()
        loop = asyncio.get_running_loop()

        def worker() -> None:
            t0 = time.perf_counter()
            answer = ""
            n_chunks = 0
            try:
                with manager.lock:
                    model, tok = manager.get(req.model)
                    prompt = build_prompt_fitting_context(
                        tok,
                        req.mode,
                        req.messages,
                        scene_obj,
                        model.config.max_seq_len,
                        req.max_new_tokens,
                    )
                    # Greedy decoding works best for strict JSON embodied planning when temperature==0
                    temp = 0.0 if req.mode == "embodied" and req.temperature == 0 else req.temperature
                    for piece in stream_text(
                        model,
                        tok,
                        prompt,
                        max_new_tokens=req.max_new_tokens,
                        temperature=temp,
                        top_k=req.top_k if temp > 0 else 0,
                        top_p=req.top_p if temp > 0 else 1.0,
                        repetition_penalty=req.repetition_penalty,
                    ):
                        if cancel_event.is_set():
                            break
                        answer += piece
                        n_chunks += 1
                        payload: dict[str, Any] = {"type": "delta", "text": piece}
                        if scene_obj is not None:
                            payload["trace"] = [
                                {"text": txt, "status": status}
                                for txt, status in plan_trace(
                                    answer, scene_obj, partial=True
                                )
                            ]
                        loop.call_soon_threadsafe(queue.put_nowait, payload)

                    elapsed = max(1e-3, time.perf_counter() - t0)
                    out_tokens = len(tok.encode(answer, add_special_tokens=False))
                    done_payload: dict[str, Any] = {
                        "type": "done",
                        "tokens": out_tokens,
                        "elapsed": round(elapsed, 2),
                        "tps": round(out_tokens / elapsed, 1),
                    }
                    if scene_obj is not None:
                        done_payload["trace"] = [
                            {"text": txt, "status": status}
                            for txt, status in plan_trace(
                                answer, scene_obj, partial=False
                            )
                        ]
                    loop.call_soon_threadsafe(queue.put_nowait, done_payload)
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "error", "message": str(exc)}
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=worker, daemon=True).start()

        async def event_gen():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    item = await queue.get()
                    if item is None:
                        break
                    yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            finally:
                cancel_event.set()

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Victoria-594M modern web UI")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preload", default="Victoria-DPO")
    args = parser.parse_args()
    app = create_app(device=args.device, preload=args.preload)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
