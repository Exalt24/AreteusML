"""Serve a base model, or a base model with a merged LoRA adapter, behind an OpenAI-style chat endpoint.

vLLM does not run on native Windows, so this is the same idea on Hugging Face Transformers: a FastAPI app
with a micro-batcher. Requests that arrive within a few milliseconds of each other are generated as one
batch, which is what makes the evaluation's thread pool faster than one request at a time.

    python -m llm.serve --base Qwen/Qwen2.5-1.5B-Instruct --port 8000                      # base model
    python -m llm.serve --base Qwen/Qwen2.5-1.5B-Instruct --adapter out/adapter --port 8000  # merged adapter
"""

from __future__ import annotations

import argparse
import asyncio
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from pydantic import BaseModel

if TYPE_CHECKING:
    from collections.abc import Callable


class ChatRequest(BaseModel):
    model: str = "model"
    messages: list[dict]
    max_tokens: int = 24
    temperature: float = 0.0


class Batcher:
    """Collects requests for `wait_s` or until `max_batch` and runs them through one `generate_batch` call."""

    def __init__(
        self,
        generate_batch: Callable[[list[list[dict]], int], list[tuple[str, int]]],
        max_batch: int = 16,
        wait_s: float = 0.02,
    ):
        self.generate_batch, self.max_batch, self.wait_s = generate_batch, max_batch, wait_s
        self.queue: asyncio.Queue = asyncio.Queue()
        self.batches_run = 0
        self.largest_batch = 0

    async def submit(self, messages: list[dict], max_tokens: int) -> tuple[str, int]:
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((messages, max_tokens, fut))
        return await fut

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            items = [await self.queue.get()]
            deadline = loop.time() + self.wait_s
            while len(items) < self.max_batch:
                left = deadline - loop.time()
                if left <= 0:
                    break
                try:
                    items.append(await asyncio.wait_for(self.queue.get(), left))
                except TimeoutError:
                    break
            self.batches_run += 1
            self.largest_batch = max(self.largest_batch, len(items))
            try:
                outs = await loop.run_in_executor(
                    None, self.generate_batch, [i[0] for i in items], max(i[1] for i in items)
                )
                for (_, _, fut), out in zip(items, outs, strict=True):
                    fut.set_result(out)
            except Exception as exc:  # one bad batch must not stop the server
                for _, _, fut in items:
                    if not fut.done():
                        fut.set_exception(exc)


def make_app(generate_batch, model_name: str, max_batch: int = 16) -> FastAPI:
    batcher = Batcher(generate_batch, max_batch=max_batch)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(batcher.run())
        yield
        task.cancel()

    app = FastAPI(title="llm-serve", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model": model_name,
            "batches_run": batcher.batches_run,
            "largest_batch": batcher.largest_batch,
        }

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest) -> dict:
        text, n_tokens = await batcher.submit(req.messages, req.max_tokens)
        return {
            "object": "chat.completion",
            "model": req.model,
            "created": int(time.time()),
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"completion_tokens": n_tokens},
        }

    return app


def load_generator(base: str, adapter: str | None, load_4bit: bool = False, repetition_penalty: float | None = None):
    """The batch generator. `repetition_penalty` replaces the one in the model's own generation config."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(base, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if load_4bit
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    if repetition_penalty is not None:
        model.generation_config.repetition_penalty = repetition_penalty
    model.eval()

    @torch.inference_mode()
    def generate_batch(batch: list[list[dict]], max_tokens: int) -> list[tuple[str, int]]:
        prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        out = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        results = []
        for row in out[:, enc["input_ids"].shape[1] :]:
            ids = [i for i in row.tolist() if i != tok.pad_token_id]
            if tok.eos_token_id in ids:
                ids = ids[: ids.index(tok.eos_token_id)]
            results.append((tok.decode(ids, skip_special_tokens=True).strip(), len(ids)))
        return results

    return generate_batch


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument(
        "--load-4bit", action="store_true", help="load the model in 4-bit NF4 (a model too big for bf16 on 16 GB)"
    )
    a = ap.parse_args()
    app = make_app(load_generator(a.base, a.adapter, a.load_4bit), a.adapter or a.base, a.max_batch)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
