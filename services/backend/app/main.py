"""milOS DGX Workshop backend.

Contracts are in docs/data-contracts.md.
"""

import asyncio
import base64
import json
from collections.abc import AsyncIterator

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import gpu
from .llm import llm_client, stream_chat, vlm_client
from .settings import settings

app = FastAPI(title="milOS DGX Workshop")


def sse(events: AsyncIterator[dict]) -> StreamingResponse:
    async def body() -> AsyncIterator[str]:
        async for event in events:
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/config")
def config() -> dict:
    return {
        "client_name": settings.client_name,
        "llm_model": settings.llm_model,
        "vlm_model": settings.vlm_model,
    }


@app.get("/api/models")
async def models() -> dict:
    """Models available on the server, so the UI can offer the showcase model."""
    listing = await llm_client.models.list()
    return {"models": sorted(m.id for m in listing.data)}


class ChatRequest(BaseModel):
    messages: list[dict]
    model: str | None = None


@app.post("/api/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    return sse(stream_chat(llm_client, request.model or settings.llm_model, request.messages))


@app.post("/api/vision")
async def vision(image: UploadFile = File(...), prompt: str = Form(...)) -> StreamingResponse:
    encoded = base64.b64encode(await image.read()).decode()
    data_url = f"data:{image.content_type or 'image/jpeg'};base64,{encoded}"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    return sse(stream_chat(vlm_client, settings.vlm_model, messages))


@app.get("/api/gpu/stream")
async def gpu_stream() -> StreamingResponse:
    async def samples() -> AsyncIterator[dict]:
        while True:
            yield gpu.sample()
            await asyncio.sleep(1)

    return sse(samples())
