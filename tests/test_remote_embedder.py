"""Tests for the remote CLIP embedding backend (embeddings.backend: remote)."""

from __future__ import annotations

import math

import pytest
from aiohttp import web

from keystone.config import EmbeddingsConfig
from keystone.embedder import CLIP_DIM, RemoteClipEmbedder, create_embedder


def _unit(seed: float) -> list[float]:
    raw = [math.sin(seed + i) for i in range(CLIP_DIM)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


async def _start_server(*, fail_text: bool = False):
    async def health(_request):
        return web.json_response({"ok": True})

    async def embed_text(request):
        if fail_text:
            return web.json_response({"error": "boom"}, status=500)
        body = await request.json()
        return web.json_response({"embedding": _unit(len(body["text"]))})

    async def embed_texts(request):
        body = await request.json()
        return web.json_response({"embeddings": [_unit(len(t)) for t in body["texts"]]})

    async def embed_image(request):
        body = await request.json()
        regions = body.get("regions") or [[0.0, 0.0, 1.0, 1.0]]
        return web.json_response({"embeddings": [_unit(i) for i in range(len(regions))]})

    async def embed_images(request):
        body = await request.json()
        return web.json_response(
            {
                "embeddings": [
                    _unit(i) if i % 2 == 0 else None
                    for i in range(len(body["images_b64"]))
                ]
            }
        )

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_post("/embed_text", embed_text)
    app.router.add_post("/embed_texts", embed_texts)
    app.router.add_post("/embed_image", embed_image)
    app.router.add_post("/embed_images", embed_images)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    return runner, port


def _cfg(port: int, **kwargs) -> EmbeddingsConfig:
    return EmbeddingsConfig(
        backend="remote", remote_base_url=f"http://127.0.0.1:{port}", **kwargs
    )


def test_create_embedder_selects_remote():
    emb = create_embedder(_cfg(8092))
    assert isinstance(emb, RemoteClipEmbedder)
    assert emb.dimensions == CLIP_DIM
    assert emb.active_provider == "remote:http://127.0.0.1:8092"


async def test_embed_text_returns_normalized_vector():
    runner, port = await _start_server()
    emb = RemoteClipEmbedder(_cfg(port))
    try:
        vec = await emb.embed_text("a red car")
        assert len(vec) == CLIP_DIM
        assert abs(math.sqrt(sum(v * v for v in vec)) - 1.0) < 1e-6
    finally:
        await emb.close()
        await runner.cleanup()


async def test_embed_texts_batch_chunks_requests():
    runner, port = await _start_server()
    emb = RemoteClipEmbedder(_cfg(port))
    try:
        texts = [f"text-{i}" for i in range(5)]
        vecs = await emb.embed_texts_batch(texts, batch_size=2)
        assert len(vecs) == 5
        assert all(len(v) == CLIP_DIM for v in vecs)
    finally:
        await emb.close()
        await runner.cleanup()


async def test_embed_image_crops_one_vector_per_region():
    runner, port = await _start_server()
    emb = RemoteClipEmbedder(_cfg(port))
    try:
        regions = [(0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)]
        vecs = await emb.embed_image_crops(b"\x89PNG fake", regions)
        assert len(vecs) == 2
        assert all(len(v) == CLIP_DIM for v in vecs)
    finally:
        await emb.close()
        await runner.cleanup()


async def test_embed_images_batch_preserves_none_slots():
    runner, port = await _start_server()
    emb = RemoteClipEmbedder(_cfg(port))
    try:
        vecs = await emb.embed_images_batch([b"a", b"b", b"c", b"d"])
        assert len(vecs) == 4
        assert vecs[0] is not None and vecs[2] is not None
        assert vecs[1] is None and vecs[3] is None
    finally:
        await emb.close()
        await runner.cleanup()


async def test_missing_base_url_raises():
    emb = RemoteClipEmbedder(EmbeddingsConfig(backend="remote"))
    with pytest.raises(RuntimeError, match="remote_base_url"):
        await emb.embed_text("x")
    await emb.close()


async def test_http_error_surfaces_as_runtime_error():
    runner, port = await _start_server(fail_text=True)
    emb = RemoteClipEmbedder(_cfg(port))
    try:
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await emb.embed_text("x")
    finally:
        await emb.close()
        await runner.cleanup()
