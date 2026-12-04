"""Tests for the remote ONNX inference backend (acceleration.provider: remote)."""

from __future__ import annotations

import asyncio
import base64

import numpy as np
import pytest
from aiohttp import web

from keystone.config import AccelerationConfig
from keystone.ort_runtime import RemoteOrtSession, create_onnx_session


async def _start_server(*, fail_run: bool = False):
    async def model_info(request):
        return web.json_response(
            {
                "name": request.match_info["name"],
                "inputs": [{"name": "x", "shape": [1, 3], "type": "tensor(float)"}],
                "outputs": [{"name": "y", "shape": [1, 3], "type": "tensor(float)"}],
            }
        )

    async def run(request):
        if fail_run:
            return web.json_response({"detail": "boom"}, status=500)
        body = await request.json()
        tensor = body["inputs"]["x"]
        arr = np.frombuffer(
            base64.b64decode(tensor["data"]), dtype=np.dtype(tensor["dtype"])
        ).reshape(tensor["shape"])
        out = (arr * 2).astype(np.float32)
        return web.json_response(
            {
                "outputs": {
                    "y": {
                        "dtype": str(out.dtype),
                        "shape": list(out.shape),
                        "data": base64.b64encode(out.tobytes()).decode(),
                    }
                }
            }
        )

    app = web.Application()
    app.router.add_get("/models/{name}", model_info)
    app.router.add_post("/run", run)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, runner.addresses[0][1]


async def test_remote_session_metadata_and_run():
    runner, port = await _start_server()
    sess = RemoteOrtSession("model.onnx", f"http://127.0.0.1:{port}")
    try:
        inputs = await asyncio.to_thread(sess.get_inputs)
        outputs = await asyncio.to_thread(sess.get_outputs)
        assert inputs[0].name == "x"
        assert outputs[0].name == "y"
        feed = {"x": np.ones((1, 3), dtype=np.float32)}
        result = await asyncio.to_thread(sess.run, None, feed)
        assert result[0].shape == (1, 3)
        assert np.allclose(result[0], 2.0)
        named = await asyncio.to_thread(sess.run, ["y"], feed)
        assert np.allclose(named[0], 2.0)
    finally:
        await runner.cleanup()


async def test_remote_session_http_error_raises():
    runner, port = await _start_server(fail_run=True)
    sess = RemoteOrtSession("model.onnx", f"http://127.0.0.1:{port}")
    try:
        with pytest.raises(Exception):
            await asyncio.to_thread(
                sess.run, None, {"x": np.ones((1, 3), dtype=np.float32)}
            )
    finally:
        await runner.cleanup()


def test_create_onnx_session_selects_remote():
    acc = AccelerationConfig(provider="remote", remote_base_url="http://127.0.0.1:8093")
    sess, provider = create_onnx_session("/tmp/yolox_m.onnx", acceleration=acc)
    assert isinstance(sess, RemoteOrtSession)
    assert sess.model_name == "yolox_m.onnx"
    assert provider == "RemoteExecutionProvider"


def test_create_onnx_session_remote_requires_base_url():
    acc = AccelerationConfig(provider="remote")
    with pytest.raises(ValueError, match="remote_base_url"):
        create_onnx_session("/tmp/yolox_m.onnx", acceleration=acc)
