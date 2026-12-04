"""Remote ONNX inference server for Keystone's `acceleration.provider: remote`.

Loads ONNX models from a directory and runs them on the host's GPU (or CPU),
so the AI Key box can offload LPR, face, enhance and AI Port detection.

Endpoints
---------
GET  /health                 -> {"ok", "providers", "models"}
GET  /models                 -> [{name, inputs, outputs}, ...]
GET  /models/{name}          -> {name, inputs, outputs}
POST /run {"model", "inputs"} -> {"outputs": {name: tensor}}

Tensors are base64-encoded raw little-endian bytes plus dtype and shape, so
numpy arrays round-trip exactly.
"""

from __future__ import annotations

import base64
import os
import threading
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODELS_DIR = os.environ.get("ONNX_MODELS_DIR", "/models")
PROVIDERS = [
    p.strip()
    for p in os.environ.get(
        "ONNX_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider"
    ).split(",")
    if p.strip()
]

app = FastAPI(title="Keystone remote ONNX server", version="1.0.0")
_sessions: dict[str, ort.InferenceSession] = {}
_lock = threading.Lock()


def _session(name: str) -> ort.InferenceSession:
    with _lock:
        if name not in _sessions:
            path = os.path.join(MODELS_DIR, name)
            if not os.path.isfile(path):
                raise HTTPException(status_code=404, detail=f"model {name!r} not found")
            _sessions[name] = ort.InferenceSession(path, providers=PROVIDERS)
        return _sessions[name]


def _meta(sess: ort.InferenceSession) -> dict[str, Any]:
    return {
        "inputs": [
            {"name": i.name, "shape": list(i.shape), "type": i.type}
            for i in sess.get_inputs()
        ],
        "outputs": [
            {"name": o.name, "shape": list(o.shape), "type": o.type}
            for o in sess.get_outputs()
        ],
    }


class Tensor(BaseModel):
    dtype: str
    shape: list[int]
    data: str


class RunIn(BaseModel):
    model: str
    inputs: dict[str, Tensor]


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "providers": list(ort.get_available_providers()),
        "models": sorted(
            f for f in os.listdir(MODELS_DIR) if f.endswith(".onnx")
        )
        if os.path.isdir(MODELS_DIR)
        else [],
    }


@app.get("/models")
def models() -> list[dict[str, Any]]:
    if not os.path.isdir(MODELS_DIR):
        return []
    out = []
    for name in sorted(f for f in os.listdir(MODELS_DIR) if f.endswith(".onnx")):
        out.append({"name": name, **_meta(_session(name))})
    return out


@app.get("/models/{name}")
def model_info(name: str) -> dict[str, Any]:
    return {"name": name, **_meta(_session(name))}


@app.post("/run")
def run(body: RunIn) -> dict[str, Any]:
    sess = _session(body.model)
    feed: dict[str, np.ndarray] = {}
    for key, tensor in body.inputs.items():
        raw = base64.b64decode(tensor.data)
        arr = np.frombuffer(raw, dtype=np.dtype(tensor.dtype))
        feed[key] = arr.reshape(tensor.shape).copy()
    try:
        outs = sess.run(None, feed)
    except Exception as exc:  # noqa: BLE001 - surface inference errors to caller
        raise HTTPException(status_code=500, detail=f"inference failed: {exc}") from exc
    names = [o.name for o in sess.get_outputs()]
    return {
        "outputs": {
            name: {
                "dtype": str(np.asarray(arr).dtype),
                "shape": list(np.asarray(arr).shape),
                "data": base64.b64encode(
                    np.ascontiguousarray(np.asarray(arr)).tobytes()
                ).decode(),
            }
            for name, arr in zip(names, outs)
        }
    }
