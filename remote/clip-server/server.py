"""CLIP ViT-L/14 embedding server for Keystone's `embeddings.backend: remote`.

Serves the same 768-dim joint image/text space as Keystone's local ONNX CLIP
path (Xenova/clip-vit-large-patch14 == openai/clip-vit-large-patch14), so
vectors are interchangeable. Runs on a GPU host to take embedding work off the
AI Key box.

Endpoints
---------
GET  /health                     -> {"ok", "model", "device", "dim"}
POST /embed_text   {"text"}      -> {"embedding": [768 floats]}
POST /embed_texts  {"texts"}     -> {"embeddings": [[768 floats], ...]}
POST /embed_image  {"image_b64", "regions"} -> {"embeddings": [[...], ...]}
POST /embed_images {"images_b64"} -> {"embeddings": [[...] | null, ...]}

Regions are normalized (x1, y1, x2, y2) fractions of the image, matching
Keystone's local crop semantics. All vectors are L2-normalized.
"""

from __future__ import annotations

import base64
import io
import math
import os
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = os.environ.get("CLIP_MODEL_ID", "openai/clip-vit-large-patch14")
DEVICE = os.environ.get("CLIP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
DIM = 768

app = FastAPI(title="Keystone CLIP embedding server", version="1.0.0")
_model: CLIPModel | None = None
_processor: CLIPProcessor | None = None


def _load() -> tuple[CLIPModel, CLIPProcessor]:
    global _model, _processor
    if _model is None:
        _model = CLIPModel.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE).eval()
        _processor = CLIPProcessor.from_pretrained(MODEL_ID)
    assert _processor is not None
    return _model, _processor


def _features(out: Any) -> torch.Tensor:
    """Normalize transformers 4.x (tensor) and 5.x (BaseModelOutputWithPooling) returns."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("text_embeds", "image_embeds", "pooler_output"):
        value = getattr(out, attr, None)
        if value is not None:
            return value
    raise ValueError(f"unexpected feature output type: {type(out)!r}")


def _normalize(vec: torch.Tensor) -> list[float]:
    vec = vec.detach().float().cpu().flatten()
    norm = float(torch.linalg.vector_norm(vec))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("degenerate embedding")
    out = (vec / norm).tolist()
    if len(out) != DIM:
        raise ValueError(f"expected {DIM}-dim vector, got {len(out)}")
    return out


def _decode(data_b64: str) -> Image.Image:
    raw = base64.b64decode(data_b64)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img.convert("RGB")


def _crop(img: Image.Image, region: list[float]) -> Image.Image:
    w, h = img.size
    x1, y1, x2, y2 = region
    left = max(0, min(w - 1, int(x1 * w)))
    top = max(0, min(h - 1, int(y1 * h)))
    right = max(left + 1, min(w, round(x2 * w)))
    bottom = max(top + 1, min(h, round(y2 * h)))
    return img.crop((left, top, right, bottom))


class TextIn(BaseModel):
    text: str


class TextsIn(BaseModel):
    texts: list[str]


class ImageIn(BaseModel):
    image_b64: str
    regions: list[list[float]] | None = None


class ImagesIn(BaseModel):
    images_b64: list[str]


@app.get("/health")
def health() -> dict[str, Any]:
    model, _ = _load()
    return {"ok": True, "model": MODEL_ID, "device": DEVICE, "dim": DIM,
            "dtype": str(model.dtype)}


@app.post("/embed_text")
def embed_text(body: TextIn) -> dict[str, Any]:
    model, proc = _load()
    inputs = proc(text=[body.text], return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        feats = _features(model.get_text_features(**inputs))
    return {"embedding": _normalize(feats[0])}


@app.post("/embed_texts")
def embed_texts(body: TextsIn) -> dict[str, Any]:
    if not body.texts:
        return {"embeddings": []}
    model, proc = _load()
    inputs = proc(text=body.texts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        feats = _features(model.get_text_features(**inputs))
    return {"embeddings": [_normalize(row) for row in feats]}


@app.post("/embed_image")
def embed_image(body: ImageIn) -> dict[str, Any]:
    model, proc = _load()
    try:
        img = _decode(body.image_b64)
    except Exception as exc:  # noqa: BLE001 - report decode failure to caller
        raise HTTPException(status_code=400, detail=f"image decode failed: {exc}") from exc
    regions = body.regions or [[0.0, 0.0, 1.0, 1.0]]
    crops = [_crop(img, r) for r in regions]
    inputs = proc(images=crops, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        feats = _features(model.get_image_features(**inputs))
    return {"embeddings": [_normalize(row) for row in feats]}


@app.post("/embed_images")
def embed_images(body: ImagesIn) -> dict[str, Any]:
    if not body.images_b64:
        return {"embeddings": []}
    model, proc = _load()
    images: list[Image.Image | None] = []
    for data in body.images_b64:
        try:
            images.append(_decode(data))
        except Exception:  # noqa: BLE001 - undecodable images map to null
            images.append(None)
    valid = [img for img in images if img is not None]
    vectors: list[list[float] | None] = [None] * len(images)
    if valid:
        inputs = proc(images=valid, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            feats = _features(model.get_image_features(**inputs))
        slot = 0
        for idx, img in enumerate(images):
            if img is not None:
                vectors[idx] = _normalize(feats[slot])
                slot += 1
    return {"embeddings": vectors}
