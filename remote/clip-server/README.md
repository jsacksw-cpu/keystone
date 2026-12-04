# Keystone remote CLIP embedding server

Serves CLIP ViT-L/14 embeddings over HTTP so Keystone can run Find Anything
image search on a GPU host instead of the AI Key box's CPU.

The model is `openai/clip-vit-large-patch14` — the PyTorch twin of
`Xenova/clip-vit-large-patch14` that Keystone uses locally — so the 768-dim
vectors are interchangeable with the local ONNX path.

## Run

```bash
docker run -d --name keystone-clip \
  --gpus all --restart unless-stopped \
  -p 8092:8092 \
  -v /path/to/server.py:/app/server.py:ro \
  -e CLIP_MODEL_ID=openai/clip-vit-large-patch14 \
  --entrypoint python3 \
  vllm/vllm-openai:v0.34.0 \
  -m uvicorn server:app --host 0.0.0.0 --port 8092
```

First start downloads ~1.7 GB of weights into the container's HF cache. Mount a
volume at `/root/.cache/huggingface` to keep them across restarts.

## Endpoints

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | — | `{ok, model, device, dim, dtype}` |
| POST | `/embed_text` | `{"text": "..."}` | `{"embedding": [768]}` |
| POST | `/embed_texts` | `{"texts": ["...", ...]}` | `{"embeddings": [[768], ...]}` |
| POST | `/embed_image` | `{"image_b64": "...", "regions": [[x1,y1,x2,y2], ...]}` | `{"embeddings": [[768], ...]}` |
| POST | `/embed_images` | `{"images_b64": ["...", ...]}` | `{"embeddings": [[768] or null, ...]}` |

Regions are normalized fractions of the image (same semantics as Keystone's
local crop path). All vectors are L2-normalized.

## Keystone config

```yaml
embeddings:
  enabled: true
  backend: remote
  remote_base_url: http://<gpu-host>:8092
  remote_api_key: ""          # optional bearer token
  remote_timeout_seconds: 30
  retroactive_processing: true
```

Keep `embeddings.enabled: true` — Find Anything needs it. The local CLIP ONNX
weights are no longer downloaded when `backend: remote`.

## Verify

```bash
curl -s http://<gpu-host>:8092/health
curl -s -X POST http://<gpu-host>:8092/embed_text \
  -H 'Content-Type: application/json' -d '{"text":"a red car"}' | head -c 200
```
