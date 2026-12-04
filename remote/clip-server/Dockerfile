FROM vllm/vllm-openai:v0.34.0

WORKDIR /app
COPY server.py /app/server.py

ENV CLIP_MODEL_ID=openai/clip-vit-large-patch14
EXPOSE 8092

ENTRYPOINT ["python3", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8092"]
