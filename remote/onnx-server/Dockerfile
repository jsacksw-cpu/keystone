FROM python:3.12-slim

RUN pip install --no-cache-dir \
    onnxruntime-gpu==1.32.0 \
    fastapi==0.115.6 \
    uvicorn==0.34.0 \
    numpy

COPY server.py /app/server.py
WORKDIR /app
EXPOSE 8093

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8093"]
