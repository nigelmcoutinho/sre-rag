FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so runtime needs no HuggingFace access
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ENV EMBED_MODEL=${EMBED_MODEL} \
    HF_HOME=/app/.hf \
    ANONYMIZED_TELEMETRY=False
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBED_MODEL'])"
ENV HF_HUB_OFFLINE=1

COPY *.py ./
VOLUME ["/app/data"]
ENTRYPOINT ["python"]
CMD ["ask.py"]
