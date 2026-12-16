FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2

# tini = proper signal forwarding (graceful shutdown on `docker stop`) + zombie reaping
RUN apt-get update && apt-get install -y --no-install-recommends tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

# CPU-only PyTorch keeps the image small. For an NVIDIA GPU build with:
#   docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX_URL} "torch>=2.3" \
    && pip install -r requirements.txt

COPY . .
RUN mkdir -p models data/replay data/pgn logs

ENTRYPOINT ["tini", "--", "python", "main.py"]
CMD ["bot"]
