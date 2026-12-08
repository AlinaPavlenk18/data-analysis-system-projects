FROM python:3.11-slim

WORKDIR /app

# LightGBM requires the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-extra.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-extra.txt

COPY api ./api
COPY scripts ./scripts

# The dataset and the models are mounted as volumes (see docker-compose.yml).
ENV DATA_DIR=/app/data/favorita \
    MODEL_DIR=/app/models

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
