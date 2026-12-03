# UNVERIFIED on the build machine: Docker was not installed where this was written.
# Build:  docker build -t healthcare-rag .
# Run:    docker run --rm -p 8501:8501 -v rag_logs:/app/logs -v rag_index:/app/data/index healthcare-rag
# No secrets belong in this image: the OpenRouter key is typed into the Streamlit sidebar at runtime.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf

RUN useradd --create-home --uid 10001 app
WORKDIR /app

COPY requirements.txt .
# CPU-only torch (the default wheel pulls multi-GB CUDA libraries)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt

# Pre-download the local models at build time so the container starts offline-capable
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY . .
RUN mkdir -p logs data/index && chown -R app:app /app /opt/hf
USER app

EXPOSE 8501
VOLUME ["/app/logs", "/app/data/index"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).read()==b'ok' else 1)"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
