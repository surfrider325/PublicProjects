FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/surfrider325/PublicProjects" \
      org.opencontainers.image.description="Volatility Expansion Scanner (Streamlit)"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1: OpenMP runtime LightGBM needs; curl: container healthcheck
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY .streamlit/ .streamlit/
COPY universe/ universe/
COPY models/vol5_lgbm.txt models/vol5_meta.json models/
COPY vol_features.py vol_data.py vol_scanner_app.py ./

RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data
USER app

ENV DATA_DIR=/data MODEL_DIR=/app/models UNIVERSE_FILE=/app/universe/sp500.txt
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD curl -fs http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "vol_scanner_app.py"]
