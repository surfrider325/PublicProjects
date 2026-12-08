FROM python:3.12-slim

LABEL org.opencontainers.image.source="https://github.com/surfrider325/PublicProjects" \
      org.opencontainers.image.description="Massive minute-bar collector for Postgres/TimescaleDB"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY schema.sql collector.py feeds.py universe.py ./
COPY universe/ universe/

RUN useradd --create-home --uid 1000 app
USER app

CMD ["python", "collector.py", "run"]
