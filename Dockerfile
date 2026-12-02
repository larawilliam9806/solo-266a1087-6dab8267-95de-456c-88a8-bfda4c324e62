FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JOINLOG_DATA_DIR=/data \
    PORT=8000

WORKDIR /srv/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY joinlog.py app.py ./
COPY templates ./templates

RUN mkdir -p /data/runs /data/results \
    && useradd --system --uid 10001 --home /data appuser \
    && chown -R appuser /data

USER appuser

EXPOSE 8000
VOLUME ["/data"]

CMD ["python", "app.py"]
