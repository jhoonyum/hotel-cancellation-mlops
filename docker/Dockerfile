# Image for the prediction API (src/serving/app.py).
#
# Build from the repo root (the build context is the repo, filtered by .dockerignore):
#     docker build -f docker/Dockerfile -t hotel-cancellation-api .
# or let docker-compose.yml build and start it next to the MLflow server.
#
# The model is not inside the image. At startup the API loads the registry's champion from
# MLFLOW_TRACKING_URI, so a new champion needs a container restart, not a new image.

# Same Python as the development environment (.python-version, CI).
FROM python:3.12.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first: this slow layer is rebuilt only when requirements.txt changes,
# so editing code under src/ rebuilds the image in seconds.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/

# Run as an unprivileged user, not root.
RUN useradd --create-home --uid 10001 app
RUN mkdir -p /app/logs && chown app /app/logs
USER app

EXPOSE 8000
# 0.0.0.0: accept connections from outside the container (127.0.0.1 would mean only itself).
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
