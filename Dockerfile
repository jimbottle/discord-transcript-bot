# The bot and the dashboard in one image (discord-transcript-bot-ir0).
#
# Linux only runs the faster-whisper CPU backend: MLX-Whisper needs Metal, so
# on a Mac the host install (`make start`) transcribes much faster than this
# container. See README "Docker".
FROM python:3.10-slim-bookworm

# uv installs uv.lock's packages below. Pinned, like the base image.
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

# ffmpeg + libopus for voice, git for the Pycord commit uv.lock pins,
# procps/lsof for the dashboard's "is a bot already running" check.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libopus0 git procps lsof \
    && rm -rf /var/lib/apt/lists/*

# The weights volume is written by the (non-root) compose user.
RUN mkdir -p /models && chmod 1777 /models

WORKDIR /app
# The packages CI tests: uv.lock exactly, without the dev group
# (discord-transcript-bot-owi). Only the two files uv reads are copied first,
# so a code change reuses this layer. The image's own Python, never one uv
# downloads (.python-version says 3.12; the bot runs the requires-python
# floor). torch comes from the CPU index pyproject.toml names, so no CUDA.
COPY pyproject.toml uv.lock ./
RUN UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never \
    uv sync --frozen --no-dev --no-install-project --no-cache \
        --python /usr/local/bin/python3
# `python` (the CMD, compose's `python main.py`, and the bot the dashboard
# starts with sys.executable) is the synced environment's.
ENV PATH="/opt/venv/bin:$PATH"

COPY . .

# DASHBOARD_HOST is deliberately NOT set here: the dashboard has no login,
# so the image binds the container's loopback and a bare `docker run -p`
# reaches nothing. compose.yaml opts in to 0.0.0.0 and publishes the port on
# the host's loopback only.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    HF_HOME=/models \
    ASR_BACKEND=faster-whisper

EXPOSE 5001
# The dashboard; its Start button launches main.py in this container.
# `docker compose run --rm volo python main.py` runs the bot on its own.
CMD ["python", "web/app.py"]
