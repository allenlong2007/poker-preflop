# syntax=docker/dockerfile:1.7
# Chipzen 6-max bot (multiway strategy only). Builder compiles every strategy module to a .so with Cython and
# builds the eval7 wheel; the runtime stage ships only the .so files, the wheel and profiles.json (no .py source).
# Build on Apple Silicon with: docker build --platform linux/amd64 -t sixmax:v1 .
FROM python:3.12-slim AS builder
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "cython==3.0.*" "setuptools>=68"
COPY requirements.txt .
RUN pip wheel --no-cache-dir -w /wheels -r requirements.txt
COPY bot.py .
COPY multiway/ multiway/
RUN cythonize -i bot.py multiway/strategy.py multiway/hands.py multiway/evaluator.py && rm bot.py multiway/strategy.py multiway/hands.py multiway/evaluator.py \
    && find . -name "*.c" -delete

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /bot
COPY --from=builder /wheels /wheels
RUN pip install --no-index --find-links=/wheels chipzen-bot && rm -rf /wheels
COPY --from=builder /build/*.so /bot/
COPY --from=builder /build/multiway/ /bot/multiway/
COPY profiles.json /bot/profiles.json
RUN groupadd --system --gid 10001 bot && useradd --system --uid 10001 --gid bot --home-dir /bot \
    --shell /usr/sbin/nologin bot && chown -R bot:bot /bot
USER 10001
ENTRYPOINT ["python", "-c", "from bot import main; main()"]
