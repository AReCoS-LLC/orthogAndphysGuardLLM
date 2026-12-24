# Multi-stage air-gapped production image for Orthog-PhysGuard (C++17 + Python REST API)
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt pyproject.toml README.md LICENSE ./
COPY cpp ./cpp
COPY python ./python

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPG_BUILD_TESTS=OFF -DOPG_BUILD_CLI=ON \
    && cmake --build build --config Release

FROM python:3.12-slim

WORKDIR /app
COPY --from=builder /src /app

RUN pip install --no-cache-dir numpy && pip install --no-cache-dir --no-deps -e .

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)"

ENTRYPOINT ["python", "-m", "orthog_physguard", "serve", "--host", "0.0.0.0", "--port", "8080"]
