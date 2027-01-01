# Multi-target Dockerfile for Moebix (External LoopMoE Inference Engine)
# Targets:
#   - cpu  : Lightweight Linux x86_64/arm64 CPU container (default)
#   - cuda : NVIDIA CUDA GPU-accelerated container (run with `--gpus all`)

# =============================================================================
# CPU Build & Runtime Stage
# =============================================================================
FROM ubuntu:24.04 AS cpu-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_OPENMP=OFF \
    && cmake --build build --parallel \
    && ./build/ext_loop_moe_engine --help > /dev/null

FROM ubuntu:24.04 AS cpu

LABEL org.opencontainers.image.title="Moebix" \
      org.opencontainers.image.description="Zero-Python C++20/CUDA External LoopMoE Inference Engine for Frozen Sparse MoE & Hybrid SSM-MoE GGUFs" \
      org.opencontainers.image.source="https://github.com/rishaprajchaudhary/Moebix" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cpu-builder /src/build/ext_loop_moe_engine /usr/local/bin/ext_loop_moe_engine
RUN ln -s /usr/local/bin/ext_loop_moe_engine /usr/local/bin/moebix

WORKDIR /models
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/ext_loop_moe_engine"]
CMD ["--help"]

# =============================================================================
# NVIDIA CUDA Build & Runtime Stage
# =============================================================================
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS cuda-builder

ENV DEBIAN_FRONTEND=noninteractive
ARG CUDA_ARCHITECTURES="75;80;86;89;90"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake -B build-cuda -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_OPENMP=OFF \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_F16=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
    && cmake --build build-cuda --parallel

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS cuda

LABEL org.opencontainers.image.title="Moebix (CUDA)" \
      org.opencontainers.image.description="CUDA-accelerated External LoopMoE Inference Engine for Frozen Sparse MoE & Hybrid SSM-MoE GGUFs" \
      org.opencontainers.image.source="https://github.com/rishaprajchaudhary/Moebix" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update && apt-get install -y --no-install-recommends \
        libstdc++6 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=cuda-builder /src/build-cuda/ext_loop_moe_engine /usr/local/bin/ext_loop_moe_engine
RUN ln -s /usr/local/bin/ext_loop_moe_engine /usr/local/bin/moebix

WORKDIR /models
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/ext_loop_moe_engine"]
CMD ["--help"]
