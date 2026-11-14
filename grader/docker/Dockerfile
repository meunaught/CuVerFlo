# Two images from one file. Build from the release root (the directory holding grader/, benchmark/
# and proof-base/):
#
#   docker build -f grader/docker/Dockerfile --target cpu -t bench-cpu .
#   docker build -f grader/docker/Dockerfile --target gpu -t bench-gpu .
#
#   docker run --rm bench-cpu ./bench check
#   docker run --rm --gpus all bench-gpu ./bench run-controls
#
# The gpu image needs an NVIDIA driver that supports CUDA 13.0 on the host and the NVIDIA Container
# Toolkit; PyTorch's wheels bring their own CUDA runtime, so no CUDA toolkit is installed here. The
# managed-memory allocator used by stages 7 and 8 (KernelBench's workloads) needs 48 GiB of available host memory
# (kbv.toml [validation]).
#
# The image is linux/amd64: the pinned Verus release has no Linux arm64 build. On an arm64 host
# Docker runs it under emulation, which is slower.
#
# Every version is pinned: the base image by digest, Python packages exactly, and the tools by the
# checksums in kbv.toml (fetched by `bench setup`, which verifies them).

FROM --platform=linux/amd64 ubuntu:24.04@sha256:fe81560990fae86dc4743202b2cb4d3df98d0bcf949173cecef15ce1127ef852 AS cpu
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates curl git python3.12 python3.12-venv xz-utils \
 && rm -rf /var/lib/apt/lists/*
# Rust: rustup only; `bench setup` installs the exact toolchain the pinned Verus release names.
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:/opt/venv/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none --no-modify-path
RUN python3.12 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir numpy==2.5.4 pytest==9.2.0
ENV KBV_TOOLS=/opt/kbv-tools KBV_PYTHON=/opt/venv/bin/python
COPY benchmark /release/benchmark
COPY proof-base /release/proof-base
COPY grader /release/grader
WORKDIR /release/grader
RUN ./bench setup && chmod -R a+rX /opt/rustup /opt/cargo /opt/kbv-tools

FROM cpu AS gpu
RUN /opt/venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0+cu130 \
 && /opt/venv/bin/pip install --no-cache-dir python-dotenv==1.2.4 tqdm==4.70.1 openai==3.46.0 litellm==1.108.1
RUN ./bench setup --gpu
