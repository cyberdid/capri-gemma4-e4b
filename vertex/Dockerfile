# Capri Gemma 4 E4B Vertex AI Custom Job Container (Spot A100 40GB)
# Official PyTorch/CUDA runtime image pinned to exact Colab/local ML package versions
# from train/stage_c_driver.py (PINNED_TORCH_VERSION + PINNED_COLAB_PACKAGES)
# and pinned HF snapshot revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c.
#
# Build (Cloud Build, recommended — no local GPU/large upload required):
#   gcloud builds submit --project=gen-lang-client-0673870453 \
#     --config=vertex/cloudbuild.yaml --substitutions=_IMAGE_TAG=<git_sha> .
#
# Build (local Docker):
#   docker build -f vertex/Dockerfile -t us-central1-docker.pkg.dev/gen-lang-client-0673870453/capri/capri-trainer:<git_sha> .

# Verified official Docker Hub manifest digest for torch==2.14.1+cu126 (linux/amd64):
# - pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56
ARG BASE_IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56
ARG EXPECTED_TORCH_BUILD="2.14.1+cu126"
ARG EXPECTED_CUDA_VERSION="12.6"
FROM ${BASE_IMAGE}
ARG EXPECTED_TORCH_BUILD
ARG EXPECTED_CUDA_VERSION

LABEL project="capri"
LABEL org.opencontainers.image.title="capri-gemma4-e4b-vertex-trainer"
LABEL org.opencontainers.image.description="Pinned QLoRA SFT & Autoresearch container for Capri Gemma 4 E4B on Vertex AI Spot A100"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_MODEL_ID="google/gemma-4-E4B-it" \
    HF_MODEL_REVISION="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c" \
    CAPRI_REPO_DIR="/workspace/capri-gemma4-e4b" \
    PYTHONPATH="/workspace/capri-gemma4-e4b:/workspace/capri-gemma4-e4b/src" \
    EXPECTED_PYTHON_EXECUTABLE="/opt/capri-venv/bin/python"

# System dependencies + Google Cloud CLI (`gcloud storage`) + build tools for optional llama.cpp GGUF export.
# After apt installs google-cloud-cli, verify /usr/bin/python3 still imports base image torch and create
# an explicit venv (/opt/capri-venv) with --system-site-packages to satisfy PEP 668 cleanly without bypassing managed-environment checks.
RUN apt-get update && apt-get install -y --no-install-recommends \
      apt-transport-https \
      build-essential \
      ca-certificates \
      cmake \
      curl \
      git \
      gnupg \
      procps \
      python3-venv \
      zstd \
    && curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
         | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" \
         > /etc/apt/sources.list.d/google-cloud-sdk.list \
    && apt-get update && apt-get install -y --no-install-recommends google-cloud-cli \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL "https://github.com/ollama/ollama/releases/download/v0.33.3/ollama-linux-amd64.tar.zst" -o /tmp/ollama-linux-amd64.tar.zst \
    && echo "c13cea8f3389db4145f8a6cb88d1747242a48639d7c13e3bda7c1ebdc6eebb2f  /tmp/ollama-linux-amd64.tar.zst" | sha256sum -c - \
    && tar --zstd -xf /tmp/ollama-linux-amd64.tar.zst -C /usr/local \
    && rm -f /tmp/ollama-linux-amd64.tar.zst \
    && /usr/local/bin/ollama --version \
    && /usr/bin/python3 -c "import sys, torch; print('base_python:', sys.executable, 'torch:', torch.__version__, 'cuda:', torch.version.cuda)" \
    && /usr/bin/python3 -m venv --system-site-packages /opt/capri-venv

ENV PATH="/opt/capri-venv/bin:${PATH}"

# Exact pinned ML stack matching train/stage_c_driver.py (PINNED_COLAB_PACKAGES)
# Torch 2.14.1 is supplied via --system-site-packages from the official PyTorch/CUDA base image above.
RUN /opt/capri-venv/bin/python -m pip install --no-cache-dir \
      "transformers==5.19.0" \
      "huggingface-hub==2.5.0" \
      "peft==0.22.0" \
      "trl==1.19.0" \
      "accelerate==1.16.0" \
      "datasets==5.2.0" \
      "tokenizers==0.23.3" \
      "safetensors==0.8.0" \
      "sentencepiece==0.2.3" \
      "bitsandbytes==0.50.2" \
      "pyyaml==6.0.4" \
      "packaging==26.4" \
      "httpx==0.29.0"

# Verify pip dependency graph consistency + exact torch CUDA build string + pinned packages (no heredoc for Docker 20.10 / Cloud Build compatibility).
# Allowlist ONLY the single unused PyTorch base-image system-site-packages conflict (`spin 0.18` vs pinned `click 8.5.1`); any other conflict fails the build.
COPY vertex/verify_image.py /tmp/verify_image.py
RUN set +e; \
    /opt/capri-venv/bin/python -m pip check --disable-pip-version-check > /tmp/pip_check.out 2> /tmp/pip_check.err; \
    PIP_CHECK_RC=$?; \
    set -e; \
    /opt/capri-venv/bin/python /tmp/verify_image.py --pip-check-stdout /tmp/pip_check.out --pip-check-stderr /tmp/pip_check.err --pip-check-rc "${PIP_CHECK_RC}"; \
    rm -f /tmp/verify_image.py /tmp/pip_check.out /tmp/pip_check.err

ARG SOURCE_GIT_SHA=""
ENV CAPRI_SOURCE_GIT_SHA="${SOURCE_GIT_SHA}"

WORKDIR /workspace/capri-gemma4-e4b
COPY . /workspace/capri-gemma4-e4b

# Stamp exact source commit SHA into image code_manifest.json when provided and verify all tracked file hashes
RUN if [ -n "${SOURCE_GIT_SHA}" ]; then /opt/capri-venv/bin/python -m ar.build_code_manifest --manifest-out /workspace/capri-gemma4-e4b/ar/code_manifest.json --repo-root /workspace/capri-gemma4-e4b --stamp-git-commit "${SOURCE_GIT_SHA}"; fi \
    && /opt/capri-venv/bin/python -c "from pathlib import Path; from ar.build_code_manifest import verify_code_manifest; print(verify_code_manifest(Path('/workspace/capri-gemma4-e4b')))"

ENTRYPOINT ["/opt/capri-venv/bin/python", "-m", "vertex.entrypoint"]
