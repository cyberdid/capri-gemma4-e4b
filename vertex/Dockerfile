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

# Verified official Docker Hub tags for torch==2.14.1 (linux/amd64):
# - pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime (default: widest Vertex AI A100 host-driver compat)
# - pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime (optional override via --build-arg BASE_IMAGE=...)
ARG BASE_IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
FROM ${BASE_IMAGE}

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
    PYTHONPATH="/workspace/capri-gemma4-e4b:/workspace/capri-gemma4-e4b/src"

# System dependencies + Google Cloud CLI (`gcloud storage`) + build tools for optional llama.cpp GGUF export
RUN apt-get update && apt-get install -y --no-install-recommends \
      apt-transport-https \
      build-essential \
      ca-certificates \
      cmake \
      curl \
      git \
      gnupg \
      procps \
    && curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
         | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" \
         > /etc/apt/sources.list.d/google-cloud-sdk.list \
    && apt-get update && apt-get install -y --no-install-recommends google-cloud-cli \
    && rm -rf /var/lib/apt/lists/*

# Exact pinned ML stack matching train/stage_c_driver.py (PINNED_COLAB_PACKAGES)
# Torch 2.14.1 is supplied by the official PyTorch/CUDA base image above.
RUN python3 -m pip install --no-cache-dir \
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
      "packaging==26.4"

# Verify torch + exact pinned package versions at image build time (fail-closed)
RUN python3 - <<'PY'
import importlib.metadata as md
import torch

assert torch.__version__.startswith("2.14.1"), f"Unexpected torch version: {torch.__version__}"
expected = {
    "transformers": "5.19.0",
    "huggingface-hub": "2.5.0",
    "peft": "0.22.0",
    "trl": "1.19.0",
    "accelerate": "1.16.0",
    "datasets": "5.2.0",
    "tokenizers": "0.23.3",
    "safetensors": "0.8.0",
    "sentencepiece": "0.2.3",
    "bitsandbytes": "0.50.2",
    "pyyaml": "6.0.4",
    "packaging": "26.4",
}
for pkg, exp_ver in expected.items():
    got = md.version(pkg)
    assert got == exp_ver, f"Pinned package mismatch for {pkg}: expected {exp_ver}, got {got}"
print("[DOCKER_BUILD_OK] All pinned ML packages verified:", len(expected))
PY

WORKDIR /workspace/capri-gemma4-e4b
COPY . /workspace/capri-gemma4-e4b

# Verify immutable code manifest inside built image
RUN python3 -c "from pathlib import Path; from ar.build_code_manifest import verify_code_manifest; print(verify_code_manifest(Path('/workspace/capri-gemma4-e4b')))"

ENTRYPOINT ["python3", "-m", "vertex.entrypoint"]
