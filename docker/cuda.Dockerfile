# EMA Lightning OpenAI-compatible speech server, NVIDIA GPU image (linux/amd64).
# Build from the repository root: docker build -f docker/cuda.Dockerfile -t ema-lightning-server:cuda .
# Run with: docker run --gpus all -p 8000:8000 ema-lightning-server:cuda
#
# The base flavor holds only the CUDA runtime; the PyTorch wheels bring their own CUDA libraries.
# cu129 is the newest CUDA 12 build of PyTorch with kernels for Blackwell GPUs. The base image asks the NVIDIA
# Container Toolkit for a CUDA 12.9 driver, which would turn away GeForce cards on older drivers; the wheels run
# on any CUDA 12 driver (525 or newer) under minor version compatibility, so the check asks for CUDA 12.0.
FROM nvidia/cuda:12.9.1-base-ubuntu24.04

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu129

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/opt/ema/hf \
    PATH=/opt/venv/bin:$PATH \
    NVIDIA_REQUIRE_CUDA="cuda>=12.0"

# lightning() compiles every stage with torch.compile, and Triton builds a small C launcher for each kernel
# at startup, so it needs gcc and the Python headers. Without them EMA warns and records CUDA graphs without
# compiling, which is slower. They add about 200 MB to an image of about 8 GB, so they are included.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv python3-dev gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && (userdel --remove ubuntu 2>/dev/null || true) \
    && useradd --create-home --uid 1000 --shell /usr/sbin/nologin ema

# hadolint ignore=DL3013
RUN pip install torch --index-url "${TORCH_INDEX}"

# The package's dependencies and the server extras, read from pyproject.toml, so a source change does not
# reinstall them.
COPY pyproject.toml /tmp/pyproject.toml
# hadolint ignore=DL3013
RUN python -c "import tomllib; p = tomllib.load(open('/tmp/pyproject.toml', 'rb'))['project']; \
x = p.get('optional-dependencies', {}); \
print('\n'.join(p['dependencies'] + x.get('server', []) + x.get('codecs', [])))" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt /tmp/pyproject.toml

COPY pyproject.toml README.md LICENSE /tmp/ema/
COPY src /tmp/ema/src
RUN pip install --no-deps /tmp/ema && rm -rf /tmp/ema

# The weights (about 34 MB) are part of the image, so the server starts without a network. Loading the model
# once downloads exactly the files it needs.
RUN python -c "from ema_lightning import EMA; EMA('cpu')"

# The measured batch size is cached in ~/.cache/ema_lightning; mount a volume there to keep it, or the
# server measures it again on every start.
USER 1000
WORKDIR /home/ema
RUN mkdir -p /home/ema/.cache/ema_lightning

ENV HF_HUB_OFFLINE=1 \
    EMA_HOST=0.0.0.0 \
    EMA_PORT=8000

EXPOSE 8000

# Warmup takes a minute or more on a CPU and a few minutes on a GPU, which compiles first. The long start
# period costs nothing: the first success ends it.
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --start-interval=5s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('EMA_PORT', '8000') + '/ready', timeout=4)"]

CMD ["ema-server"]
