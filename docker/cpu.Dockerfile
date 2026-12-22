# EMA Lightning OpenAI-compatible speech server, CPU image (linux/amd64). linux/arm64 waits for aarch64 wheels of
# normalizer-tr, which has none on PyPI yet.
# Build from the repository root: docker build -f docker/cpu.Dockerfile -t ema-lightning-server:cpu .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/opt/ema/hf

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin ema

# PyTorch from the CPU index: the default index would pull about 1.5 GB of NVIDIA libraries.
# hadolint ignore=DL3013,DL3059
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# The package's dependencies and the server extras, read from pyproject.toml, so a source change does not
# reinstall them.
COPY pyproject.toml /tmp/pyproject.toml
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

# The measured batch size is cached in ~/.cache/ema_lightning; mount a volume there to keep it.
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
