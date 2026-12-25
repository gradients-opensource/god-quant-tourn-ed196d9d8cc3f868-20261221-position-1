FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime@sha256:eee11b3b3872a8c838e35ef48f08b2d5def2080902c7f666831310ca1a0ef2be

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libc6-dev python3.12-venv && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-deps --require-hashes -r /app/requirements.txt

COPY requirements-fa3.txt /app/requirements-fa3.txt
RUN pip install --no-deps --require-hashes -r /app/requirements-fa3.txt

COPY requirements-gen.txt /app/requirements-gen.txt
RUN python3 -m venv /opt/ev && /opt/ev/bin/pip install --no-cache-dir --require-hashes -r /app/requirements-gen.txt

COPY --from=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime@sha256:417bd75df6365104c283ea4c1651fb3530d9eb5a4c2fafa51943cff2a94e6385 /opt/conda /opt/conda
COPY requirements-peras.txt /app/requirements-peras.txt
RUN /opt/conda/bin/python -m pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements-peras.txt \
    && /opt/conda/bin/python -c "import torch, transformers, numpy; assert torch.__version__ == '2.8.0+cu128', torch.__version__; assert transformers.__version__ == '5.17.0'; assert numpy.__version__ == '2.1.3'"

COPY quantkit /app/quantkit
COPY quantkit_p45 /app/quantkit_p45
COPY quantkit_c72 /app/quantkit_c72
COPY quantkit_r3 /app/quantkit_r3
COPY peras /app/peras
COPY peras14 /app/peras14
COPY decoder /app/decoder

ENTRYPOINT ["python3", "-m", "quantkit.cli"]
