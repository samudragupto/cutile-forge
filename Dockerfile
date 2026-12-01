FROM nvidia/cuda:13.2.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    CUTILE_ARCH=sm_120

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv curl && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --create-home --shell /bin/bash cutile

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY cutile_forge /app/cutile_forge

RUN python3 -m pip install --no-cache-dir --break-system-packages ".[cuda,serve]" && \
    chown -R cutile:cutile /app

USER cutile
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -sf http://127.0.0.1:8000/ready || exit 1

ENTRYPOINT ["cutile-forge", "serve"]
CMD ["--model", "/models/mistral_7b_4bit", "--host", "0.0.0.0", "--port", "8000", "--target", "sm_120", "--native-runtime", "--log-json"]
