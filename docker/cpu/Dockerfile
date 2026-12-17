FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive

# Системные зависимости + стандартный Python 3.10 из репозитория Ubuntu 22.04
RUN apt-get -y update && apt-get -y install --no-install-recommends \
    ca-certificates \
    software-properties-common \
    libgl1-mesa-dev \
    libgl1-mesa-glx \
    libglew-dev \
    libosmesa6-dev \
    wget \
    libssl-dev \
    curl \
    git \
    x11-apps \
    swig \
    patchelf \
    unzip \
    python3 \
    python3-dev \
    python3-venv \
    python3-distutils \
    python3-tk \
    python3-pip \
    htop \
    vim \
    ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Обновление pip и базовых инструментов
RUN pip3 install --no-cache-dir -U pip distlib setuptools wheel ipython jupyter

# PyTorch 2.0.0 для CPU
RUN pip3 install --no-cache-dir torch==2.0.0 torchvision==0.15.1 torchaudio==2.0.1 --extra-index-url https://pytorch.org

WORKDIR /workspace
COPY src/ src/
COPY pyproject.toml .

RUN pip3 install --no-cache-dir -e .[dev]

CMD ["bash"]
