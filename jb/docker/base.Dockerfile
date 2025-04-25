# Base image for launching the ray cluster and running the trainer

FROM whatcanyousee/verl:vemlp-th2.4.0-cu124-vllm0.6.3-ray2.10-te2.0-megatron0.11.0-v0.0.6
ENV TZ=Europe/Amsterdam
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies for Python build
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    software-properties-common \
    curl \
    zip \
    build-essential \
    libx11-6 \
    openjdk-17-jdk \
    libffi-dev \
    libssl-dev \
    zlib1g-dev \
    libbz2-dev \
    libreadline-dev \
    libsqlite3-dev \
    wget \
    llvm \
    libncurses5-dev \
    libncursesw5-dev \
    xz-utils \
    tk-dev \
    libffi-dev \
    liblzma-dev \
    git \
    kmod \
    net-tools \
    kotlin \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install Python 3.12.8 from source
RUN wget https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tgz \
    && tar xzvf Python-3.12.8.tgz \
    && cd Python-3.12.8 \
    && ./configure \
    && make \
    && make install

# Ensure Python 3.12 is the default
ENV PATH="/usr/local/bin:${PATH}"
RUN ln -sf /usr/local/bin/python3 /usr/local/bin/python
RUN ln -sf /usr/local/bin/pip3 /usr/local/bin/pip

# Create non-root user with bash
RUN useradd -m -u 1000 -s /bin/bash user

# Give ownership of user files to 'user'
RUN chown -R user:user /home/user

# (Optional) Update PATH for pyenv if used
RUN whoami
RUN which python3
RUN python3 --version
RUN python3 -m ensurepip --upgrade

# Install Poetry
ENV POETRY_VIRTUALENVS_CREATE=false
ENV POETRY_PYTHON_PATH=/usr/local/bin/python3
RUN pip3 install poetry

# Verify Python version
RUN python3 --version

# Copy project files
COPY pyproject.toml /home/user/

WORKDIR /home/user

# Verify which Python Poetry is using
RUN poetry about
RUN poetry install --only main --no-root
# Install flash-attn with build isolation disabled to ensure torch is available during build
RUN pip install flash-attn liger-kernel --no-build-isolation

# Fix permissions on the mxeval package directory
RUN chown -R 1000:1000 /usr/local/lib/python3.12/site-packages/

# Switch to non-root user
USER user

# # Verify installations
RUN echo "Verifying Kotlin:" && kotlinc -version
RUN echo "Verifying Python:" && python3 --version
RUN echo "Verifying pip:" && pip3 --version
RUN echo "Verifying virtualenv:" && virtualenv --version
RUN echo "Verifying ray:" && ray --version

# Verify some packages
RUN echo "Verifying torch:" && poetry run python -c "import torch"
RUN echo "Verifying vllm:" && poetry run python -c "import vllm"
RUN echo "Verifying flash-attn:" && poetry run python -c "import flash_attn"
RUN echo "Verifying mxeval:" && poetry run python -c "import mxeval"
