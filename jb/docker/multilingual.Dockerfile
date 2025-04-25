# Multilingual image for running the cluster with compilers for several languages needed for mxeval evaluation
# This is used only when the mxeval evaluation is needed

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

# Copy language setup scripts
COPY setup_languages/setup_*.sh /home/user/setup_languages/
RUN chmod +x /home/user/setup_languages/setup_*.sh

# Install languages one by one for better caching
# Each RUN command creates a new layer that can be cached
RUN /home/user/setup_languages/setup_ruby.sh || true
RUN /home/user/setup_languages/setup_php.sh || true
RUN /home/user/setup_languages/setup_nodejs.sh || true
RUN /home/user/setup_languages/setup_go.sh || true
RUN /home/user/setup_languages/setup_swift.sh || true
RUN /home/user/setup_languages/setup_scala.sh || true
RUN /home/user/setup_languages/setup_dotnet.sh || true
RUN /home/user/setup_languages/setup_perl.sh || true

# Install a specific older TypeScript version compatible with Node.js v16
RUN npm install -g typescript@4.5.5

# Add all language paths to global PATH
ENV PATH="/home/user/.rbenv/bin:/home/user/.rbenv/shims:/usr/local/go/bin:/usr/local/swift-5.7-RELEASE-ubuntu20.04/usr/bin:${PATH}"
ENV NVM_DIR="/home/user/.nvm"
ENV PATH="${NVM_DIR}/versions/node/v16.10.0/bin:${PATH}"

# Make languages available in all bash sessions
RUN echo '# Ruby' >> /etc/profile.d/languages.sh && \
    echo 'if [ -d "/home/user/.rbenv" ]; then eval "$(/home/user/.rbenv/bin/rbenv init -)"; fi' >> /etc/profile.d/languages.sh && \
    echo '# Node.js' >> /etc/profile.d/languages.sh && \
    echo 'export NVM_DIR="/home/user/.nvm"' >> /etc/profile.d/languages.sh && \
    echo '[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"' >> /etc/profile.d/languages.sh && \
    echo '[ -s "$NVM_DIR/bash_completion" ] && \. "$NVM_DIR/bash_completion"' >> /etc/profile.d/languages.sh && \
    chmod +x /etc/profile.d/languages.sh

# Fix Ruby permissions if the directory exists
RUN if [ -d "/home/user/.rbenv" ]; then chown -R user:user /home/user/.rbenv; fi

# Switch to non-root user
USER user

# Initialize rbenv for the current shell if it exists
RUN if [ -d "/home/user/.rbenv" ]; then eval "$(/home/user/.rbenv/bin/rbenv init -)"; fi

# Verify Ruby installation first
RUN if [ -d "/home/user/.rbenv" ]; then ruby --version; else echo "Ruby not installed"; fi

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

# Verify each language installation separately to prevent build failures
RUN echo "Verifying Ruby:" && ruby --version
RUN echo "Verifying PHP:" && php --version
RUN echo "Verifying Java:" && java --version
RUN echo "Verifying Node.js:" && node --version
RUN echo "Verifying NPM:" && npm --version
RUN echo "Verifying TypeScript:" && tsc --version
RUN echo "Verifying Go:" && go version
RUN echo "Verifying Swift:" && swift --version
RUN echo "Verifying Scala:" && scala -version
RUN echo "Verifying C#/.NET:" && dotnet --version
RUN echo "Verifying Perl:" && perl --version
RUN echo "Verifying Kotlin:" && kotlinc -version
