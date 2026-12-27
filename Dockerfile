# Independent replication of the ICRA 2026 paper, CPU only.
#   docker build -t collprob:demo .
#   docker run --init --rm collprob:demo                                       # everything, about 15 minutes with 2 CPU cores
#   docker run --init --rm collprob:demo sh /opt/demo/run_demo.sh paper        # one part: paper, timing, torch or random
#   docker run --init --rm collprob:demo sh /opt/demo/run_demo.sh fixes        # checks of docker/suggested_fixes.patch, about 5 minutes
#   docker run --init --rm -e QUAD_NODES=51 collprob:demo                      # quadrature of the paper
FROM python:3.11-slim-bookworm
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*
# Versions of uv.lock; torch as the CPU wheel.
RUN pip install numpy==2.4.3 scipy==1.17.1 shapely==2.1.2 \
 && pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
WORKDIR /opt/app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# Editable, as "uv sync" does: the wheel leaves out src/script_*.py, so the console scripts fail after "pip install .".
RUN pip install -e ".[use_torch]"
COPY docker/evaluate.py docker/check_fixes.py docker/suggested_fixes.patch docker/run_demo.sh /opt/demo/
RUN useradd -m demo
USER demo
WORKDIR /home/demo
CMD ["sh", "/opt/demo/run_demo.sh"]
