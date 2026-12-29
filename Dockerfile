# Replication image for "Learning to Control an Unstable System with One Minute of Data" (IROS 2021).
#
# Build (from the repository root, with the .git folder; a full clone, not a shallow one):
#   docker build -t osrr/learning-and-control__core:demo .
# Run the complete demo (CPU only, offline; about 25 min on 2 cores):
#   docker run --rm --init --network none -v "$PWD/out:/out" osrr/learning-and-control__core:demo
# One stage:   ... osrr/learning-and-control__core:demo python /opt/demo/gp_mpc_replication.py jac ident swing segway
# Upstream tests:  ... osrr/learning-and-control__core:demo bash /opt/demo/run_upstream_tests.sh
#
# Four versions are unpacked from the history: /opt/core_head (bc162da, announced by its author as broken),
# /opt/core_mar22 (fb6f792), /opt/core_dec21 (47a7cb2) and /opt/core_sep21 (6b53f1e), which the demo uses: it is the
# last one with a correct pendulum (47a7cb2 calls lstsq with swapped arguments; fb6f792 accepts only batches).
FROM python:3.8-slim AS source
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY . /src
RUN set -e; git config --global --add safe.directory /src; \
    for v in head:bc162da mar22:fb6f792 dec21:47a7cb2 sep21:6b53f1e; do \
      mkdir -p "/opt/core_${v%%:*}"; \
      git -C /src archive -o /tmp/v.tar "${v##*:}"; \
      tar -xf /tmp/v.tar -C "/opt/core_${v%%:*}"; \
    done

FROM python:3.8-slim
RUN pip install --no-cache-dir torch==1.10.2+cpu -f https://download.pytorch.org/whl/torch_stable.html \
 && pip install --no-cache-dir numpy==1.21.6 scipy==1.7.3 matplotlib==3.5.1 seaborn==0.11.2 pandas==1.3.5 \
      cvxpy==1.1.18 ecos==2.0.10 osqp==0.6.2.post5 scs==3.2.0 gpytorch==1.6.0 scikit-learn==1.0.2 \
      pytest==6.2.5 pytest-timeout==2.1.0 pytest-xdist==2.5.0
COPY --from=source /opt/ /opt/
COPY docker/demo/ /opt/demo/
ENV MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/core_sep21 OUT_DIR=/out
RUN useradd -m -u 1001 demo && mkdir /out && chown demo /out
USER demo
WORKDIR /home/demo
CMD ["python", "/opt/demo/gp_mpc_replication.py"]
