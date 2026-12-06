# Single-node, ephemeral DAOS server + client for DLIO integration tests.
#
# SCM is backed by tmpfs (class: ram). SYS_PTRACE lets daos_server_helper verify its parent via /proc/<pid>/exe.
#
# The container runs daos_server (logs: `docker logs`) and daos_agent
# The tests run inside it (the DLIO sources are mounted at /src).
FROM rockylinux:9

ARG DAOS_VERSION=2.8.1

RUN dnf install -y dnf-plugins-core epel-release \
 && dnf config-manager --set-enabled crb \
 && curl -fsSL -o /etc/yum.repos.d/daos.repo \
      https://packages.daos.io/v${DAOS_VERSION}/EL9/packages/x86_64/daos_packages.repo \
 && dnf install -y \
      daos-server daos-client daos-admin \
      python3.11 python3.11-pip python3.11-devel \
      openmpi openmpi-devel gcc gcc-c++ \
      procps-ng libaio \
 && dnf clean all

ENV PATH=/usr/lib64/openmpi/bin:$PATH \
    LD_LIBRARY_PATH=/usr/lib64/openmpi/lib \
    PYTHONPATH=/src

# Only what the DAOS/PyTorch path needs, not the full DLIO deps (TF, DALI, ...).
RUN python3.11 -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
      torch hydra-core omegaconf mpi4py numpy PyYAML pandas psutil Pillow h5py pydftracer \
      pytest pytest-timeout

COPY daos_server.yml daos_agent.yml daos_control.yml /etc/daos/
RUN mkdir -p /var/run/daos_server /var/run/daos_agent /mnt/daos

WORKDIR /src
CMD ["bash", "-c", "daos_agent -o /etc/daos/daos_agent.yml & exec daos_server start --auto-format -o /etc/daos/daos_server.yml"]
