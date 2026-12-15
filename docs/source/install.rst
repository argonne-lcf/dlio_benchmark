Installation
=============
The installation of DLIO follows the standard python package installation as follows: 

.. code-block:: bash

    git clone https://github.com/argonne-lcf/dlio_benchmark
    cd dlio_benchmark/
    pip install .

On non-PowerPC platforms, the base install depends on PyTorch directly (unpinned) and omits NVIDIA DALI. The ``cpu``, ``cuda`` and ``rocm`` extras pin the PyTorch release DLIO is tested with (``cuda`` also installs ``nvidia-dali-cuda120>=1.34.0``); the PyTorch build is chosen by pre-installing those wheels from the matching PyTorch wheel index via ``--index-url``. For a CPU-only build:

.. code-block:: bash

    python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install '.[cpu]'

For CUDA (this extra also installs NVIDIA DALI) or ROCm, use the index that matches your driver from the `PyTorch installer <https://pytorch.org/get-started/locally/>`_, for example:

.. code-block:: bash

    python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install '.[cuda]'

    python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
    python -m pip install '.[rocm]'

Without pre-installing from a PyTorch wheel index, pip takes PyTorch from PyPI, whose Linux wheels are CUDA builds. Using a separate ``--index-url`` step matches CI, avoids exposing unrelated packages to PyTorch's index, and works consistently with both ``pip`` and ``uv``.
Plain ``pip install .`` retains the original unpinned PyTorch dependencies and does not explicitly request DALI. ``requirements.txt`` retains its original ``nvidia-dali-cuda110>=1.34.0`` entry, so ``pip install -r requirements.txt`` still requests DALI independently of the CUDA extra.

To install with AIStore support:

.. code-block:: bash

    git clone https://github.com/argonne-lcf/dlio_benchmark
    cd dlio_benchmark/
    pip install .[aistore]

One can also build and install the package as follows

.. code-block:: bash

    git clone https://github.com/argonne-lcf/dlio_benchmark
    cd dlio_benchmark/
    python setup.py build
    python setup.py install

One can also install the package directly from github

.. code-block:: bash

    pip install git+https://github.com/argonne-lcf/dlio_benchmark.git@main

    
One can build a docker image run DLIO inside a container.  

.. code-block:: bash

    git clone https://github.com/argonne-lcf/dlio_benchmark
    cd dlio_benchmark/
    docker build -t dlio .
    docker run -t dlio dlio_benchmark

A prebuilt docker image is available in docker hub (might not be up-to-date)

.. code-block:: bash 

    docker pull docker.io/zhenghh04/dlio:latest
    docker run -t docker.io/zhenghh04/dlio:latest dlio_benchmark

To run interactively in the docker container. 

.. code-block:: bash

    docker run -t docker.io/zhenghh04/dlio:latest bash
    root@30358dd47935:/workspace/dlio# dlio_benchmark
