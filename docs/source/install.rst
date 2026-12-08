Installation
=============
The installation of DLIO follows the standard python package installation as follows: 

.. code-block:: bash

    git clone https://github.com/argonne-lcf/dlio_benchmark
    cd dlio_benchmark/
    pip install .

Install PyTorch 2.5.1, torchvision 0.20.1, and torchaudio 2.5.1 from the official index for your hardware, then install DLIO with the matching extra. Use one hardware extra per environment. The ``cuda`` extra also installs NVIDIA DALI.

.. code-block:: bash

    # CPU-only PyTorch
    python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install '.[cpu]'

    # NVIDIA: CUDA 12.4, includes DALI
    python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install '.[cuda]'

    # AMD: ROCm 6.2
    python -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/rocm6.2
    python -m pip install '.[rocm]'

The first command selects the PyTorch build and its CPU, CUDA, or ROCm backend. The ``cpu``, ``cuda``, and ``rocm`` extras do **not** select that build: all three pin the same PyTorch package versions, while ``cuda`` also installs DALI. Running only the second command lets pip resolve ``torch==2.5.1`` from your configured index; on Linux x86_64, PyPI supplies the CUDA 12.4 build rather than a CPU-only build.

Your GPU and driver must support the selected CUDA or ROCm version. If the corresponding PyTorch packages are already installed, the second step for your hardware can be used on its own. Plain ``pip install .`` retains the original unpinned PyTorch dependencies and does not explicitly request DALI. ``requirements.txt`` retains its original ``nvidia-dali-cuda110>=1.34.0`` entry, so ``pip install -r requirements.txt`` still requests DALI independently of the CUDA extra.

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
