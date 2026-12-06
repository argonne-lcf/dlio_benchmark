Installation
=============
The installation of DLIO follows the standard python package installation as follows: 

.. code-block:: bash

    git clone https://github.com/argonne-lcf/dlio_benchmark
    cd dlio_benchmark/
    pip install .

The hardware extras select PyTorch 2.5.1, torchvision 0.20.1, and torchaudio 2.5.1 directly from the official PyTorch wheel URLs. They support Linux x86_64 with CPython 3.9–3.12; use one hardware extra per environment. The ``cuda`` extra also installs NVIDIA DALI.

.. code-block:: bash

    python -m pip install '.[cpu]'   # CPU-only PyTorch
    python -m pip install '.[cuda]'  # NVIDIA: CUDA 12.4, includes DALI
    python -m pip install '.[rocm]'  # AMD: ROCm 6.2

Your GPU and driver must support the selected CUDA or ROCm version. Plain ``pip install .`` and ``pip install -r requirements.txt`` retain the original unpinned PyTorch dependencies and do not explicitly request DALI.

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
