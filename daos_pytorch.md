# Running DLIO benchmark with DAOS PyTorch DataLoader

## Prerequisites

 - Python 3.10 or higher
 - MPI implementation and development headers
 - DAOS 2.8.1 or newer client (`daos-client` package, which ships `pydaos.torch`), or DAOS client libraries
   built and installed from the [master branch](https://github.com/daos-stack/daos/tree/master/src/client/pydaos/torch)
 - configured and working DAOS agent on the compute nodes


## Getting started


Starting with DAOS 2.8 the PyTorch integration (`pydaos.torch`) is part of the `daos-client` package,
e.g. on EL9 it is installed into the system `python3.11` site-packages:

```bash
$: dnf install daos-client
$: python3.11 -c "import pydaos.torch"
```

When using a virtual environment create it with `--system-site-packages` so `pydaos` stays importable.

For older DAOS versions, build DAOS from source and install the python package manually:

```bash
$: pip install ${DAOS_BUILD_OUTPUT}/install/lib/daos/python
```



## Example of running benchmark with `DAOS` PyTorch client

This loader supports the `npz` and `npy` dataset formats. The launcher flags below are for MPICH/PALS; adjust them for your site's MPI implementation.

```bash
# LD_LIBRARY_PATH is needed to load DAOS libraries from build directory if built and installed from sources
export LD_LIBRARY_PATH="${DAOS_BUILD_OUTPUT}/install/lib64:${LD_LIBRARY_PATH}"

mpiexec --np ${NTOTRANKS} -ppn ${NRANKS} --cpu-bind depth -d ${NDEPTH} --no-vni \
	dlio_benchmark workload=daos_pytorch \
	++workload.workflow.generate_data=True  \
	++workload.dataset.daos_pool=DAOS_Testing \
	++workload.dataset.daos_cont=defaults \
	++workload.workflow.checkpoint=True \
	++workload.checkpoint.checkpoint_daos_pool=DAOS_Testing \
	++workload.checkpoint.checkpoint_daos_cont=defaults \
	++workload.checkpoint.checkpoint_folder=/checkpoints \
	++workload.dataset.data_folder=/datasets/small-08 \
	++workload.dataset.num_files_train=80000 \
	++workload.dataset.num_files_eval=10000 \
	++workload.reader.batch_size=32 \
	++workload.reader.read_threads=4 \
	++workload.dataset.record_length_bytes=1048576 \
	++workload.train.epochs=5
```


## Integration tests

`tests/dlio_daos_benchmark_test.py` runs data generation, training/evaluation and checkpointing against a real
DAOS system. DAOS client packages are only available for EL9/Leap15, so `tests/daos` contains an image with a
single-node, ephemeral DAOS 2.8.x server tmpfs-backed and the tests run inside it:

```bash
docker build -t dlio-daos tests/daos
docker run -d --name dlio-daos --cap-add SYS_PTRACE --tmpfs /mnt/daos:size=4g -v $PWD:/src dlio-daos
docker exec dlio-daos timeout 120 sh -c 'until dmg -i system query 2>/dev/null | grep -q Joined; do sleep 1; done'
docker exec dlio-daos dmg -i pool create --size=3G dlio-pool
docker exec dlio-daos daos container create dlio-pool dlio-cont --type=POSIX
docker exec dlio-daos pytest tests/dlio_daos_benchmark_test.py -v
docker rm -f dlio-daos
```
