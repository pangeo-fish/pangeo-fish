# Installation

This documentation covers the installation process of `pangeo-fish` in a virtual Python environment.

`pangeo-fish` requires Python 3.12 or newer (xdggs 0.7 and later do not support older versions).

In the following, we expect Conda to be installed on your Linux-based system.

For Windows users, we recommend WSL (2.0).

For more information, please refer to this page: [pangeo on Windows](https://gitlab.ifremer.fr/diam/Pangeo-on-Windows).

## For first use

If you are only interested in using `pangeo-fish` locally (i.e, without accessing remote data nor HPC resources), then all is needed is to create you create a virtual environment and install the package as well as its depedencies.

To do so, clone the `pangeo-fish`'s repository and navigate to it:

```console
git clone https://github.com/pangeo-fish/pangeo-fish.git
cd pangeo-fish
```

Then, create a conda or micromamba environment with the following command:
Still, we recommend using micromamba since it’s faster. Use **either** of the following commands:

```console
# Using conda
conda env create -n pangeo-fish -f docs/environment.yaml

# Or using micromamba
micromamba create -n pangeo-fish -f docs/environment.yaml
```

And then just activate the environment

```console
conda/micromamba activate pangeo-fish
```

This will create your environment with all the required libraries to make `pangeo-fish` work, including the CPU-only build of PyTorch (`pytorch-cpu`).

Finally, install the package itself from either its repository:

```console
pip install -e .
```

... or from `pip`:

```console
pip install pangeo-fish
```

## PyTorch: CPU or GPU

`pangeo-fish` depends on PyTorch, and runs it on the CPU by default (`device="cpu"`).
On Linux, `pip` takes the CUDA build of PyTorch from PyPI, which adds the `nvidia-*` and `triton` packages (about 3 GB).
If you are not using a GPU, install the CPU-only build **before** `pangeo-fish`; `pip` then sees that PyTorch is already installed and does not replace it:

```console
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The conda environment above already contains the CPU-only build (`pytorch-cpu` from conda-forge).

The numerical kernels are compiled by numba on first import and cached next to the package (or in the user cache directory). In a read-only installation, for example a container running with an arbitrary user id, set `NUMBA_CACHE_DIR` to a writable directory to keep the cache; without any writable location the kernels are simply compiled at every start.

For GPU runs, create a separate environment with a CUDA build of PyTorch before installing `pangeo-fish`.

- With pip, use the command from the [PyTorch installation selector](https://pytorch.org/get-started/locally/) for your platform and CUDA version.
- With conda or micromamba, use `pytorch-gpu` in place of `pytorch-cpu` in `docs/environment.yaml` when creating the environment.

From a GPU allocation, check that PyTorch can see a CUDA device:

```bash
python -c "import torch; print(torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

The command prints the CUDA version used to build PyTorch, whether CUDA is available to the process, and the number of visible CUDA devices. In the workflow, pass `device="cuda"` to both `optimize_pdf` and `compute_states`. Select a CUDA-capable convolution method such as the default, `FFTConv`, in `optimize_pdf`. See the GPU section in [Choosing a convolution method](choosing-conv-method.md) for the full list. The demo notebooks use the CPU by default, and `decode_trajectories` runs on the CPU.

Total runtime includes predictor setup, CPU work and transfers between host and GPU memory. Compare CPU and GPU times for your dataset if runtime is a concern.

## For HPC use

This section details the additional steps to setup `pangeo-fish` for HPC use.

As such, we assume the reader has access to HPC resources such as [Datarmor](https://www.ifremer.fr/fr/infrastructures-de-recherche/le-supercalculateur-datarmor).

_Please ensure to have completed the installation introduced above first!_

Install the `dask-hpcconfig` package and set the environnement as a Jupyter kernel:

```console
pip install dask-hpcconfig
ipython kernel install --name "pangeo-fish" --user
```

Besides, you can refer to [this documentation on how to use pangeo on HPC](https://dask-hpcconfig.readthedocs.io/en/latest/).

All of those steps should create a Python environment able to run the different Jupyter notebooks available.

## macOS: two OpenMP runtimes

On macOS, an environment that mixes conda-forge and PyPI packages can load two OpenMP runtimes. For example, PyTorch brings one and another package brings a second. Python then stops at import with this message:

```text
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

The workaround is to set `KMP_DUPLICATE_LIB_OK` before Python starts, in the shell or in the environment of the Jupyter kernel:

```shell
export KMP_DUPLICATE_LIB_OK=TRUE
```

This is a workaround, not a fix. The full error message itself calls it unsafe and unsupported: it can degrade performance or give wrong results. The root cause is tracked in [#294](https://github.com/pangeo-fish/pangeo-fish/issues/294).

With the setting above, a step can still crash with a segmentation fault (exit code 139). This happened in `regrid_dataset_hpresample` on a level 11 grid with the default threaded Dask scheduler. It completed with one OpenMP thread and the synchronous scheduler. We did not test which of the two settings is needed. Try the first one, then add the second:

```shell
export OMP_NUM_THREADS=1
```

```python
import dask

dask.config.set(scheduler="synchronous")
```

The synchronous scheduler runs the step without parallelism, so it is slower.

The project's own test run in CI sets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.

## Help and Troubleshooting

In case of errors or difficulties upon installing `pangeo-fish`, you can report the issue [here](https://github.com/pangeo-fish/pangeo-fish/issues).
