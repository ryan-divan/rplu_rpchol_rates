# Convergence rates of randomly pivoted methods for low-rank approximation

Code, figures, and numerical results for the paper "Convergence rates of randomly pivoted methods for low-rank approximation," by Ryan Divan and Marc Aurèle Gilles, submitted to *Linear Algebra and its Applications*. [Paper on arXiv](https://arxiv.org/abs/2609.06287)

| Experiment | Figure | Underlying data |
| --- | --- | --- |
| RPCholesky residual trace and convergence bounds for six eigenvalue decay profiles | [PDF](outputs/rpchol_bounds_comp/rpchol_bounds_comp.pdf) | [Bounds and all 30 trial trajectories per profile](outputs/rpchol_bounds_comp/rpchol_bounds_comp.json) |
| Approximation error and runtime of RGP, RPLU, and FMM-based randomized SVD on Loewner matrices | [PDF](outputs/cauchy_comp_fmm2d/cauchy_comp_fmm2d.pdf) | [Errors and timing samples](outputs/cauchy_comp_fmm2d/cauchy_comp_fmm2d.json) · [Runtime summary (CSV)](outputs/cauchy_comp_fmm2d/cauchy_comp_fmm2d_runtime.csv) |

## Redraw the plots from saved data

From the root of this paper repository, use Python 3 to create an environment for the plotting scripts. The following commands work in a macOS or Linux shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

python code/rpchol_bounds_comp.py --plot-only \
  --results outputs/rpchol_bounds_comp/rpchol_bounds_comp.json

python code/benchmark_loewner_three_native.py --plot-only \
  --results outputs/cauchy_comp_fmm2d/cauchy_comp_fmm2d.json
```

The RPCholesky script writes six panels and a legend under `generated_figs/rpchol_bounds_comp/`. The Loewner script writes the combined PDF, PNG, and individual panels under `generated_figs/cauchy_comp_fmm2d/`. Both accept `--output-dir`.

## Run the experiments from scratch

**RPCholesky bounds.** In the Python environment above, run `python code/rpchol_bounds_comp.py` to simulate all 30 trials per profile on CPU.

**Native Loewner benchmark.** The supplied build targets an Apple-silicon Mac. Install the Xcode Command Line Tools (`xcode-select --install`), Homebrew, and conda. Once `git`, `brew`, and `conda` are available in a terminal, run these commands from the paper repository root. [Homebrew installer](https://brew.sh/) · [Miniforge installer for conda](https://conda-forge.org/download/)

```sh
./code/setup_cauchy_comp_fmm2d.sh
conda run --no-capture-output --name rplu-rates-native python code/benchmark_loewner_three_native.py
```

Setup fetches the original RPLU and FMM2D sources at pinned revisions, builds the Rakau upper-bound wrapper and FMM2D, and installs their shared libraries into `rplu-rates-native`. The benchmark then loads them from that environment. [Experiment parameters and outputs](code/README.md)

## Get the original RPLU code

To keep a copy of Gilles and Wilber’s original implementations, clone their repository alongside this one. From the paper repository root, the following commands check out the same revision used by native setup.

```sh
git clone https://github.com/ma-gilles/rplu.git ../rplu-upstream
git -C ../rplu-upstream checkout --detach 24f950698227e8db3333f048a2d7f537d7748db6
```

The dense NumPy implementation is in `../rplu-upstream/naive_rplu/rplu.py`. With NumPy installed, this import check prints `lu` when run from the paper repository root.

```sh
PYTHONPATH=../rplu-upstream python -c "from naive_rplu.rplu import lu; print(lu.__name__)"
```

For the upstream JAX and structured-matrix experiments, follow the installation instructions in `../rplu-upstream/README.md`. [Upstream README at the pinned revision](https://github.com/ma-gilles/rplu/blob/24f950698227e8db3333f048a2d7f537d7748db6/README.md)
