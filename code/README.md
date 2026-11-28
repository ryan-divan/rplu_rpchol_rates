# Reproducing the numerical experiments

Run the commands below from the repository root. The paper's figure assets and measured data are in `outputs/`. Both drivers write new results to `generated_figs/` by default. To regenerate plots directly from the archived data, use the [redraw commands](../README.md#redraw-the-plots-from-saved-data).

## RPCholesky bounds

Each trial starts with a random orthogonal eigenbasis and a prescribed spectrum for a 200 × 200 positive semidefinite matrix. The experiment compares the observed residual trace with the optimal rank-*k* trace error and theoretical bounds. It runs 30 trials for each of three algebraic and three geometric decay profiles.

With the root Python requirements installed, run

```sh
python code/rpchol_bounds_comp.py
```

For the version-constrained conda environment on macOS or Linux, run

```sh
./code/setup_rpchol_bounds_comp.sh
conda run --no-capture-output --name rplu-rates-figures python code/rpchol_bounds_comp.py
```

The archived run used Python 3.14.5, NumPy 2.5.2, and Matplotlib 3.11.1. The JSON records the actual versions for each new run.

For a smaller run, use `--quick --output-dir generated_figs/rpchol_quick`. This uses five trials per profile.

The driver checkpoints `rpchol_bounds_comp.json` after each profile. For example, `profiles.alg2.observed.all` contains one row per trial and one column per rank, starting at zero. The same profile contains the ranks, eigenvalues, theoretical bounds, and pointwise mean, minimum, and maximum. The driver renders six PNG panels and a shared legend. The assembled paper figure is available in the [results directory](../outputs/rpchol_bounds_comp/).

## Loewner approximation and timing

The benchmark compares RGP, RPLU, and FMM2D-based randomized SVD for the functions $f(z)=\tan(20z^{20})$ and $f(z)=z^{800}$ on the unit circle. The error comparison uses matrices of dimension 2,000, ten trials for each pivoting method, and one randomized SVD trial. A dense SVD gives the optimal error. The timing sweep fixes rank 100 and reaches dimension 1,000,000.

On an Apple-silicon Mac with the Xcode Command Line Tools, Homebrew, and conda available, run

```sh
./code/setup_cauchy_comp_fmm2d.sh
conda run --no-capture-output --name rplu-rates-native python code/benchmark_loewner_three_native.py
```

Setup builds the pinned RPLU Rakau wrapper and FMM2D in a temporary directory, installs both shared libraries into the conda environment’s `lib/` directory, and removes the source checkouts. The benchmark loads those dependencies from its Python environment and compiles the paper’s kernels in `code/cpp/`. To use existing builds, set `RAKAU_GB_UB_LIB` to the wrapper library path or pass `--fmm2d-library PATH` for FMM2D. [Pinned RPLU source](https://github.com/ma-gilles/rplu/tree/24f950698227e8db3333f048a2d7f537d7748db6)

To keep a separate checkout for inspecting the original algorithms or running their Python examples, see [Get the original RPLU code](../README.md#get-the-original-rplu-code).

The output directory contains the figure (PDF and PNG), three individual panels, a JSON file with all trials, and a runtime CSV with best and median times. The JSON records the thread count and repetition counts. Timings depend on the machine and thread count. [Recorded results](../outputs/cauchy_comp_fmm2d/)

## Implementation files

- [rpchol_bounds_comp.py](rpchol_bounds_comp.py) implements the bounds, RPCholesky simulation, and plots.
- [benchmark_loewner_three_native.py](benchmark_loewner_three_native.py) drives the paper's Loewner experiment. It uses the native bindings and residual calculations in [benchmark_loewner_rgp_native.py](benchmark_loewner_rgp_native.py).
- Running the bindings file as a script performs an earlier RPLU comparison. Its `--reference` argument takes a `loewner_rplu_vs_rgp.json` from that experiment.
