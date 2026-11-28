#!/usr/bin/env python3
"""Benchmark native C++ RGP/RPLU against the original Figure-7 code."""

from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CPP_SOURCE = ROOT / "code/cpp/loewner_rgp_native.cpp"
RPLU_CPP_SOURCE = ROOT / "code/cpp/loewner_rplu_native.cpp"
FMM_CPP_SOURCE = ROOT / "code/cpp/loewner_fmm_rsvd_native.cpp"
NATIVE_LIBRARY = ROOT / "code/cpp/lib/libloewner_rgp_native.dylib"
ENV_LIB = Path(sys.prefix) / "lib"
RAKAU_LIBRARY = Path(
    os.environ.get("RAKAU_GB_UB_LIB", ENV_LIB / "librakau_gb_ub.so")
).expanduser().resolve()
FMM_LIBRARY = Path(
    os.environ.get(
        "LOEWNER_FMMLIB2D_LIBRARY",
        ENV_LIB / "fmmlib2d.so",
    )
).expanduser()
FMM2D_LIBRARY = Path(
    os.environ.get(
        "LOEWNER_FMM2D_LIBRARY",
        ENV_LIB / "libfmm2d.so",
    )
).expanduser()
REFERENCE_PATH = Path("plots/loewner_random_generator/loewner_rplu_vs_rgp.json")
CASES = (("sin", 1000.0), ("tan", 400.0))
COLORS = {
    "rplu": "#FF6600", "rgp": "#009E73",
    "rplu_native": "#CC79A7", "rgp_native": "#0072B2",
    "hybrid_rgp_native": "#D55E00",
    "fmm_native": "#6A3D9A",
    "fmm2d_native": "#E69F00",
}


class LoewnerData:
    @staticmethod
    def run_case_data(case, n, scale, rng):
        if case == "sin":
            x = rng.uniform(-1.0, 1.0, size=n)
            y = rng.uniform(-1.0, 1.0, size=n)
            function = lambda z: np.sin(scale * z)
        elif case == "tan":
            x = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=n))
            y = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=n))
            root = np.sqrt(scale)
            function = lambda z: np.tan(
                root * np.exp(1j * root * np.angle(z))
            )
        else:
            raise ValueError(f"unknown case: {case}")

        fx = function(x)
        fy = function(y)
        alpha = np.sqrt(max(np.max(np.abs(fx)), np.max(np.abs(fy))))
        return {
            "c": x,
            "q": y,
            "g": np.column_stack((fx / alpha, np.full(n, alpha))),
            "b": np.column_stack((np.full(n, alpha), -fy / alpha)),
        }


def default_thread_count():
    if sys.platform != "darwin":
        return os.cpu_count() or 1
    try:
        return int(
            subprocess.check_output(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"], text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return os.cpu_count() or 1


def build_library() -> None:
    if sys.platform != "darwin":
        raise RuntimeError("The native benchmark build requires macOS and Accelerate.")
    if not RAKAU_LIBRARY.is_file():
        raise FileNotFoundError(
            f"Missing {RAKAU_LIBRARY}. Run code/setup_cauchy_comp_fmm2d.sh first."
        )
    tbb_prefix = Path(
        subprocess.check_output(["brew", "--prefix", "tbb"], text=True).strip()
    )
    NATIVE_LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "/usr/bin/clang++", "-std=c++17", "-O3", "-ffast-math", "-march=native",
        "-fPIC", "-dynamiclib", str(CPP_SOURCE), str(RPLU_CPP_SOURCE),
        str(FMM_CPP_SOURCE),
        f"-I{tbb_prefix / 'include'}", f"-L{tbb_prefix / 'lib'}",
        "-ltbb", str(RAKAU_LIBRARY),
        f"-Wl,-rpath,{tbb_prefix / 'lib'}",
        f"-Wl,-rpath,{RAKAU_LIBRARY.parent}",
        "-framework", "Accelerate",
        "-o", str(NATIVE_LIBRARY),
    ]
    subprocess.run(command, check=True)


class NativeRGP:
    def __init__(
        self, library: Path, threads: int,
        symbol: str = "loewner_rgp_native",
    ):
        self.threads = threads
        self.library = ctypes.CDLL(str(library))
        double_pointer = ctypes.POINTER(ctypes.c_double)
        int_pointer = ctypes.POINTER(ctypes.c_int32)
        self.double_pointer = double_pointer
        self.int_pointer = int_pointer
        self.function = getattr(self.library, symbol)
        self.function.argtypes = [
            double_pointer, double_pointer, double_pointer, double_pointer,
            ctypes.c_size_t, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            int_pointer, int_pointer,
        ]
        self.function.restype = ctypes.c_int

    def __call__(self, data, rank: int, seed: int):
        arrays = [
            np.ascontiguousarray(data[name], dtype=np.complex128)
            for name in ("c", "q", "g", "b")
        ]
        rows = np.empty(rank, dtype=np.int32)
        columns = np.empty(rank, dtype=np.int32)
        completed = self.function(
            *(array.ctypes.data_as(self.double_pointer) for array in arrays),
            len(arrays[0]), rank, seed, self.threads,
            rows.ctypes.data_as(self.int_pointer),
            columns.ctypes.data_as(self.int_pointer),
        )
        if completed < 0:
            raise RuntimeError("native RGP rejected its input")
        return rows[:completed], columns[:completed]


class NativeRPLU(NativeRGP):
    def __init__(self, library: Path, threads: int):
        self.threads = threads
        self.library = ctypes.CDLL(str(library))
        double_pointer = ctypes.POINTER(ctypes.c_double)
        int_pointer = ctypes.POINTER(ctypes.c_int32)
        uint64_pointer = ctypes.POINTER(ctypes.c_uint64)
        self.double_pointer = double_pointer
        self.int_pointer = int_pointer
        self.function = self.library.loewner_rplu_native
        self.function.argtypes = [
            double_pointer, double_pointer, double_pointer, double_pointer,
            ctypes.c_size_t, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
            ctypes.c_double, ctypes.c_size_t, int_pointer, int_pointer,
            uint64_pointer,
        ]
        self.function.restype = ctypes.c_int

    def __call__(self, data, rank: int, seed: int):
        arrays = [
            np.ascontiguousarray(data[name], dtype=np.complex128)
            for name in ("c", "q", "g", "b")
        ]
        rows = np.empty(rank, dtype=np.int32)
        columns = np.empty(rank, dtype=np.int32)
        candidates = ctypes.c_uint64()
        completed = self.function(
            *(array.ctypes.data_as(self.double_pointer) for array in arrays),
            len(arrays[0]), rank, seed, self.threads, 5.0, 16,
            rows.ctypes.data_as(self.int_pointer),
            columns.ctypes.data_as(self.int_pointer), ctypes.byref(candidates),
        )
        if completed < 0:
            raise RuntimeError(f"native RPLU failed with code {completed}")
        return rows[:completed], columns[:completed]


class NativeFMMRSVD:
    def __init__(self, library: Path, fmm_library: Path):
        runtime_directories = []
        if os.environ.get("LOEWNER_FMM_RUNTIME"):
            runtime_directories.append(
                Path(os.environ["LOEWNER_FMM_RUNTIME"]).expanduser()
            )
        if os.environ.get("CONDA_PREFIX"):
            runtime_directories.append(Path(os.environ["CONDA_PREFIX"]) / "lib")
        runtime_directories.append(Path(fmm_library).parent)
        for dependency in (
            "libomp.dylib", "libgfortran.5.dylib", "libquadmath.0.dylib"
        ):
            candidates = [
                directory / dependency for directory in runtime_directories
            ]
            library_name = dependency.removeprefix("lib").split(".")[0]
            system_library = ctypes.util.find_library(library_name)
            if system_library:
                candidates.append(Path(system_library))
            for candidate in candidates:
                if candidate.exists() or not candidate.is_absolute():
                    try:
                        ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                        break
                    except OSError:
                        pass
        self.fmm_handle = ctypes.CDLL(
            str(fmm_library), mode=ctypes.RTLD_GLOBAL
        )
        self.library = ctypes.CDLL(str(library))
        self.fmm_library = str(fmm_library).encode()
        double_pointer = ctypes.POINTER(ctypes.c_double)
        self.double_pointer = double_pointer
        self.function = self.library.loewner_fmm_rsvd_native
        self.function.argtypes = [
            ctypes.c_char_p,
            double_pointer, double_pointer, double_pointer, double_pointer,
            ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, double_pointer, double_pointer, double_pointer,
        ]
        self.function.restype = ctypes.c_int

    def __call__(self, data, rank: int, seed: int):
        arrays = [
            np.ascontiguousarray(data[name], dtype=np.complex128)
            for name in ("c", "q", "g", "b")
        ]
        n = len(arrays[0])
        u = np.empty((n, rank), dtype=np.complex128, order="F")
        singular_values = np.empty(rank, dtype=np.float64)
        vh = np.empty((rank, n), dtype=np.complex128, order="F")
        completed = self.function(
            self.fmm_library,
            *(array.ctypes.data_as(self.double_pointer) for array in arrays),
            n, rank, 10, 5, seed,
            u.ctypes.data_as(self.double_pointer),
            singular_values.ctypes.data_as(self.double_pointer),
            vh.ctypes.data_as(self.double_pointer),
        )
        if completed != rank:
            raise RuntimeError(f"native FMM RSVD failed with code {completed}")
        return u, singular_values, vh


class NativeFMM2DRSVD(NativeFMMRSVD):
    def __init__(
        self, library: Path, fmm_library: Path, batch_size: int = 55,
        max_density_elements: int = 11_000_000,
    ):
        super().__init__(library, fmm_library)
        self.batch_size = batch_size
        self.max_density_elements = max_density_elements
        self.function = self.library.loewner_fmm2d_rsvd_native
        self.function.argtypes = [
            ctypes.c_char_p,
            self.double_pointer, self.double_pointer,
            self.double_pointer, self.double_pointer,
            ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_uint64,
            self.double_pointer, self.double_pointer, self.double_pointer,
        ]
        self.function.restype = ctypes.c_int

    def __call__(self, data, rank: int, seed: int):
        arrays = [
            np.ascontiguousarray(data[name], dtype=np.complex128)
            for name in ("c", "q", "g", "b")
        ]
        n = len(arrays[0])
        u = np.empty((n, rank), dtype=np.complex128, order="F")
        singular_values = np.empty(rank, dtype=np.float64)
        vh = np.empty((rank, n), dtype=np.complex128, order="F")
        effective_batch_size = min(
            self.batch_size,
            max(1, self.max_density_elements // (2 * n)),
        )
        completed = self.function(
            self.fmm_library,
            *(array.ctypes.data_as(self.double_pointer) for array in arrays),
            n, rank, 10, 5, effective_batch_size, seed,
            u.ctypes.data_as(self.double_pointer),
            singular_values.ctypes.data_as(self.double_pointer),
            vh.ctypes.data_as(self.double_pointer),
        )
        if completed != rank:
            raise RuntimeError(
                f"native batched FMM2D RSVD failed with code {completed}"
            )
        return u, singular_values, vh


def time_native(native, data, rank, repetitions):
    native(data, rank, 202)
    samples = []
    for repetition in range(repetitions):
        start = time.perf_counter()
        rows, _ = native(data, rank, 202 + repetition)
        samples.append(time.perf_counter() - start)
        if len(rows) != rank:
            raise RuntimeError(f"native RGP stopped after {len(rows)} of {rank} pivots")
    return min(samples), samples


def residual_norm(c, q, g, b, block_size=128):
    total = 0.0
    for begin in range(0, len(c), block_size):
        end = min(begin + block_size, len(c))
        residual = (g[begin:end] @ b.T) / (c[begin:end, None] - q[None, :])
        total += float(np.sum(np.abs(residual) ** 2))
    return np.sqrt(total)


def replay_residuals(c, q, g, b, row_pivots, column_pivots, record_every):
    g = np.asarray(g, dtype=np.complex128).copy()
    b = np.asarray(b, dtype=np.complex128).copy()
    rank = len(row_pivots)
    values = np.full(rank + 1, np.nan)
    values[0] = residual_norm(c, q, g, b)
    for k, (i, j) in enumerate(zip(row_pivots, column_pivots), start=1):
        row = (g[i] @ b.T) / (c[i] - q)
        column = (g @ b[j]) / (c - q[j])
        pivot = row[j]
        g_i = g[i].copy()
        b_j = b[j].copy()
        g -= np.outer(column / pivot, g_i)
        b -= np.outer(row / pivot, b_j)
        g[i] = 0
        b[j] = 0
        if k % record_every == 0 or k == rank:
            values[k] = residual_norm(c, q, g, b)
    known = np.flatnonzero(np.isfinite(values))
    missing = np.flatnonzero(~np.isfinite(values))
    if len(missing):
        floor = np.finfo(float).tiny
        values[missing] = np.exp(
            np.interp(missing, known, np.log(np.maximum(values[known], floor)))
        )
    return values


def benchmark_native_quality(
    original, native_methods, n, rank, trials, record_every, selected_cases
):
    rng = np.random.default_rng(42)
    results = {}
    for case, scale in CASES:
        data = original.run_case_data(case, n, scale, rng)
        if case not in selected_cases:
            continue
        case_results = {}
        for method, native in native_methods.items():
            runs = []
            for trial in range(trials):
                print(
                    f"native quality: {case}, {method}, "
                    f"trial {trial + 1}/{trials}",
                    flush=True,
                )
                rows, columns = native(data, rank, 42 + trial)
                if len(rows) != rank:
                    raise RuntimeError(
                        f"{method} stopped after {len(rows)} of {rank} pivots"
                    )
                runs.append(
                    replay_residuals(
                        data["c"], data["q"], data["g"], data["b"],
                        rows, columns, record_every,
                    )
                )
            samples = np.asarray(runs)
            case_results[method] = {
                "mean": samples.mean(axis=0).tolist(),
                "min": samples.min(axis=0).tolist(),
                "max": samples.max(axis=0).tolist(),
                "all": samples.tolist(),
            }
        results[case] = case_results
    return results


def benchmark_native(
    original, native_methods, n_values, rank, repetitions, selected_cases
):
    rng = np.random.default_rng(17)
    results = {}
    for case, scale in CASES:
        case_results = {method: [] for method in native_methods}
        for n in n_values:
            data = original.run_case_data(case, n, scale, rng)
            if case not in selected_cases:
                continue
            target_rank = min(rank, n // 2)
            for method, native in native_methods.items():
                best, samples = time_native(
                    native, data, target_rank, repetitions
                )
                case_results[method].append(
                    {"best": best, "all": samples, "rank": target_rank}
                )
                print(
                    f"native runtime: {case}, n={n}, rank={target_rank}, "
                    f"{method}={best:.6g}s",
                    flush=True,
                )
        if case in selected_cases:
            results[case] = case_results
    return results


def benchmark_native_rank_scaling(
    original, native_methods, n_values, ranks, repetitions
):
    rng = np.random.default_rng(17)
    data = None
    for case, scale in CASES:
        for n in n_values:
            current = original.run_case_data(case, n, scale, rng)
            if case == "tan" and n == n_values[-1]:
                data = current
    if data is None:
        raise RuntimeError("failed to generate the rank-scaling test case")

    results = {method: [] for method in native_methods}
    for rank in ranks:
        for method, native in native_methods.items():
            best, samples = time_native(native, data, rank, repetitions)
            results[method].append(
                {"best": best, "all": samples, "rank": rank}
            )
            print(
                f"native rank scaling: n={n_values[-1]}, rank={rank}, "
                f"{method}={best:.6g}s",
                flush=True,
            )
    return {
        "n": n_values[-1],
        "ranks": list(ranks),
        "repetitions": repetitions,
        **results,
    }


def plot_results(payload, output_dir):
    quality = payload["quality"]
    runtime = payload["runtime"]
    plt.rcParams.update({
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "legend.fontsize": 10,
        "lines.linewidth": 2,
    })
    case = "tan"
    title = r"$f(z)=\tan(20z^{20})$"
    quality_methods = (
        ("rplu", "RPLU (original)"),
        ("rgp", "RGP (JAX)"),
        ("rplu_native", "RPLU (native C++)"),
        ("rgp_native", "RGP (native C++)"),
    )
    runtime_methods = tuple(
        (method, label, COLORS[method]) for method, label in quality_methods
    )

    def draw_quality(ax, legend=True):
        norm0 = quality[case]["rplu"]["mean"][0]
        for method, label in quality_methods:
            mean = np.asarray(quality[case][method]["mean"]) / norm0
            low = np.asarray(quality[case][method]["min"]) / norm0
            high = np.asarray(quality[case][method]["max"]) / norm0
            ranks = np.arange(len(mean))
            ax.semilogy(ranks, mean, color=COLORS[method], label=label)
            ax.fill_between(ranks, low, high, color=COLORS[method], alpha=0.12)
        ax.set_title(title)
        ax.set_xlabel(r"rank $k$")
        ax.set_ylabel(r"$\|A-\widehat A^{(k)}\|_F/\|A\|_F$")
        ax.grid(True, alpha=0.3)
        if legend:
            ax.legend(fontsize=9)

    def draw_runtime(ax, legend=True):
        for method, label, color in runtime_methods:
            seconds = [entry["best"] for entry in runtime[case][method]]
            ax.loglog(
                runtime[case]["n_values"], seconds,
                color=color, marker="o", label=label,
            )
        ax.set_title(title)
        ax.set_xlabel(r"dimension $n$")
        ax.set_ylabel("time (s)")
        ax.grid(True, which="both", alpha=0.3)
        if legend:
            ax.legend(fontsize=9)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    draw_quality(axes[0])
    draw_runtime(axes[1])
    fig.tight_layout()
    fig.savefig(output_dir / "loewner_rplu_vs_rgp_native.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "loewner_rplu_vs_rgp_native.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    draw_runtime(ax)
    fig.tight_layout()
    fig.savefig(output_dir / "loewner_native_runtime.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "loewner_native_runtime.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    draw_quality(ax)
    fig.tight_layout()
    fig.savefig(output_dir / "loewner_native_quality.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "loewner_native_quality.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close(fig)

    if "rank_scaling" in payload:
        scaling = payload["rank_scaling"]
        ranks = np.asarray(scaling["ranks"])
        rplu_seconds = np.asarray(
            [entry["best"] for entry in scaling["rplu_native"]]
        )
        rgp_seconds = np.asarray(
            [entry["best"] for entry in scaling["rgp_native"]]
        )

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
        axes[0].plot(
            ranks, rplu_seconds, color=COLORS["rplu_native"],
            marker="o", label="RPLU (native C++)",
        )
        axes[0].plot(
            ranks, rgp_seconds, color=COLORS["rgp_native"],
            marker="o", label="RGP (native C++)",
        )
        axes[0].set_xscale("symlog", linthresh=1)
        axes[0].set_yscale("log")
        axes[0].set_xlabel(r"rank $k$")
        axes[0].set_ylabel("time (s)")
        axes[0].set_title(rf"$n={scaling['n']:,}$")
        axes[0].grid(True, which="both", alpha=0.3)
        axes[0].legend()
        axes[0].annotate(
            "tree construction\nand setup",
            xy=(0, rplu_seconds[0]), xytext=(1.7, 0.08),
            arrowprops={"arrowstyle": "->", "color": "0.35"},
            fontsize=10,
        )

        axes[1].plot(
            ranks, rplu_seconds / rgp_seconds,
            color="#6A3D9A", marker="o",
        )
        axes[1].set_xscale("symlog", linthresh=1)
        axes[1].set_xlabel(r"rank $k$")
        axes[1].set_ylabel("RPLU / RGP time")
        axes[1].set_title("native RGP speedup")
        axes[1].grid(True, which="both", alpha=0.3)

        fig.tight_layout()
        fig.savefig(
            output_dir / "loewner_native_rank_scaling.pdf",
            bbox_inches="tight",
        )
        fig.savefig(
            output_dir / "loewner_native_rank_scaling.png",
            dpi=300, bbox_inches="tight",
        )
        plt.close(fig)


def write_csv(payload, path):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("case", "n", "rank", "method", "best_seconds"))
        for case in ("tan",):
            runtime = payload["runtime"][case]
            for index, n in enumerate(runtime["n_values"]):
                for method in ("rplu", "rgp", "rplu_native", "rgp_native"):
                    entry = runtime[method][index]
                    writer.writerow((case, n, entry["rank"], method, entry["best"]))


def write_rank_csv(payload, path):
    scaling = payload["rank_scaling"]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("n", "rank", "method", "best_seconds"))
        for index, rank in enumerate(scaling["ranks"]):
            for method in ("rplu_native", "rgp_native"):
                writer.writerow(
                    (scaling["n"], rank, method, scaling[method][index]["best"])
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rplu-repository", type=Path, default=Path("."),
        help="RPLU checkout containing the original benchmark results (default: current directory)",
    )
    parser.add_argument(
        "--reference", type=Path,
        help="original RPLU benchmark JSON (overrides --rplu-repository)",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "generated_figs/loewner_rgp_native",
    )
    parser.add_argument("--threads", type=int, default=default_thread_count())
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--skip-rank-scaling", action="store_true")
    parser.add_argument("--all-cases", action="store_true")
    args = parser.parse_args()

    reference = args.reference or args.rplu_repository / REFERENCE_PATH
    if not reference.is_file():
        parser.error(
            f"missing reference data at {reference}. Supply the original run with --reference."
        )
    with reference.open() as handle:
        payload = json.load(handle)

    if not args.skip_build:
        build_library()
    original = LoewnerData()
    parameters = payload["parameters"]
    native_methods = {
        "rplu_native": NativeRPLU(NATIVE_LIBRARY, args.threads),
        "rgp_native": NativeRGP(NATIVE_LIBRARY, args.threads),
    }
    selected_cases = {case for case, _ in CASES} if args.all_cases else {"tan"}
    if not args.skip_quality:
        native_quality = benchmark_native_quality(
            original,
            native_methods,
            parameters["quality_n"],
            parameters["quality_rank"],
            parameters["trials"],
            parameters["record_every"],
            selected_cases,
        )
        for case in selected_cases:
            for method in native_methods:
                payload["quality"][case][method] = native_quality[case][method]
    if not args.skip_runtime:
        native_results = benchmark_native(
            original,
            native_methods,
            parameters["runtime_n_values"],
            parameters["runtime_rank"],
            parameters["runtime_repetitions"],
            selected_cases,
        )
        for case in selected_cases:
            for method in native_methods:
                payload["runtime"][case][method] = native_results[case][method]
    if not args.skip_rank_scaling:
        payload["rank_scaling"] = benchmark_native_rank_scaling(
            original,
            native_methods,
            parameters["runtime_n_values"],
            (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000),
            3,
        )
    payload["native"] = {
        "threads": args.threads,
        "compiler_flags": "-O3 -ffast-math -march=native",
        "sources": [
            str(path.relative_to(ROOT))
            for path in (CPP_SOURCE, RPLU_CPP_SOURCE, FMM_CPP_SOURCE)
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "loewner_rplu_vs_rgp_native.json"
    with json_path.open("w") as handle:
        json.dump(payload, handle)
    write_csv(payload, args.output_dir / "loewner_rplu_vs_rgp_native.csv")
    if "rank_scaling" in payload:
        write_rank_csv(payload, args.output_dir / "loewner_native_rank_scaling.csv")
    plot_results(payload, args.output_dir)


if __name__ == "__main__":
    main()
