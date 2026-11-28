#!/usr/bin/env python3
"""Reproduce the RPLU, RGP, and FMM2D Loewner comparison."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_loewner_rgp_native import (
    FMM2D_LIBRARY as DEFAULT_FMM2D_LIBRARY,
    NATIVE_LIBRARY,
    ROOT,
    NativeFMM2DRSVD,
    NativeRGP,
    NativeRPLU,
    build_library,
    default_thread_count,
    replay_residuals,
)


TEST_CASES = {
    "tan": (r"$f(z)=\tan(20z^{20})$", 400.0),
    "power": (r"$f(z)=z^{800}$", 800.0),
}

CASE_STYLES = {"tan": "-", "power": (0, (4, 3))}

METHODS = {
    "svd": ("Optimal", "#169B16", "v"),
    "hybrid_rgp_native": ("RGP", "#0875CF", "o"),
    "rplu_native": ("RPLU", "#FF5A00", "s"),
    "fmm2d_native": ("RSVD", "#B000B5", "D"),
}


def case_data(case, n, seed):
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    x = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=n))
    y = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=n))
    if case == "tan":
        root = 20.0
        fx = np.tan(root * np.exp(1j * root * np.angle(x)))
        fy = np.tan(root * np.exp(1j * root * np.angle(y)))
    elif case == "power":
        fx = x ** 800
        fy = y ** 800
    else:
        raise ValueError(f"unknown case: {case}")
    alpha = np.sqrt(max(np.max(np.abs(fx)), np.max(np.abs(fy))))
    return {
        "c": x,
        "q": y,
        "g": np.column_stack((fx / alpha, np.full(n, alpha))),
        "b": np.column_stack((np.full(n, alpha), -fy / alpha)),
    }


def factor_residuals(data, u, singular_values, vh, block_size=128):
    residual_squared = 0.0
    for begin in range(0, len(data["c"]), block_size):
        end = min(begin + block_size, len(data["c"]))
        block = (
            data["g"][begin:end] @ data["b"].T
        ) / (data["c"][begin:end, None] - data["q"][None, :])
        approximation = (
            u[begin:end] * singular_values[None, :]
        ) @ vh
        residual_squared += float(
            np.sum(np.abs(block - approximation) ** 2)
        )
    tail_squared = np.concatenate(
        (np.cumsum(singular_values[::-1] ** 2)[::-1], [0.0])
    )
    return np.sqrt(residual_squared + tail_squared)


def benchmark_fmm_quality(native, data, rank, trials):
    runs = []
    for trial in range(trials):
        print(f"FMM quality trial {trial + 1}/{trials}", flush=True)
        u, singular_values, vh = native(data, rank, 303 + trial)
        runs.append(factor_residuals(data, u, singular_values, vh))
    samples = np.asarray(runs)
    return {
        "mean": samples.mean(axis=0).tolist(),
        "min": samples.min(axis=0).tolist(),
        "max": samples.max(axis=0).tolist(),
        "all": samples.tolist(),
    }


def benchmark_pivot_quality(native, data, rank, trials, record_every):
    runs = []
    for trial in range(trials):
        print(f"pivot quality trial {trial + 1}/{trials}", flush=True)
        rows, columns = native(data, rank, 42 + trial)
        values = replay_residuals(
            data["c"], data["q"], data["g"], data["b"],
            rows, columns, record_every,
        )
        if len(values) < rank + 1:
            values = np.pad(
                values, (0, rank + 1 - len(values)),
                constant_values=values[-1],
            )
        runs.append(values)
    samples = np.asarray(runs)
    return {
        "mean": samples.mean(axis=0).tolist(),
        "min": samples.min(axis=0).tolist(),
        "max": samples.max(axis=0).tolist(),
        "all": samples.tolist(),
    }


def exact_svd_quality(data, rank):
    matrix = (
        data["g"] @ data["b"].T
    ) / (data["c"][:, None] - data["q"][None, :])
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    tail_squared = np.concatenate(
        (np.cumsum(singular_values[::-1] ** 2)[::-1], [0.0])
    )
    residuals = np.sqrt(tail_squared[:rank + 1])
    values = residuals.tolist()
    return {"mean": values, "min": values, "max": values, "all": [values]}


def timed_call(native, data, rank, seed):
    start = time.perf_counter()
    result = native(data, rank, seed)
    elapsed = time.perf_counter() - start
    del result
    return elapsed


def benchmark_runtime(
    methods, data_by_n, rank, pivot_repetitions, fmm_repetitions, warm_seconds
):
    results = {method: [] for method in methods}

    pivot_methods = ("rplu_native", "hybrid_rgp_native")
    warm_n = min(data_by_n, key=lambda n: abs(n - 100000))
    warm_data = data_by_n[warm_n]
    deadline = time.perf_counter() + warm_seconds
    warm_index = 0
    while time.perf_counter() < deadline:
        for method in pivot_methods:
            methods[method](warm_data, rank, 9000 + warm_index)
        warm_index += 1

    for n, data in data_by_n.items():
        samples_by_method = {method: [] for method in pivot_methods}
        for repetition in range(pivot_repetitions):
            order = (
                pivot_methods if repetition % 2 == 0
                else tuple(reversed(pivot_methods))
            )
            for method in order:
                samples_by_method[method].append(
                    timed_call(
                        methods[method], data, rank,
                        202 + repetition,
                    )
                )
        for method in pivot_methods:
            samples = samples_by_method[method]
            best = min(samples)
            results[method].append(
                {
                    "n": n, "rank": rank, "best": best,
                    "median": float(np.median(samples)), "all": samples,
                }
            )
            print(
                f"native runtime: n={n}, rank={rank}, "
                f"{method}={best:.6g}s",
                flush=True,
            )

    first_data = data_by_n[next(iter(data_by_n))]
    fmm_methods = [method for method in methods if method not in pivot_methods]
    for method in fmm_methods:
        methods[method](first_data, min(20, rank), 8000)
    for index, (n, data) in enumerate(data_by_n.items()):
        order = fmm_methods if index % 2 == 0 else list(reversed(fmm_methods))
        for method in order:
            samples = [
                timed_call(methods[method], data, rank, 303 + repetition)
                for repetition in range(fmm_repetitions)
            ]
            best = min(samples)
            results[method].append(
                {
                    "n": n, "rank": rank, "best": best,
                    "median": float(np.median(samples)), "all": samples,
                }
            )
            print(
                f"native runtime: n={n}, rank={rank}, "
                f"{method}={best:.6g}s",
                flush=True,
            )
    return results


def plot_quality(axis, quality):
    """Plot relative residuals and return the lines used in the shared legend."""
    method_handles = {}
    normalizer = quality["rplu_native"]["mean"][0]
    for method, (label, color, marker) in METHODS.items():
        source = method
        if source == "hybrid_rgp_native" and source not in quality:
            source = "rgp_native"
        if source not in quality:
            continue
        values = quality[source]
        mean = np.asarray(values["mean"]) / normalizer
        low = np.asarray(values["min"]) / normalizer
        high = np.asarray(values["max"]) / normalizer
        ranks = np.arange(len(mean))
        (line,) = axis.semilogy(
            ranks, mean, color=color, marker=marker,
            markevery=max(1, len(ranks) // 10), markersize=6.5,
            markerfacecolor="white", markeredgewidth=1.3,
            label=label, zorder=4 if method == "svd" else 3,
        )
        method_handles[method] = line
        if len(values.get("all", ())) > 1:
            axis.fill_between(
                ranks, low, high, color=color, alpha=0.14,
                linewidth=0, zorder=1,
            )
    return method_handles


def plot_runtime(axis, payload):
    """Plot median runtime and the range across repetitions for each case."""
    for case in payload["parameters"]["cases"]:
        runtime = payload["runtime"][case]
        for method, (_, color, marker) in METHODS.items():
            if method == "svd":
                continue
            source = method
            if source == "hybrid_rgp_native" and source not in runtime:
                source = "rgp_native"
            if source not in runtime:
                continue
            dimensions = np.asarray([entry["n"] for entry in runtime[source]])
            seconds = np.asarray([entry["median"] for entry in runtime[source]])
            axis.loglog(
                dimensions, seconds, color=color, marker=marker,
                linestyle=CASE_STYLES[case], markersize=6.5,
                markerfacecolor="white", markeredgewidth=1.3,
                zorder=3,
            )
            low = np.asarray([min(entry["all"]) for entry in runtime[source]])
            high = np.asarray([max(entry["all"]) for entry in runtime[source]])
            axis.fill_between(
                dimensions, low, high, color=color, alpha=0.09,
                linewidth=0, zorder=1,
            )


def write_keynote_panels(payload, output_dir):
    """Write individual error panels and the runtime panel."""
    for case in payload["parameters"]["cases"]:
        fig, axis = plt.subplots(figsize=(5.4, 4.59))
        plot_quality(axis, payload["quality"][case])
        axis.grid(True, which="major", color="#B8B8B8", alpha=0.45)
        axis.grid(True, which="minor", color="#D8D8D8", alpha=0.25)
        axis.tick_params(labelsize=26)
        axis.set_xlim(0, payload["parameters"]["quality_rank"])
        left_margin = 0.22 if case == "tan" else 0.16
        fig.subplots_adjust(
            left=left_margin, right=0.90, bottom=0.14, top=0.985,
        )
        fig.savefig(
            output_dir / f"error_{case}.png", dpi=300, transparent=True,
        )
        plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.77, 5.61))
    plot_runtime(axis, payload)
    axis.grid(True, which="major", color="#B8B8B8", alpha=0.45)
    axis.grid(True, which="minor", color="#D8D8D8", alpha=0.25)
    axis.tick_params(labelsize=24)
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.14, top=0.985)
    fig.savefig(
        output_dir / "timing_combined.png", dpi=300, transparent=True,
    )
    plt.close(fig)


def plot_results(payload, output_dir, output_stem):
    """Write the finished three-panel manuscript figure."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 22,
        "axes.labelsize": 26,
        "axes.titlesize": 27,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 24,
        "lines.linewidth": 2.7,
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
    })
    cases = payload["parameters"]["cases"]
    if cases != ["tan", "power"]:
        raise ValueError("the manuscript figure requires the tan and power cases")

    fig = plt.figure(figsize=(18.0, 8.0))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.0, 1.0, 1.28),
        left=0.065, right=0.985, bottom=0.22, top=0.82, wspace=0.23,
    )
    axes = [fig.add_subplot(grid[0, column]) for column in range(3)]
    method_handles = {}

    for column, case in enumerate(cases):
        axis = axes[column]
        method_handles.update(plot_quality(axis, payload["quality"][case]))
        axis.set_title(TEST_CASES[case][0], pad=10)
        axis.set_xlabel(r"Rank $k$")
        axis.grid(True, which="major", color="#B8B8B8", alpha=0.45)
        axis.grid(True, which="minor", color="#D8D8D8", alpha=0.25)
        axis.set_xlim(0, payload["parameters"]["quality_rank"])
        if column == 0:
            axis.set_ylabel(
                r"$\|A-\widehat{A}_k\|_F/\|A\|_F$"
            )

    runtime_axis = axes[2]
    plot_runtime(runtime_axis, payload)

    runtime_axis.set_xlabel(r"Dimension $n$")
    runtime_axis.set_ylabel("Wall-clock time (s)")
    runtime_axis.grid(True, which="major", color="#B8B8B8", alpha=0.45)
    runtime_axis.grid(True, which="minor", color="#D8D8D8", alpha=0.25)
    runtime_axis.legend(
        [
            plt.Line2D([], [], color="black", linestyle=CASE_STYLES["tan"]),
            plt.Line2D([], [], color="black", linestyle=CASE_STYLES["power"]),
        ],
        [TEST_CASES["tan"][0], TEST_CASES["power"][0]],
        loc="upper left", frameon=False, handlelength=2.4,
    )

    reference_case = payload["runtime"]["tan"]
    rplu_entries = reference_case["rplu_native"]
    fmm_entries = reference_case["fmm2d_native"]
    reference_index = min(
        range(len(rplu_entries)),
        key=lambda index: abs(rplu_entries[index]["n"] - 500_000),
    )
    x_reference = rplu_entries[reference_index]["n"]
    y_low = rplu_entries[reference_index]["median"]
    y_high = fmm_entries[reference_index]["median"]
    speedup = y_high / y_low
    runtime_axis.plot(
        [x_reference, x_reference], [y_low, y_high], color="black", lw=2.0,
        zorder=5,
    )
    cap = 0.07
    runtime_axis.plot(
        [x_reference * (1 - cap), x_reference * (1 + cap)],
        [y_low, y_low], color="black", lw=2.0, zorder=5,
    )
    runtime_axis.plot(
        [x_reference * (1 - cap), x_reference * (1 + cap)],
        [y_high, y_high], color="black", lw=2.0, zorder=5,
    )
    runtime_axis.text(
        x_reference * 0.88, y_high * 1.35,
        rf"$\sim${10 * round(speedup / 10):.0f}$\times$ speedup",
        ha="right", va="bottom", fontsize=21,
    )

    ordered_methods = ("svd", "hybrid_rgp_native", "rplu_native", "fmm2d_native")
    fig.legend(
        [method_handles[method] for method in ordered_methods],
        [METHODS[method][0] for method in ordered_methods],
        ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.985),
        frameon=False, columnspacing=2.2, handletextpad=0.55,
        markerscale=1.2,
    )
    separator_x = 0.645
    fig.add_artist(
        plt.Line2D(
            [separator_x, separator_x], [0.18, 0.86],
            transform=fig.transFigure, color="black", linestyle=(0, (2, 2)),
            linewidth=1.6,
        )
    )
    fig.text(
        0.345, 0.075,
        rf"(a) Low-rank approximation experiments "
        rf"($n={payload['parameters']['quality_n']}$)",
        ha="center", fontsize=25,
    )
    fig.text(
        0.81, 0.075,
        rf"(b) Scaling experiment "
        rf"($k={payload['parameters']['runtime_rank']}$)",
        ha="center", fontsize=25,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        options = {"dpi": 300} if suffix == "png" else {}
        fig.savefig(
            output_dir / f"{output_stem}.{suffix}", **options,
        )
    plt.close(fig)
    write_keynote_panels(payload, output_dir)


def write_csv(payload, path):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("case", "n", "rank", "method", "best_seconds", "median_seconds")
        )
        for case, runtime in payload["runtime"].items():
            for method, entries in runtime.items():
                for entry in entries:
                    writer.writerow(
                        (
                            case, entry["n"], entry["rank"], method,
                            entry["best"], entry["median"],
                        )
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "generated_figs/cauchy_comp_fmm2d",
    )
    parser.add_argument(
        "--output-stem", default="cauchy_comp_fmm2d"
    )
    parser.add_argument(
        "--results", type=Path,
        help="read benchmark data from this JSON file",
    )
    parser.add_argument(
        "--plot-only", action="store_true",
        help="regenerate the figure from existing JSON data",
    )
    parser.add_argument("--threads", type=int, default=default_thread_count())
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-quality", action="store_true")
    parser.add_argument("--skip-runtime", action="store_true")
    parser.add_argument("--quality-trials", type=int, default=10)
    parser.add_argument("--fmm-quality-trials", type=int, default=1)
    parser.add_argument("--runtime-repetitions", type=int, default=5)
    parser.add_argument("--fmm-repetitions", type=int, default=1)
    parser.add_argument("--fmm-batch-size", type=int, default=55)
    parser.add_argument(
        "--fmm2d-library", type=Path, default=DEFAULT_FMM2D_LIBRARY,
    )
    parser.add_argument("--warm-seconds", type=float, default=5.0)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))

    parameters = {
        "cases": list(TEST_CASES),
        "quality_n": 2000,
        "quality_rank": 1000,
        "quality_record_every": 10,
        "quality_trials": args.quality_trials,
        "fmm_quality_trials": args.fmm_quality_trials,
        "runtime_n_values": [1000, 5000, 10000, 50000, 100000, 500000, 1000000],
        "runtime_rank": 100,
        "pivot_runtime_repetitions": args.runtime_repetitions,
        "fmm_runtime_repetitions": args.fmm_repetitions,
        "warm_seconds": args.warm_seconds,
        "fmm_precision": 5,
        "fmm_oversampling": 10,
        "fmm_power_iterations": 0,
        "fmm2d_library": args.fmm2d_library.name,
        "fmm_batch_size": args.fmm_batch_size,
        "threads": args.threads,
    }
    output_path = args.results or args.output_dir / f"{args.output_stem}.json"
    payload = {"parameters": parameters}
    if output_path.exists():
        with output_path.open() as handle:
            payload.update(json.load(handle))
        if not args.plot_only:
            payload["parameters"] = parameters
    elif args.plot_only:
        parser.error(f"results file not found: {output_path}")

    if args.plot_only:
        plot_results(payload, args.output_dir, args.output_stem)
        return

    if not args.skip_build:
        build_library()

    methods = {
        "rplu_native": NativeRPLU(NATIVE_LIBRARY, args.threads),
        "hybrid_rgp_native": NativeRGP(
            NATIVE_LIBRARY, args.threads, "loewner_hybrid_rgp_native"
        ),
    }
    methods["fmm2d_native"] = NativeFMM2DRSVD(
        NATIVE_LIBRARY, args.fmm2d_library, args.fmm_batch_size
    )
    if not args.skip_quality:
        payload["quality"] = {}
        for case in parameters["cases"]:
            data = case_data(case, parameters["quality_n"], 42)
            payload["quality"][case] = {
                method: benchmark_pivot_quality(
                    methods[method], data, parameters["quality_rank"],
                    args.quality_trials, parameters["quality_record_every"],
                )
                for method in ("rplu_native", "hybrid_rgp_native")
            }
            for method in methods:
                if method in ("rplu_native", "hybrid_rgp_native"):
                    continue
                payload["quality"][case][method] = benchmark_fmm_quality(
                    methods[method], data,
                    parameters["quality_rank"], args.fmm_quality_trials,
                )
            payload["quality"][case]["svd"] = exact_svd_quality(
                data, parameters["quality_rank"]
            )

    if not args.skip_runtime:
        payload["runtime"] = {}
        for case in parameters["cases"]:
            print(f"runtime case: {case}", flush=True)
            rng = np.random.default_rng(17)
            data_by_n = {
                n: case_data(case, n, rng)
                for n in parameters["runtime_n_values"]
            }
            payload["runtime"][case] = benchmark_runtime(
                methods, data_by_n, parameters["runtime_rank"],
                args.runtime_repetitions,
                args.fmm_repetitions, args.warm_seconds,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(payload, handle)
    write_csv(
        payload, args.output_dir / f"{args.output_stem}_runtime.csv"
    )
    plot_results(payload, args.output_dir, args.output_stem)


if __name__ == "__main__":
    main()
