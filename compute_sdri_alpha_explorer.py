#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import zarr
from tqdm import tqdm

import compute_sdri_variance as var_sdri


SCALES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
ALPHAS = [round(0.1 * i, 1) for i in range(1, 20)]  # 0.1 ... 1.9
SIGNAL_THRESHOLD = 1e-2
DATASETS = {
    "Temperature": {"dir": "data/temperature", "var_name": "temperature", "short": "temp"},
    "Precipitation": {"dir": "data/precipitation", "var_name": "precipitation", "short": "precip"},
    "Humidity": {"dir": "data/humidity", "var_name": "humidity", "short": "humidity"},
}


def _configure_matplotlib_backend(no_ui: bool) -> str:
    if no_ui:
        matplotlib.use("Agg", force=True)
        return matplotlib.get_backend()

    # Prefer interactive backends for slider UI.
    for backend in ("TkAgg", "QtAgg", "Qt5Agg", "WXAgg"):
        try:
            matplotlib.use(backend, force=True)
            return matplotlib.get_backend()
        except Exception:
            continue
    # Fallback (non-interactive) so script still runs.
    matplotlib.use("Agg", force=True)
    return matplotlib.get_backend()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Explore spectral SDRI as a function of alpha.")
    p.add_argument("--n-samples", type=int, default=256, dest="n_samples")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stats-path", default="processed/stats.json", dest="stats_path")
    p.add_argument("--output-dir", default="results/recoverability", dest="output_dir")
    p.add_argument("--csv-path", default="results/recoverability/sdri_alpha_values.csv", dest="csv_path")
    p.add_argument("--default-alpha", type=float, default=1.0, dest="default_alpha")
    p.add_argument("--no-ui", action="store_true", dest="no_ui")
    return p.parse_args()


def _radial_bin_setup(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    cy, cx = h // 2, w // 2
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    n_bins = min(h, w) // 2
    edges = np.linspace(0.0, float(n_bins), n_bins + 1)
    rbin = np.digitize(r.ravel(), edges) - 1
    rbin = np.clip(rbin, 0, n_bins - 1)
    counts = np.bincount(rbin, minlength=n_bins).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    return rbin, counts


def radial_psd(field: np.ndarray, rbin: np.ndarray, counts: np.ndarray) -> np.ndarray:
    h, w = field.shape
    wy = np.hanning(h)
    wx = np.hanning(w)
    window = np.outer(wy, wx).astype(np.float32)
    fwin = (field * window).astype(np.float32, copy=False)
    spec = np.fft.fftshift(np.fft.fft2(fwin))
    power2d = (np.abs(spec) ** 2) / float(h * w)
    sums = np.bincount(rbin, weights=power2d.ravel(), minlength=counts.size).astype(np.float64)
    return sums / counts


def _open_var_array(store_path: Path, var_name: str):
    sp = Path(store_path)
    if (sp / ".zarray").exists():
        return zarr.open(str(sp), mode="r")
    grp = zarr.open_group(str(store_path), mode="r")
    if var_name in grp:
        return grp[var_name]
    raise KeyError(f"Variable '{var_name}' not found in {store_path}")


def compute_dataset_psd_means(
    sample_refs: list[tuple[Path, int]],
    var_name: str,
    var_short: str,
    stats: dict[str, dict[str, float]],
    rbin: np.ndarray,
    counts: np.ndarray,
    *,
    already_normalized: bool = False,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    cache: dict[Path, zarr.Array] = {}
    sy_sum: np.ndarray | None = None
    sx_sum: dict[int, np.ndarray] = {s: None for s in SCALES}  # type: ignore[assignment]

    for store, idx in tqdm(sample_refs, desc=f"{var_short} PSD", leave=False):
        if store not in cache:
            cache[store] = _open_var_array(store, var_name)
        y_raw = np.asarray(cache[store][idx], dtype=np.float32)
        y_n = var_sdri.frame_to_model_space(
            y_raw, var_short, stats, already_normalized=already_normalized
        )
        sy = radial_psd(y_n, rbin=rbin, counts=counts)
        if sy_sum is None:
            sy_sum = np.zeros_like(sy)
            for s in SCALES:
                sx_sum[s] = np.zeros_like(sy)
        sy_sum += sy
        for s in SCALES:
            x_s = var_sdri.make_lr_bicubic_safe(y_n, s, var_short)
            sx_sum[s] += radial_psd(x_s, rbin=rbin, counts=counts)

    if sy_sum is None:
        raise RuntimeError("No PSD computed; empty sample set.")
    n = float(len(sample_refs))
    sy_mean = sy_sum / n
    sx_means = {s: sx_sum[s] / n for s in SCALES}
    return sy_mean, sx_means


def compute_sdri_for_alpha(
    sy: np.ndarray,
    sx_map: dict[int, np.ndarray],
    n_k: np.ndarray,
    alpha: float,
    signal_threshold: float = SIGNAL_THRESHOLD,
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    peak = float(np.max(sy))
    if peak <= 0.0:
        d0 = {s: 0.0 for s in SCALES}
        r1 = {s: 1.0 for s in SCALES}
        return d0, d0.copy(), r1

    mask = sy >= (signal_threshold * peak)
    if not np.any(mask):
        mask[int(np.argmax(sy))] = True

    w = np.power(n_k[mask], alpha)
    s_collapse = sx_map[256]
    den = float(np.sum(w * (sy[mask] - s_collapse[mask])))
    if abs(den) <= 1e-20:
        den = 1e-20

    d_num: dict[int, float] = {}
    d_den: dict[int, float] = {}
    sdri: dict[int, float] = {}
    for s in SCALES:
        num = float(np.sum(w * (sx_map[s][mask] - s_collapse[mask])))
        val = float(np.clip(1.0 - (num / den), 0.0, 1.0))
        if s == 1:
            val = 1.0
            num = 0.0
        if s == 256:
            val = 0.0
            num = den
        d_num[s] = num
        d_den[s] = den
        sdri[s] = val
    return d_num, d_den, sdri


def build_alpha_tables(
    psd_data: dict[str, dict[str, object]],
    variance_results: dict[str, dict[str, list[float] | float]],
) -> dict[float, dict[str, dict[str, list[float] | float]]]:
    out: dict[float, dict[str, dict[str, list[float] | float]]] = {}
    for alpha in ALPHAS:
        alpha_results: dict[str, dict[str, list[float] | float]] = {}
        for name in DATASETS:
            sy = psd_data[name]["S_Y"]  # type: ignore[index]
            sx = psd_data[name]["S_X"]  # type: ignore[index]
            n_k = psd_data[name]["n_k"]  # type: ignore[index]
            d_num, d_den, sdri = compute_sdri_for_alpha(sy, sx, n_k, alpha=alpha)
            alpha_results[name] = {
                "Dist_num": [d_num[s] for s in SCALES],
                "Dist_den": [d_den[s] for s in SCALES],
                "SDRI_spec": [sdri[s] for s in SCALES],
                "SDRI_var": variance_results[name]["SDRI"],  # type: ignore[index]
            }
        out[alpha] = alpha_results
    return out


def write_csv(path: Path, alpha_tables: dict[float, dict[str, dict[str, list[float] | float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "alpha",
                "variable",
                "scale",
                "S_s_minus_S_collapse_weighted",
                "S_y_minus_S_collapse_weighted",
                "SDRI_spectral",
                "SDRI_variance",
            ]
        )
        for alpha in ALPHAS:
            rows = alpha_tables[alpha]
            for name in DATASETS:
                d_num = rows[name]["Dist_num"]  # type: ignore[index]
                d_den = rows[name]["Dist_den"]  # type: ignore[index]
                s_spec = rows[name]["SDRI_spec"]  # type: ignore[index]
                s_var = rows[name]["SDRI_var"]  # type: ignore[index]
                for i, s in enumerate(SCALES):
                    writer.writerow(
                        [
                            f"{alpha:.1f}",
                            name,
                            s,
                            f"{float(d_num[i]):.8f}",
                            f"{float(d_den[i]):.8f}",
                            f"{float(s_spec[i]):.8f}",
                            f"{float(s_var[i]):.8f}",
                        ]
                    )


def _nearest_alpha(alpha: float) -> float:
    return min(ALPHAS, key=lambda a: abs(a - alpha))


def plot_interactive(
    alpha_tables: dict[float, dict[str, dict[str, list[float] | float]]],
    default_alpha: float,
    output_dir: Path,
) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    from matplotlib.widgets import Slider

    x = np.asarray(SCALES, dtype=float)
    specs = [
        ("Temperature", "tab:blue", "o"),
        ("Precipitation", "tab:orange", "s"),
        ("Humidity", "tab:green", "^"),
    ]
    a0 = _nearest_alpha(default_alpha)

    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(bottom=0.18)

    var_lines = {}
    spec_lines = {}
    for name, color, marker in specs:
        y_var = np.asarray(alpha_tables[a0][name]["SDRI_var"], dtype=float)  # type: ignore[index]
        y_spec = np.asarray(alpha_tables[a0][name]["SDRI_spec"], dtype=float)  # type: ignore[index]
        var_lines[name], = ax.plot(x, y_var, color=color, linestyle="-", linewidth=2, label=f"{name} variance")
        spec_lines[name], = ax.plot(x, y_spec, color=color, linestyle="--", marker=marker, linewidth=2, label=f"{name} spectral")

    ax.set_xscale("log", base=2)
    ax.set_xticks(SCALES)
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Scaling factor")
    ax.set_ylabel("SDRI")
    title = ax.set_title(f"SDRI explorer (alpha={a0:.1f}) - variance solid, spectral dashed")
    ax.legend(loc="best", ncol=2, fontsize=8)

    slider_ax = fig.add_axes([0.15, 0.06, 0.70, 0.04])
    slider = Slider(
        ax=slider_ax,
        label="alpha",
        valmin=0.1,
        valmax=1.9,
        valinit=a0,
        valstep=0.1,
    )

    def _update(val: float) -> None:
        a = _nearest_alpha(float(val))
        for name, _, _ in specs:
            spec_lines[name].set_ydata(np.asarray(alpha_tables[a][name]["SDRI_spec"], dtype=float))  # type: ignore[index]
        title.set_text(f"SDRI explorer (alpha={a:.1f}) - variance solid, spectral dashed")
        fig.canvas.draw_idle()

    slider.on_changed(_update)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "sdri_alpha_ui_default.png", dpi=200)
    plt.show()


def main() -> None:
    args = parse_args()
    backend = _configure_matplotlib_backend(no_ui=args.no_ui)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = var_sdri.load_stats(Path(args.stats_path))
    rbin, counts = _radial_bin_setup(512, 512)
    n_k = counts.copy()

    psd_data: dict[str, dict[str, object]] = {}
    variance_results: dict[str, dict[str, list[float] | float]] = {}

    for i, (name, info) in enumerate(DATASETS.items()):
        refs = var_sdri.load_samples(info["dir"], info["var_name"], args.n_samples, args.seed + i)
        sy_mean, sx_means = compute_dataset_psd_means(
            sample_refs=refs,
            var_name=info["var_name"],
            var_short=info["short"],
            stats=stats,
            rbin=rbin,
            counts=counts,
        )
        psd_data[name] = {"S_Y": sy_mean, "S_X": sx_means, "n_k": n_k}
        var_res, var_y, sdri_var = var_sdri.compute_var_stats(
            refs,
            info["var_name"],
            info["short"],
            SCALES,
            stats,
        )
        variance_results[name] = {
            "Var_res": [var_res[s] for s in SCALES],
            "Var_Y": var_y,
            "SDRI": [sdri_var[s] for s in SCALES],
        }

    alpha_tables = build_alpha_tables(psd_data=psd_data, variance_results=variance_results)
    csv_path = Path(args.csv_path)
    write_csv(csv_path, alpha_tables)
    print(f"Saved CSV: {csv_path.resolve()}")
    print(f"Matplotlib backend: {backend}")

    if args.no_ui:
        print("UI disabled (--no-ui).")
        return
    plot_interactive(alpha_tables=alpha_tables, default_alpha=args.default_alpha, output_dir=output_dir)


if __name__ == "__main__":
    main()
