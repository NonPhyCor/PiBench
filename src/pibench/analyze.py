import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAX_SENSOR_ERROR_RATE = 0.05
GROUP_COLS = ["backend", "model_name", "precision", "num_threads", "tag"]
AGG_METRICS = [
    "throughput_per_sec",
    "latency_mean_ms",
    "latency_p95_ms",
    "ttft_mean_ms",
    "avg_power_w",
    "peak_power_w",
    "p_dyn_w",
    "total_energy_j",
    "dyn_energy_j",
    "energy_per_unit_total",
    "energy_per_unit_dyn",
    "edp",
    "thermal_slew_c_per_s",
    "throttle_onset_s",
    "peak_temp_c",
    "peak_ram_mb",
    "peak_swap_mb",
]

def main() -> None:
    parser = argparse.ArgumentParser(description="PiBench research analytics & figure generator")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper_artifacts"))
    parser.add_argument("--idle-tag", type=str, default="active_cooler")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_all_runs(args.results_dir)
    p_idle, t_ambient = extract_idle_baseline(runs, args.idle_tag)
    run_metrics = [compute_run_metrics(r["summary"], r["telemetry"], p_idle) for r in runs]
    agg_df = aggregate_configs(run_metrics)
    delta_df = compute_quantization_deltas(agg_df)

    export_tables(agg_df, delta_df, args.out_dir)
    generate_paper_figures(runs, agg_df, args.out_dir, p_idle=p_idle)

    print(f"Analyzed {len(runs)} runs | P_idle={p_idle:.3f} W | T_ambient={t_ambient:.2f} C")
    print(f"Artifacts written to {args.out_dir}")

def load_all_runs(results_dir: Path) -> list[dict]:
    """Load valid (summary.json, telemetry.csv) pairs from results_dir."""
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    runs: list[dict] = []
    for run_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        summary_path = run_dir / "summary.json"
        csv_path = run_dir / "telemetry.csv"
        if not summary_path.exists() or not csv_path.exists():
            print(f"Skipping {run_dir.name}: missing summary.json or telemetry.csv")
            continue

        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"Skipping {run_dir.name}: failed to load ({e})")
            continue

        if df.empty:
            print(f"Skipping {run_dir.name}: empty telemetry.csv")
            continue

        tel_sum = summary.get("telemetry_summary", {})
        sample_count = tel_sum.get("sample_count", len(df))
        sensor_errors = tel_sum.get("sensor_errors", 0)
        error_rate = (sensor_errors / sample_count) if sample_count > 0 else 1.0

        if "sensor_ok" in df.columns:
            bad_ratio = 1.0 - df["sensor_ok"].astype(bool).mean()
            error_rate = max(error_rate, float(bad_ratio))

        if error_rate > MAX_SENSOR_ERROR_RATE:
            print(f"Excluding {run_dir.name}: high sensor error rate ({error_rate:.1%})")
            continue

        runs.append({"run_dir": run_dir, "summary": summary, "telemetry": df})

    return runs

def extract_idle_baseline(runs: list[dict], tag: str) -> tuple[float, float]:
    """Return mean (P_idle_W, T_ambient_C) from idle runs matching tag."""
    idle_runs = [
        r for r in runs
        if r["summary"].get("workload_meta", {}).get("backend") == "idle"
        and r["summary"].get("tag") == tag
    ]
    if not idle_runs:
        raise ValueError(f"No valid idle baseline runs found for tag={tag!r}")

    p_vals = [float(r["telemetry"]["power_w"].mean()) for r in idle_runs]
    t_vals = [float(r["telemetry"]["temperature_c"].mean()) for r in idle_runs]
    return float(np.mean(p_vals)), float(np.mean(t_vals))

def _trapezoid_integral(y: np.ndarray, t: np.ndarray) -> float:
    """Compute trapezoidal integral of y over timestamps t."""
    if len(t) < 2:
        return 0.0
    dt = np.diff(t)
    valid = dt > 0
    return float(np.sum(0.5 * (y[:-1][valid] + y[1:][valid]) * dt[valid]))


def compute_run_metrics(summary: dict, df_telemetry: pd.DataFrame, p_idle: float) -> dict:
    """Compute energy, thermal, throttling, and memory metrics for a single run."""
    df = df_telemetry.sort_values("timestamp").reset_index(drop=True)
    meta = summary.get("workload_meta", {})
    stats = summary.get("workload_stats", {})

    backend = meta.get("backend", "unknown")
    t = df["timestamp"].to_numpy(dtype=float)
    p = df["power_w"].to_numpy(dtype=float)
    p_dyn_series = np.maximum(0.0, p - p_idle)

    e_total_j = _trapezoid_integral(p, t)
    e_dyn_j = _trapezoid_integral(p_dyn_series, t)
    p_avg_w = float(np.mean(p))
    p_peak_w = float(np.max(p))
    p_dyn_w = max(0.0, p_avg_w - p_idle)

    # Energy per unit work: mJ/inference for tflite, J/token for ollama
    n_units = stats.get("work_units_completed") or 0
    l_mean_ms = stats.get("latency_mean_ms")
    scale = 1000.0 if backend == "tflite" else 1.0
    unit_label = "mJ/inference" if backend == "tflite" else ("J/token" if backend == "ollama" else "J/unit")

    if backend in ("tflite", "ollama") and n_units > 0:
        e_unit_total = (e_total_j / n_units) * scale
        e_unit_dyn = (e_dyn_j / n_units) * scale
        edp = (e_unit_total * l_mean_ms) if l_mean_ms is not None else None
    else:
        e_unit_total = None
        e_unit_dyn = None
        edp = None

    # Thermal slew rate (dT/dt in C/s) over initial t in [0, 30] s
    win = df[df["elapsed_s"] <= 30.0]
    if len(win) >= 2 and win["elapsed_s"].nunique() >= 2:
        slew_c_per_s = float(np.polyfit(win["elapsed_s"].to_numpy(dtype=float), win["temperature_c"].to_numpy(dtype=float), 1)[0])
    else:
        slew_c_per_s = None

    # Throttle onset time (first elapsed_s where throttled_now or avg_clock_mhz < 2350.0)
    is_throttled = df["throttled_now"].map(lambda v: str(v).strip().lower() == "true")
    low_clock = df["avg_clock_mhz"].astype(float) < 2350.0
    throttled_rows = df[is_throttled | low_clock]
    throttle_onset_s = float(throttled_rows["elapsed_s"].iloc[0]) if not throttled_rows.empty else None

    return {
        "run_id": summary.get("run_id"),
        "tag": summary.get("tag"),
        "repeat_index": summary.get("repeat_index"),
        "backend": backend,
        "model_name": meta.get("model_name"),
        "category": meta.get("category"),
        "precision": meta.get("precision"),
        "num_threads": meta.get("num_threads"),
        "throughput_per_sec": stats.get("throughput_per_sec"),
        "latency_mean_ms": l_mean_ms,
        "latency_p95_ms": stats.get("latency_p95_ms"),
        "ttft_mean_ms": stats.get("ttft_mean_ms"),
        "work_units_completed": n_units,
        "avg_power_w": p_avg_w,
        "peak_power_w": p_peak_w,
        "p_dyn_w": p_dyn_w,
        "total_energy_j": e_total_j,
        "dyn_energy_j": e_dyn_j,
        "energy_per_unit_total": e_unit_total,
        "energy_per_unit_dyn": e_unit_dyn,
        "energy_unit_label": unit_label,
        "edp": edp,
        "thermal_slew_c_per_s": slew_c_per_s,
        "throttle_onset_s": throttle_onset_s,
        "peak_temp_c": float(df["temperature_c"].max()),
        "peak_ram_mb": float(df["ram_used_mb"].max()),
        "peak_swap_mb": float(df["swap_used_mb"].max()),
    }

def _base_model_name(model_name: str) -> str:
    """Strip precision suffixes so FP32/INT8 and Q8_0/Q4_K_M variants pair cleanly."""
    name = str(model_name)
    for suffix in ("_fp32", "_int8", "_q8_0", "_q4km", "_q4_k_m"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def aggregate_configs(run_metrics: list[dict]) -> pd.DataFrame:
    """Group runs by configuration and compute mean and +/-1 sigma std dev."""
    df = pd.DataFrame(run_metrics)
    if df.empty:
        return df

    grouped = df.groupby(GROUP_COLS, dropna=False)
    rows: list[dict] = []
    for keys, g in grouped:
        row = dict(zip(GROUP_COLS, keys))
        row["base_model"] = _base_model_name(row["model_name"])
        row["category"] = g["category"].iloc[0]
        row["energy_unit_label"] = g["energy_unit_label"].iloc[0]
        row["repeats"] = len(g)

        for col in AGG_METRICS:
            vals = pd.to_numeric(g[col], errors="coerce").dropna()
            if vals.empty:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
            else:
                row[f"{col}_mean"] = float(vals.mean())
                row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


def _pct_reduction(baseline: float, quantized: float) -> float:
    if pd.isna(baseline) or pd.isna(quantized) or baseline == 0:
        return np.nan
    return float(((baseline - quantized) / baseline) * 100.0)


def compute_quantization_deltas(agg_df: pd.DataFrame) -> pd.DataFrame:
    """Pair FP32 vs INT8 and Q8_0 vs Q4_K_M for the same base model and compute % reductions."""
    if agg_df.empty:
        return pd.DataFrame()

    pairs = [("FP32", "INT8"), ("Q8_0", "Q4_K_M")]
    delta_rows: list[dict] = []

    for (backend, base_model, threads, tag), g in agg_df.groupby(
        ["backend", "base_model", "num_threads", "tag"], dropna=False
    ):
        by_prec = {str(r["precision"]).upper(): r for _, r in g.iterrows()}
        for high_p, low_p in pairs:
            if high_p in by_prec and low_p in by_prec:
                hi, lo = by_prec[high_p], by_prec[low_p]
                delta_rows.append({
                    "backend": backend,
                    "base_model": base_model,
                    "num_threads": threads,
                    "tag": tag,
                    "comparison": f"{high_p} -> {low_p}",
                    "latency_reduction_pct": _pct_reduction(hi["latency_mean_ms_mean"], lo["latency_mean_ms_mean"]),
                    "peak_power_reduction_pct": _pct_reduction(hi["peak_power_w_mean"], lo["peak_power_w_mean"]),
                    "ram_reduction_pct": _pct_reduction(hi["peak_ram_mb_mean"], lo["peak_ram_mb_mean"]),
                    "energy_per_unit_reduction_pct": _pct_reduction(
                        hi["energy_per_unit_total_mean"], lo["energy_per_unit_total_mean"]
                    ),
                })

    return pd.DataFrame(delta_rows)

def _fmt_mean_std(mean_val: float, std_val: float, decimals: int = 2, latex: bool = False) -> str:
    if pd.isna(mean_val):
        return "--"
    pm = r" $\pm$ " if latex else " ± "
    s = 0.0 if pd.isna(std_val) else std_val
    return f"{mean_val:.{decimals}f}{pm}{s:.{decimals}f}"


def _tex_escape(text: object) -> str:
    s = str(text)
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def export_tables(agg_df: pd.DataFrame, delta_df: pd.DataFrame, out_dir: Path) -> None:
    """Write results_table.md and Overleaf-ready booktabs results_table.tex."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Markdown Table ---
    md_lines = [
        "# PiBench Aggregated Results",
        "",
        "| Backend | Model | Prec | Threads | Tag | Throughput (/s) | Latency (ms) | Avg Power (W) | Peak Power (W) | Energy/Unit | Peak RAM (MB) | Peak Temp (C) |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in agg_df.iterrows():
        unit_str = _fmt_mean_std(r["energy_per_unit_total_mean"], r["energy_per_unit_total_std"], 2, latex=False)
        if unit_str != "--":
            unit_str += f" ({r['energy_unit_label']})"
        md_lines.append(
            f"| {r['backend']} | {r['model_name']} | {r['precision']} | {int(r['num_threads'])} | {r['tag']} | "
            f"{_fmt_mean_std(r['throughput_per_sec_mean'], r['throughput_per_sec_std'], 2)} | "
            f"{_fmt_mean_std(r['latency_mean_ms_mean'], r['latency_mean_ms_std'], 2)} | "
            f"{_fmt_mean_std(r['avg_power_w_mean'], r['avg_power_w_std'], 2)} | "
            f"{_fmt_mean_std(r['peak_power_w_mean'], r['peak_power_w_std'], 2)} | "
            f"{unit_str} | "
            f"{_fmt_mean_std(r['peak_ram_mb_mean'], r['peak_ram_mb_std'], 1)} | "
            f"{_fmt_mean_std(r['peak_temp_c_mean'], r['peak_temp_c_std'], 1)} |"
        )

    if not delta_df.empty:
        md_lines += [
            "",
            "## Quantization Reductions (%)",
            "",
            "| Base Model | Comparison | Threads | Tag | Latency Red. (%) | Peak Power Red. (%) | RAM Red. (%) | Energy/Unit Red. (%) |",
            "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |",
        ]
        for _, d in delta_df.iterrows():
            md_lines.append(
                f"| {d['base_model']} | {d['comparison']} | {int(d['num_threads'])} | {d['tag']} | "
                f"{d['latency_reduction_pct']:.1f}% | {d['peak_power_reduction_pct']:.1f}% | "
                f"{d['ram_reduction_pct']:.1f}% | {d['energy_per_unit_reduction_pct']:.1f}% |"
            )

    (out_dir / "results_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # --- 2. LaTeX Booktabs Table ---
    tex_lines = [
        "% Requires \\usepackage{booktabs}",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{PiBench Performance, Power, and Energy Summary on Raspberry Pi 5 (Mean $\pm$ Std).}",
        r"\label{tab:pibench_results}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model & Prec & Thr & Throughput (/s) & Latency (ms) & Avg Power (W) & Energy/Unit & Peak Temp ($^\circ$C) \\",
        r"\midrule",
    ]
    for _, r in agg_df.iterrows():
        tex_lines.append(
            f"{_tex_escape(r['model_name'])} & {_tex_escape(r['precision'])} & {int(r['num_threads'])} & "
            f"{_fmt_mean_std(r['throughput_per_sec_mean'], r['throughput_per_sec_std'], 2, latex=True)} & "
            f"{_fmt_mean_std(r['latency_mean_ms_mean'], r['latency_mean_ms_std'], 2, latex=True)} & "
            f"{_fmt_mean_std(r['avg_power_w_mean'], r['avg_power_w_std'], 2, latex=True)} & "
            f"{_fmt_mean_std(r['energy_per_unit_total_mean'], r['energy_per_unit_total_std'], 2, latex=True)} & "
            f"{_fmt_mean_std(r['peak_temp_c_mean'], r['peak_temp_c_std'], 1, latex=True)} \\\\"
        )
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]

    if not delta_df.empty:
        tex_lines += [
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Quantization Percentage Reductions (Baseline $\rightarrow$ Quantized).}",
            r"\label{tab:quant_deltas}",
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            r"Model & Pair & Lat. (\%) & Peak Pwr (\%) & RAM (\%) & Energy/Unit (\%) \\",
            r"\midrule",
        ]
        for _, d in delta_df.iterrows():
            comp_tex = _tex_escape(d["comparison"]).replace("-&gt;", r"$\rightarrow$").replace("->", r"$\rightarrow$")
            tex_lines.append(
                f"{_tex_escape(d['base_model'])} & {comp_tex} & "
                f"{d['latency_reduction_pct']:.1f} & {d['peak_power_reduction_pct']:.1f} & "
                f"{d['ram_reduction_pct']:.1f} & {d['energy_per_unit_reduction_pct']:.1f} \\\\"
            )
        tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    (out_dir / "results_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_paper_figures(
    runs: list[dict],
    agg_df: pd.DataFrame,
    out_dir: Path,
    p_idle: float | None = None,
) -> None:
    """Generate Fig 1-4 in both vector PDF and 300 DPI PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10, "legend.fontsize": 8})

    if p_idle is None:
        idle_rows = agg_df[agg_df["backend"] == "idle"]
        p_idle = float(idle_rows["avg_power_w_mean"].mean()) if not idle_rows.empty else 0.0

    # --- Fig 1: Pareto Efficiency Frontier (.tflite FP32 -> INT8) ---
    fig1, ax1 = plt.subplots(figsize=(5.5, 4.0))
    tfl = agg_df[(agg_df["backend"] == "tflite") & agg_df["latency_mean_ms_mean"].notna()]
    for prec, marker in [("FP32", "o"), ("INT8", "s")]:
        sub = tfl[tfl["precision"].str.upper() == prec]
        if not sub.empty:
            ax1.scatter(sub["latency_mean_ms_mean"], sub["energy_per_unit_total_mean"], label=prec, marker=marker, s=45)
    for _, g in tfl.groupby(["base_model", "num_threads", "tag"]):
        by_p = {str(r["precision"]).upper(): r for _, r in g.iterrows()}
        if "FP32" in by_p and "INT8" in by_p:
            fp, i8 = by_p["FP32"], by_p["INT8"]
            ax1.annotate(
                "",
                xy=(i8["latency_mean_ms_mean"], i8["energy_per_unit_total_mean"]),
                xytext=(fp["latency_mean_ms_mean"], fp["energy_per_unit_total_mean"]),
                arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "gray"},
            )
            ax1.text(fp["latency_mean_ms_mean"], fp["energy_per_unit_total_mean"], f" {fp['base_model']}", fontsize=7)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Mean Latency (ms)")
    ax1.set_ylabel("Energy per Inference (mJ)")
    ax1.set_title("Pareto Efficiency Frontier (TFLite)")
    ax1.grid(True, which="both", ls="--", alpha=0.4)
    if not tfl.empty:
        ax1.legend()
    _save_fig(fig1, out_dir, "fig1_pareto_frontier")

    # --- Fig 2: Thermal & Clock Throttling Curves ---
    fig2, ax_temp = plt.subplots(figsize=(6.0, 3.8))
    ax_clk = ax_temp.twinx()
    target_cats = ["compact_cnn", "detector", "slm"]
    chosen = []
    for cat in target_cats:
        match = next((r for r in runs if r["summary"].get("workload_meta", {}).get("category") == cat), None)
        if match is not None:
            chosen.append((cat, match))
    if not chosen:
        chosen = [
            (r["summary"].get("workload_meta", {}).get("model_name", "run"), r)
            for r in runs if r["summary"].get("workload_meta", {}).get("backend") != "idle"
        ][:3]
    for label, r in chosen:
        df = r["telemetry"]
        ax_temp.plot(df["elapsed_s"], df["temperature_c"], label=f"{label} Temp (C)")
        ax_clk.plot(df["elapsed_s"], df["avg_clock_mhz"], ls="--", alpha=0.7, label=f"{label} Clock (MHz)")
    ax_temp.set_xlabel("Elapsed Time (s)")
    ax_temp.set_ylabel("Temperature (C)")
    ax_clk.set_ylabel("Avg CPU Clock (MHz)")
    ax_temp.set_title("Thermal & Clock Throttling Curves")
    ax_temp.grid(True, ls="--", alpha=0.4)
    if chosen:
        h1, l1 = ax_temp.get_legend_handles_labels()
        h2, l2 = ax_clk.get_legend_handles_labels()
        ax_temp.legend(h1 + h2, l1 + l2, loc="best", fontsize=7)
    _save_fig(fig2, out_dir, "fig2_thermal_throttling")

    # --- Fig 3: Power Decomposition Bar Chart ---
    fig3, ax3 = plt.subplots(figsize=(6.5, 4.0))
    non_idle = agg_df[agg_df["backend"] != "idle"].copy()
    if not non_idle.empty:
        x = np.arange(len(non_idle))
        labels = [f"{r['model_name']}\n({r['precision']})" for _, r in non_idle.iterrows()]
        idle_bars = np.minimum(p_idle, non_idle["avg_power_w_mean"].to_numpy())
        dyn_bars = non_idle["p_dyn_w_mean"].to_numpy()
        ax3.bar(x, idle_bars, label=f"Idle ({p_idle:.2f} W)")
        ax3.bar(x, dyn_bars, bottom=idle_bars, yerr=non_idle["avg_power_w_std"], capsize=3, label="Dynamic")
        ax3.errorbar(
            x, non_idle["peak_power_w_mean"], yerr=non_idle["peak_power_w_std"],
            fmt="D", color="black", markersize=4, capsize=3, label="Peak Power",
        )
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
        ax3.legend()
    ax3.set_ylabel("Power (W)")
    ax3.set_title("Power Decomposition (Idle + Dynamic + Peak)")
    ax3.grid(True, axis="y", ls="--", alpha=0.4)
    _save_fig(fig3, out_dir, "fig3_power_decomposition")

    # --- Fig 4: Ablation Comparison (Cooling Tag / Thread Scaling) ---
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(7.0, 3.6))
    ab_df = non_idle if not non_idle.empty else agg_df
    if not ab_df.empty:
        group_col = "tag" if ab_df["tag"].nunique() > 1 else "num_threads"
        ab = ab_df.groupby(group_col, dropna=False)[
            ["throughput_per_sec_mean", "energy_per_unit_total_mean"]
        ].mean().reset_index()
        x_ab = np.arange(len(ab))
        ax4a.bar(x_ab, ab["throughput_per_sec_mean"])
        ax4a.set_xticks(x_ab)
        ax4a.set_xticklabels([str(v) for v in ab[group_col]])
        ax4a.set_title(f"Throughput by {group_col}")
        ax4a.set_ylabel("Throughput (/s)")

        ax4b.bar(x_ab, ab["energy_per_unit_total_mean"].fillna(0.0), color="tab:orange")
        ax4b.set_xticks(x_ab)
        ax4b.set_xticklabels([str(v) for v in ab[group_col]])
        ax4b.set_title(f"Energy/Unit by {group_col}")
        ax4b.set_ylabel("Energy per Unit")
    _save_fig(fig4, out_dir, "fig4_ablation")

if __name__ == "__main__":
    main()