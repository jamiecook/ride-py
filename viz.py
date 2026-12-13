import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.cm import ScalarMappable


def visualise_steps(step_power, palette_u=None):
    plot_steps = step_power.copy()
    plot_steps = plot_steps.sort_values("step_exec_index").reset_index(drop=True)

    # Build target from low/high midpoint; fallback to whichever side exists
    plot_steps["target_power"] = (
        plot_steps["target_low"].astype(float) + plot_steps["target_high"].astype(float)
    ) / 2.0
    plot_steps["target_power"] = plot_steps["target_power"].where(
        ~plot_steps["target_power"].isna(), plot_steps["target_low"].combine_first(plot_steps["target_high"])
    )
    plot_steps["actual_power"] = pd.to_numeric(plot_steps["actual_avg_power"], errors="coerce")
    plot_steps["duration_s"] = pd.to_numeric(plot_steps["duration_s"], errors="coerce").fillna(60).clip(lower=1)

    # Layout widths with a small gap
    gap_s = max(3.0, float(plot_steps["duration_s"].median()) * 0.10)
    plot_steps["start_s"] = (plot_steps["duration_s"] + gap_s).cumsum().shift(fill_value=0.0)
    plot_steps["center_s"] = plot_steps["start_s"] + (plot_steps["duration_s"] / 2.0)

    # Fill color from target power using chosen cubehelix palette
    palette = sns.cubehelix_palette(start=2, rot=0, dark=0.25, light=0.75, reverse=False, as_cmap=True)
    palette = sns.color_palette("ch:s=-.2,r=.6", as_cmap=True)
    palette = palette_u if palette_u is not None else palette

    tmin = np.nanmin(plot_steps["actual_power"])
    tmax = np.nanmax(plot_steps["actual_power"])
    if not np.isfinite(tmin) or not np.isfinite(tmax) or tmin == tmax:
        norm = mcolors.Normalize(vmin=0, vmax=1)
        bar_colors = [palette(0.6)] * len(plot_steps)
    else:
        norm = mcolors.Normalize(vmin=tmin, vmax=tmax)
        bar_colors = [palette(norm(v)) for v in plot_steps["actual_power"]]

    fig, ax = plt.subplots(figsize=(16, 6))

    # Actual power bars first (behind outline)
    inner_left = plot_steps["start_s"] + (plot_steps["duration_s"] * 0.12)
    inner_width = plot_steps["duration_s"] * 0.76
    ax.bar(
        inner_left, plot_steps["actual_power"], width=inner_width, align="edge", color=bar_colors, alpha=0.85, zorder=2
    )

    # Label high-target steps above bar tops.
    high_target_steps = plot_steps[plot_steps["target_power"] > 250]
    for _, row in high_target_steps.iterrows():
        if np.isfinite(row["actual_power"]) and np.isfinite(row["target_power"]):
            label_y = max(row["actual_power"], row["target_power"]) + 5
            ax.text(
                row["center_s"],
                label_y,
                f"{int(round(row['actual_power']))}",
                ha="center",
                va="bottom",
                rotation=25,
                fontsize=9,
                color="#333333",
                zorder=4,
            )

    # Target as outline-only boxes at target midpoint
    ax.bar(
        plot_steps["start_s"],
        plot_steps["target_power"],
        width=plot_steps["duration_s"],
        align="edge",
        facecolor="none",
        edgecolor="#666666",
        linewidth=1.1,
        zorder=3,
    )

    # X labels: sample to avoid clutter
    tick_step = max(1, len(plot_steps) // 14)
    tick_idx = list(range(0, len(plot_steps), tick_step))
    if tick_idx[-1] != len(plot_steps) - 1:
        tick_idx.append(len(plot_steps) - 1)
    ax.set_xticks(plot_steps.loc[tick_idx, "center_s"])
    ax.set_xticklabels(plot_steps.loc[tick_idx, "step_exec_index"].astype(str), rotation=0)

    # Axis and color legend
    y_max = np.nanmax([plot_steps["target_power"].max(), plot_steps["actual_power"].max()]) * 1.12
    ax.set_ylim(0, y_max if np.isfinite(y_max) else 500)
    ax.set_title("Workout Step Targets vs Actual Power")
    ax.set_xlabel("Executed Step Index (width scaled by duration)")
    ax.set_ylabel("Power (W)")

    outline_handle = Patch(facecolor="none", edgecolor="#666666", linewidth=1.1, label="Target (midpoint of low/high)")
    ax.legend(handles=[outline_handle], loc="upper left")

    sm = ScalarMappable(norm=norm, cmap=palette)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Target Power (W) used for fill color")

    plt.tight_layout()
    plt.show()
