"""Chapter 4 figures: comparison of the LSTM, GRU and ARIMA forecasts.

The representative material of each group (Figures 4.4 to 4.9) is the middle material of the group when ranked by
the mean MAPE of the three models, so the choice favours no model. Even-sized groups take the upper-middle material.
"""

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import config
import data_processing
import evaluation

MODELS = config.MODELS
COLOR = {"LSTM": "#0072B2", "GRU": "#D55E00", "ARIMA": "#009E73"}
MARKER = {"LSTM": "o", "GRU": "s", "ARIMA": "^"}
STYLE = {"LSTM": "-", "GRU": "--", "ARIMA": ":"}
INK, MUTED, GRID = "#000000", "#595959", "#E3E3E3"
SLUG = {label: slug for label, slug in config.GROUPS.values()}

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})


def save_figure(figure, path):
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def overall_mape_figure(mape, path):
    """Figure 4.2: MAPE of each material for each model, with mean and median."""
    figure, axis = plt.subplots(figsize=(6.3, 4))
    axis.boxplot([mape[m] for m in MODELS], widths=0.5, showfliers=False, medianprops={"color": INK, "linewidth": 1.6},
                 boxprops={"color": MUTED}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    jitter = np.random.default_rng(1)
    for i, m in enumerate(MODELS, 1):
        axis.scatter(i + jitter.uniform(-0.15, 0.15, len(mape)), mape[m], s=20, color=COLOR[m], marker=MARKER[m], alpha=0.75,
                     edgecolor="white", linewidth=0.4, zorder=3)
        axis.scatter(i, mape[m].mean(), s=55, marker="D", color="white", edgecolor=INK, zorder=4)
    axis.set_xticks([1, 2, 3], [f"{m}\nmean {mape[m].mean():.2f}" for m in MODELS])
    axis.tick_params(axis="x", labelcolor=INK)
    axis.set_xlim(0.5, 3.5)
    axis.set_ylim(0, None)
    axis.set_ylabel("MAPE (%) per material")
    axis.legend(handles=[Line2D([], [], marker="D", color="none", markerfacecolor="white", markeredgecolor=INK, markersize=7, label="Mean"),
                         Line2D([], [], color=INK, linewidth=1.6, label="Median")], frameon=False, loc="upper left", ncol=2)
    axis.yaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
    save_figure(figure, path)


def mape_heatmap(mape, group_of, ordered, path):
    """Figure 4.3: MAPE of each model for each of the 38 materials, grouped by material type."""
    values = mape.loc[ordered, MODELS]
    figure, axis = plt.subplots(figsize=(7, 11.5))
    image = axis.imshow(values.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=float(values.max().max()))
    axis.set_xticks(range(3), MODELS)
    axis.xaxis.tick_top()
    axis.set_yticks(range(len(ordered)), ordered, fontsize=8.5)
    axis.tick_params(length=0)
    axis.tick_params(axis="y", colors=INK)
    axis.tick_params(axis="x", colors=INK)
    for side in axis.spines.values():
        side.set_visible(False)
    limit = values.max().max()
    for y in range(len(ordered)):
        for x in range(3):
            v = values.iat[y, x]
            axis.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if v > 0.6 * limit else INK)
    start = 0
    for group in config.GROUP_ORDER:
        size = sum(group_of[m] == group for m in ordered)
        label = group.replace(", cement and block", ",\ncement and block") if size < 9 else group
        axis.text(2.6, start + (size - 1) / 2, label, va="center", fontsize=9, color=INK)
        if start:
            axis.axhline(start - 0.5, color="white", linewidth=4)
            axis.plot([2.5, 3.5], [start - 0.5] * 2, color=MUTED, linewidth=0.7, clip_on=False)
        start += size
    figure.colorbar(image, ax=axis, orientation="horizontal", fraction=0.025, pad=0.02, label="MAPE (%)")
    save_figure(figure, path)


def actual_vs_predicted(table, materials, material, path):
    """Actual price and the three-month forecasts of each model from every origin, for one material."""
    frame = table[table["unique_id"] == material].sort_values("target")
    figure, axis = plt.subplots(figsize=(7.2, 3.5))
    for origin in sorted(frame["origin"].unique()):
        axis.axvline(origin, color=GRID, linewidth=0.8, zorder=0)
    axis.plot(frame["target"], frame["Actual"], color=INK, linewidth=2, label="Actual")
    # Each origin's three forecasts are drawn as a separate segment, because each comes from a separately trained model.
    for origin, window in frame.groupby("origin"):
        for m in MODELS:
            axis.plot(window["target"], window[m], color=COLOR[m], linestyle=STYLE[m], linewidth=1.4, marker=MARKER[m], markersize=3.5)
    axis.set_title(material, loc="left", fontsize=10.5, color=INK)
    axis.set_ylabel(f"Price per {materials.loc[material, 'unit']}")
    axis.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axis.tick_params(axis="x", labelsize=8.5)
    handles = [Line2D([], [], color=INK, linewidth=2)]
    handles += [Line2D([], [], color=COLOR[m], linestyle=STYLE[m], linewidth=1.4, marker=MARKER[m], markersize=3.5) for m in MODELS]
    handles += [Line2D([], [], color=GRID, linewidth=1.5)]
    axis.legend(handles, ["Actual"] + MODELS + ["Forecast origin"], ncol=5, frameon=False, fontsize=8.5, loc="upper center",
                bbox_to_anchor=(0.5, -0.12))
    save_figure(figure, path)


def horizon_figure(by_horizon, path):
    """Figure 4.10: mean MAPE by forecast horizon."""
    figure, axis = plt.subplots(figsize=(6.3, 3.8))
    for i, m in enumerate(MODELS):
        bars = axis.bar(np.arange(3) + (i - 1) * 0.27, by_horizon[m], 0.25, color=COLOR[m], label=m)
        axis.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2, color=INK)
    axis.set_xticks(range(3), ["1 month", "2 months", "3 months"])
    axis.set_xlabel("Forecast horizon")
    axis.set_ylabel("Mean MAPE (%)")
    axis.yaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, ncol=3, loc="upper left")
    save_figure(figure, path)


def origin_figure(by_origin, path):
    """Figure 4.11: mean MAPE by forecast origin."""
    figure, axis = plt.subplots(figsize=(7.2, 3.7))
    for m in MODELS:
        axis.plot(by_origin["Origin"], by_origin[m], color=COLOR[m], linestyle=STYLE[m], marker=MARKER[m], markersize=5, linewidth=1.6, label=m)
    axis.set_xticks(by_origin["Origin"], by_origin["Origin"].dt.strftime("%b %Y"), rotation=45, ha="right", fontsize=8.5)
    axis.set_ylim(0, None)
    axis.set_ylabel("Mean MAPE (%)")
    axis.set_xlabel("Forecast origin")
    axis.yaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    save_figure(figure, path)


def make_plots(table_path=os.path.join(config.PREDICTIONS_DIR, "predictions_three_models.csv"), output_dir=config.PLOTS_DIR,
               metrics_dir=config.METRICS_DIR):
    """All Chapter 4 figures, from the evaluation table written by evaluation.evaluate."""
    appendix_dir = os.path.join(output_dir, "appendix")
    for folder in (output_dir, appendix_dir, metrics_dir):
        os.makedirs(folder, exist_ok=True)
    table = pd.read_csv(table_path, parse_dates=["origin", "target"], float_precision="round_trip")
    evaluation.check_evaluation_table(table)
    materials = data_processing.load_materials()
    group_of, ordered = evaluation.material_groups(materials)
    materials = materials.set_index("material")
    per_material_frame, mape = evaluation.per_material_table(table, materials.reset_index())

    overall_mape_figure(mape, os.path.join(output_dir, "fig4_2_overall_mape.png"))
    mape_heatmap(mape, group_of, ordered, os.path.join(output_dir, "fig4_3_mape_heatmap.png"))

    chosen = []
    for number, group in enumerate(config.GROUP_ORDER, 4):
        rank = mape[per_material_frame.set_index("Material")["Group"] == group].mean(axis=1).sort_values()
        material = rank.index[len(rank) // 2]
        chosen.append({"Figure": f"Fig 4.{number}", "Group": group, "Material": material, "Rank_in_group": len(rank) // 2 + 1,
                       "Group_size": len(rank), "Three_model_mean_MAPE": rank[material], **{f"{m}_MAPE": mape.loc[material, m] for m in MODELS}})
        actual_vs_predicted(table, materials, material, os.path.join(output_dir, f"fig4_{number}_actual_vs_pred_{SLUG[group]}.png"))
    pd.DataFrame(chosen).round(3).to_csv(os.path.join(metrics_dir, "fig4_4_to_4_9_selected_materials.csv"), index=False)

    by_horizon = pd.DataFrame({h: evaluation.mape_table(table[table["h"] == h]) for h in (1, 2, 3)}).T.reset_index(drop=True)
    horizon_figure(by_horizon, os.path.join(output_dir, "fig4_10_mape_by_horizon.png"))
    by_origin = pd.DataFrame({o: evaluation.mape_table(table[table["origin"] == o]) for o in sorted(table["origin"].unique())}).T
    origin_figure(by_origin.rename_axis("Origin").reset_index(), os.path.join(output_dir, "fig4_11_mape_by_origin.png"))

    for number, material in enumerate(ordered, 1):
        name = re.sub(r"[^A-Za-z0-9]+", "_", material).strip("_")
        actual_vs_predicted(table, materials, material, os.path.join(appendix_dir, f"figB_{number}_{name}.png"))
    print(f"figures written to {output_dir}")
