#!/usr/bin/env python3
"""Render Figure 2 and print the AUROCs read back from its plotted artists.

Usage: python fig_privacy_utility_v3_R1.py [OUT.pdf] [--five-seed]
Writes a vector PDF and a 200 dpi PNG with the same stem.
--five-seed: centralized MLP from the five-seed table cells (reports_5seed/tables_5seed.json, T7
column 0 = MLP AUROC mean over 25 runs), and the original FedAvg, local DP host and local DP ensemble rows from table (1)
of reports_5seed/FL_curves_5seed_mac.txt (25 runs); the tuned FedAvg row stays the three-seed row of FL_curves_R1_mac.txt
(15 runs), the only source of that exploratory schedule.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator


REPORTS = Path("final_verification/reports")  # run from paper2/paper_springer_R1/
REPORTS5 = Path("final_verification/reports_5seed")
HOSTS = (4, 8, 16)
FINITE = (0.5, 1, 2, 4, 8)
BUDGETS = tuple(f"{e:g}" for e in FINITE) + ("inf",)
FL_RECIPES = ("original", "tuned", "lDP ens", "lDP host")
WIDTH, HEIGHT = 5.15, 2.45  # inches; keep the PDF page at the manuscript size

# Drawing order also controls coincident markers. The small filled dot comes last.
STYLES = {
    "centralized": dict(color="#515151", ls=(0, (1, 1.7)), lw=.85,
                        marker="s", ms=3.9, mfc="white", mew=.7),
    "lDP host": dict(color="#86568A", ls=(0, (2, 1.5)), lw=.95,
                     marker="D", ms=4.65, mfc="white", mew=.85),
    "tuned": dict(color="#B14C12", ls=(0, (4, 1.3, 1, 1.3)), lw=.9,
                  marker="+", ms=6.0, mew=1.0),
    "lDP ens": dict(color="#007F63", ls=(0, (4.6, 1.7)), lw=1.05,
                    marker="^", ms=3.5, mew=.55),
    "original": dict(color="#006BAC", ls="-", lw=1.15,
                     marker="o", ms=2.65, mew=.5),
}
BASELINE = dict(color="#595959", ls=(0, (6, 2.4)), lw=.65)


def fl_rows(path, end_marker):
    """{(N, recipe): {budget: AUROC}} from table (1) of an FL-curves report."""
    text = path.read_text()
    table = text.split("(1) Mean outer-test AUROC", 1)[1].split(end_marker, 1)[0]
    header = next(line.split() for line in table.splitlines() if line.lstrip().startswith("N "))
    if header != ["N", "recipe", "clip", *BUDGETS]:
        raise ValueError(f"Unexpected FL table columns in {path}: {header}")
    out = {}
    for line in table.splitlines():
        row = re.fullmatch(r"\s*(\d+)\s+(original|tuned|lDP ens|lDP host)\s+([\d.\s]+)", line)
        if row:
            n, recipe, values = row.groups()
            if (int(n), recipe) in out:
                raise ValueError(f"Duplicate FL row for {n} hosts, {recipe} in {path}")
            out[(int(n), recipe)] = dict(zip(header[2:], map(float, values.split()), strict=True))
    return out


def read_reports_five():
    """Five-seed centralized, original FedAvg and local DP curves; three-seed tuned FedAvg curve."""
    cells = json.loads((REPORTS5 / "tables_5seed.json").read_text())
    if cells.get("seeds") != [7, 42, 123, 456, 789]:
        raise ValueError("tables_5seed.json is not the five-seed table")
    central = {e: float(cells["cells"][f"T7|{e}"][0]) for e in BUDGETS}
    five = fl_rows(REPORTS5 / "FL_curves_5seed_mac.txt", "(3) More hosts")
    three = fl_rows(REPORTS / "FL_curves_R1_mac.txt", "(2) Tuned minus original")
    data = {}
    for n in HOSTS:
        data[n] = {"centralized": tuple(central[e] for e in BUDGETS),
                   "tuned": tuple(three[(n, "tuned")][e] for e in BUDGETS)}
        for recipe in ("original", "lDP ens", "lDP host"):
            data[n][recipe] = tuple(five[(n, recipe)][e] for e in BUDGETS)
    return data


def read_reports():
    """Use the planned E2 column and section (1) of the FL report."""
    text = (REPORTS / "E2_tuned_vs_planned_mac.txt").read_text()
    header = re.search(r"^\s*eps\s+planned\s+tuned\s+diff\b.*$", text, re.M)
    if not header:
        raise ValueError("Missing planned/tuned header in E2 report")
    central = {}
    for line in text[header.end():].split("CIs:", 1)[0].splitlines():
        fields = line.split()
        if fields and fields[0] in (*BUDGETS, "clip"):
            budget, planned = fields[:2]
            if budget in central:
                raise ValueError(f"Duplicate centralized row for {budget}")
            central[budget] = float(planned)
    if set(central) != {"clip", *BUDGETS}:
        raise ValueError("Incomplete centralized table")

    text = (REPORTS / "FL_curves_R1_mac.txt").read_text()
    table = text.split("(1) Mean outer-test AUROC", 1)[1].split("(2) Tuned minus original", 1)[0]
    header = next(line.split() for line in table.splitlines() if line.lstrip().startswith("N "))
    if header != ["N", "recipe", "clip", *BUDGETS]:
        raise ValueError(f"Unexpected FL table columns: {header}")
    data = {n: {"centralized": tuple(central[e] for e in BUDGETS)} for n in HOSTS}
    for line in table.splitlines():
        row = re.fullmatch(r"\s*(\d+)\s+(original|tuned|lDP ens|lDP host)\s+([\d.\s]+)", line)
        if row:
            n, recipe, values = row.groups()
            panel = data[int(n)]
            columns = dict(zip(header[2:], map(float, values.split()), strict=True))
            if recipe in panel:
                raise ValueError(f"Duplicate FL row for {n} hosts, {recipe}")
            panel[recipe] = tuple(columns[e] for e in BUDGETS)
    for n, panel in data.items():
        if set(panel) != set(STYLES):
            raise ValueError(f"Incomplete FL table for {n} hosts")
    return data


def add_key(fig):
    # Two training-schedule headings serve all six entries.
    groups = [
        (13, 1, "FedAvg with per-host DP-SGD",
         [("original", r"$\eta = 10^{-3}$, 50 rounds"),
          ("tuned", r"Tuned (exploratory), $\eta = 10^{-2}$, 100 rounds")]),
        (156, 2, r"Local and centralized models ($\eta = 10^{-3}$, 50 epochs)",
         [("lDP ens", "Ensemble of local DP models"), ("lDP host", "Mean isolated DP host"),
          ("centralized", "Centralized DP-SGD"),
          ("baseline", "Mean isolated host (no DP)")]),
    ]
    for left, ncols, title, entries in groups:
        handles = [Line2D([], [], **(BASELINE if key == "baseline" else STYLES[key]))
                   for key, label in entries]
        legend = fig.legend(handles, [label for key, label in entries],
                            title=title, ncols=ncols, loc="upper left", alignment="left",
                            bbox_to_anchor=(left / (72 * WIDTH), .98),
                            fontsize=7.0, title_fontsize=7.2,
                            frameon=False, borderaxespad=0, borderpad=0,
                            handlelength=1.9, handletextpad=.5, labelspacing=.23,
                            columnspacing=1.7)
        legend.get_title().set_weight("bold")


def plot_panel(ax, n, panel):
    # Only finite budgets have numerical x coordinates. The infinity column
    # uses axes-fraction x and the very same data-to-y transform as the curves.
    infinity = .945
    endpoint_coords = ax.get_yaxis_transform()
    ax.set_xscale("log", base=2)
    ax.set_xlim(.41, 17)
    ax.set_ylim(.521, .948)
    ax.add_patch(Rectangle((.88, 0), .12, 1, transform=ax.transAxes,
                           facecolor="#F2F2F2", edgecolor="none", zorder=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", lw=.4)
    ax.yaxis.set_major_locator(FixedLocator((.6, .7, .8, .9)))
    ax.yaxis.set_minor_locator(FixedLocator((.55, .65, .75, .85)))
    ax.set_xticks(FINITE, labels=BUDGETS[:-1])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.annotate(r"$\infty$", (infinity, 0), xycoords=ax.transAxes, xytext=(0, -3.6),
                textcoords="offset points", ha="center", va="top", fontsize=7.4)
    ax.text(.035, .965, f"{n} hosts", transform=ax.transAxes,
            va="top", fontsize=7.4, weight="bold")

    baseline = ax.axhline(panel["lDP host"][-1], xmax=infinity, **BASELINE)
    artists = {}
    for i, (recipe, style) in enumerate(STYLES.items()):
        values = panel[recipe]
        curve, = ax.plot(FINITE, values[:-1], color=style["color"], ls=style["ls"],
                         lw=style["lw"], zorder=3)
        marker = dict(style, ls="none", zorder=4 + i)
        finite, = ax.plot(FINITE, values[:-1], **marker)
        endpoint, = ax.plot([infinity], [values[-1]], transform=endpoint_coords, **marker)
        artists[recipe] = curve, finite, endpoint
    return artists, baseline


def print_audit(data, panels, runs="(15 runs)"):
    """Check the actual artist coordinates, then print them at report precision."""
    print(f"Mean outer-test AUROC {runs}, verified against the report tables")
    print(f"{'N':>2}  {'report recipe':<15}" + "".join(f"{e:>8}" for e in BUDGETS))
    for n, (artists, baseline) in zip(HOSTS, panels, strict=True):
        for recipe in (*FL_RECIPES, "centralized"):
            curve, finite, endpoint = artists[recipe]
            values = (*finite.get_ydata(), *endpoint.get_ydata())
            if (tuple(curve.get_xdata()) != FINITE or tuple(finite.get_xdata()) != FINITE
                    or tuple(curve.get_ydata()) != values[:-1] or values != data[n][recipe]):
                raise ValueError(f"Report/artist mismatch for {n} hosts, {recipe}")
            print(f"{n:2}  {recipe:<15}" + "".join(f"{v:8.3f}" for v in values))
        level = data[n]["lDP host"][-1]
        if tuple(baseline.get_ydata()) != (level, level):
            raise ValueError(f"Incorrect no-DP reference for {n} hosts")
        print(f"    Mean isolated host (horizontal reference) = {level:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?", default=Path("figure_v3.pdf"))
    parser.add_argument("--five-seed", action="store_true")
    cli = parser.parse_args()
    output = cli.pdf
    if output.suffix.lower() != ".pdf":
        parser.error("The output filename must end in .pdf")

    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "font.size": 7.4, "axes.labelsize": 7.4, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "text.color": "#202020", "axes.labelcolor": "#202020", "axes.edgecolor": "#727272",
        "axes.linewidth": .5, "axes.spines.right": False, "axes.spines.top": False,
        "xtick.color": "#363636", "ytick.color": "#363636", "xtick.major.size": 2,
        "ytick.major.size": 2, "ytick.minor.size": 1.2, "xtick.major.width": .5,
        "ytick.major.width": .5, "xtick.major.pad": 1.6, "ytick.major.pad": 2,
    })
    data = read_reports_five() if cli.five_seed else read_reports()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, HEIGHT), sharey=True)
    fig.subplots_adjust(left=.091, right=.993, bottom=.166, top=.81, wspace=.09)
    add_key(fig)
    panels = [plot_panel(ax, n, data[n]) for ax, n in zip(axes, HOSTS, strict=True)]
    axes[0].set_ylabel("Mean test AUROC", labelpad=2.5)
    fig.supxlabel(r"Privacy budget $\varepsilon$ per training run (log scale, $\infty$ = no DP)",
                  x=.54, y=.012, fontsize=7.4)
    print_audit(data, panels, "(25 runs; tuned: 15 runs)" if cli.five_seed else "(15 runs)")
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
