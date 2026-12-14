#!/usr/bin/env python3
"""Appendix: complete tuning grids (LaTeX tables) and the E5 convergence figure.

Values are parsed from the verified Mac reports, not recomputed:
  grids:       final_verification/reports/grid_tables_mac.txt (output of scripts/grid_tables_R1.py; mean AUROC over
               15 runs, eps 4, MLP, batch 64, C 1), including its exceedance check (global and fold choices)
  convergence: final_verification/reports/small_analyses/E5_convergence_traces.csv (output of
               scripts/small_analyses_R1.py; mean and sample SD over 15 runs of the validation AUROC after each round)
Cell classes: factorial = tuning_registry_R1.json learning_rates x (centralized epochs | FL total x local epochs);
added after selection = the 30 cells of scripts/complete_grid_R1.py (CENTRAL list read from its source with ast; FL =
lr 3e-2 except T100/L1 and T200/L1, as defined there); every other displayed cell = earlier off-factorial cell
(screening stage or boundary point).
usage (from paper2/paper_springer_R1/): python ../scripts/appendix_R1.py OUT_TEX OUT_FIG_PDF [TRACES_CSV]
TRACES_CSV: five-seed convergence traces, i.e.
  final_verification/reports_5seed/small_analyses_5seed/E5_convergence_traces.csv (mean and sample SD over 25 runs); the
  grid tables stay three-seed (15 runs) and are written unchanged.
Seven budgets (opt-in): add --seven-panel OUT_FIG7_PDF with a TRACES_CSV holding all seven budgets (the --e5-all
  output of scripts/small_analyses_R1.py). A seven-panel convergence figure (2 x 4, legend in the 8th slot; panel order
  inf, zero noise, 8, 4, 2, 1, 0.5) is then also written to OUT_FIG7_PDF; the three-panel figure (OUT_FIG_PDF, built from
  the inf / 8 / 4 traces) and the grid tables are written exactly as without the flag.
"""
import ast, csv, json, math, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

USAGE = "usage: appendix_R1.py OUT_TEX OUT_FIG_PDF [TRACES_CSV] [--seven-panel OUT_FIG7_PDF]"
import argparse
_ap = argparse.ArgumentParser(usage=USAGE, allow_abbrev=False)
_ap.add_argument("out_tex"); _ap.add_argument("out_fig"); _ap.add_argument("traces", nargs="?")
_ap.add_argument("--seven-panel", dest="seven")
_cli = _ap.parse_args()                          # unknown / misspelled options and extra positionals are errors
_vals = [_cli.out_tex, _cli.out_fig] + ([_cli.traces] if _cli.traces is not None else [])
if any(not v or v.startswith("-") for v in _vals):
    sys.exit(USAGE)                              # empty or option-looking paths
SEVEN = _cli.seven
if SEVEN is not None and (not SEVEN.endswith(".pdf") or SEVEN.startswith("-") or len(SEVEN) <= 4 or _cli.traces is None):
    sys.exit(USAGE + "\n--seven-panel needs a .pdf path and an explicit seven-budget TRACES_CSV")
sys.argv = [sys.argv[0]] + _vals                 # the rest of the script reads its positionals from sys.argv as before

REP = Path("final_verification/reports")
REG = json.loads(Path("../tuning_registry_R1.json").read_text())
FACT_LR = REG["learning_rates"]
FACT_E = REG["centralized"]["epochs"]
FACT_T = REG["federated"]["total_local_epochs"]
FACT_L = REG["federated"]["local_epochs_per_round"]

src = Path("../scripts/complete_grid_R1.py").read_text()
CENTRAL_ADDED = None
for node in ast.parse(src).body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CENTRAL":
        CENTRAL_ADDED = {(float(a), int(b)) for a, b in ast.literal_eval(node.value)}
assert CENTRAL_ADDED is not None and len(CENTRAL_ADDED) == 20
assert "FL = [(3e-2, 64, 1.0, T, L) for T in (50, 100, 200, 300) for L in (1, 2, 5) if (T, L) not in ((100, 1), (200, 1))]" in src
FL_ADDED = {(3e-2, T, L) for T in (50, 100, 200, 300) for L in (1, 2, 5) if (T, L) not in ((100, 1), (200, 1))}
assert len(FL_ADDED) == 10

text = (REP / "grid_tables_mac.txt").read_text()
assert "RESULT: no cell of the complete grids exceeds the selected settings on validation" in text


def table(title):
    """Parse one block: header line with column labels, then rows 'lr v v v ...'."""
    i = text.index(title)
    lines = text[i:].splitlines()[1:]
    cols = lines[0].split()[1:]
    rows = {}
    for ln in lines[1:]:
        p = ln.split()
        if not p or not re.fullmatch(r"\d(\.\d+)?e-\d", p[0]):
            break
        assert len(p) == len(cols) + 1, ln
        rows[float(p[0])] = [float(x) for x in p[1:]]
    return cols, rows


cv_cols, cv = table("Centralized, VALIDATION AUROC")
ct_cols, ct = table("Centralized, TEST AUROC")
fv_cols, fv = table("FL (4 hosts), VALIDATION AUROC")
ft_cols, ft = table("FL (4 hosts), TEST AUROC")
assert cv_cols == ct_cols and fv_cols == ft_cols and list(cv) == list(ct) and list(fv) == list(ft)
assert len(cv) * len(cv_cols) == 63 and len(fv) * len(fv_cols) == 96
E = [int(c) for c in cv_cols]
TL = [tuple(int(x) for x in c.split("/")) for c in fv_cols]

# choices from the exceedance check
ex = text[text.index("Exceedance check"):]
cg = re.search(r"centralized: global choice \(([\d.e-]+), (\d+)\)", ex)
c_glob = (float(cg.group(1)), int(cg.group(2)))
c_fold = [(float(a), int(b)) for a, b in re.findall(r"fold \d: choice \(([\d.e-]+), (\d+)\)", ex.split("FL:")[0])]
fg = re.search(r"FL: global choice \(([\d.e-]+), 64, 1\.0, (\d+), (\d+)\)", ex)
f_glob = (float(fg.group(1)), int(fg.group(2)), int(fg.group(3)))
f_fold = [(float(a), int(b), int(c)) for a, b, c in re.findall(r"fold \d: choice \(([\d.e-]+), 64, 1\.0, (\d+), (\d+)\)", ex.split("FL:")[1])]
assert len(c_fold) == 5 and len(f_fold) == 5


def lr_tex(lr):
    m, e = f"{lr:.0e}".split("e")
    return rf"${m}{{\times}}10^{{{int(e)}}}$" if m != "1" else rf"$10^{{{int(e)}}}$"


def cell(v, cls, glob, fold):
    s = f"{v:.3f}"
    if cls == "added":
        s = s + r"$^{\dagger}$"
    elif cls == "earlier":
        s = r"\textit{" + s + "}"
    if fold:
        s = r"\underline{" + s + "}"
    if glob:
        s = r"\textbf{" + s + "}"
    return s


CENTRAL_EARLIER = {(1e-3, 25), (3e-3, 150), (5e-3, 25), (8e-3, 50), (8e-3, 100), (1e-2, 25), (3e-2, 50), (3e-2, 100)}  # 5 screening, 3 boundary
FL_EARLIER = {(3e-2, 100, 1), (3e-2, 200, 1)}                                             # lr-high boundary checks


def c_class(lr, e):
    if (lr, e) in CENTRAL_ADDED:
        return "added"
    if lr in FACT_LR and e in FACT_E:
        return "factorial"
    assert (lr, e) in CENTRAL_EARLIER, (lr, e)
    return "earlier"


def f_class(lr, t, l):
    if (lr, t, l) in FL_ADDED:
        return "added"
    if lr in FACT_LR and t in FACT_T and l in FACT_L:
        return "factorial"
    assert (lr, t, l) in FL_EARLIER, (lr, t, l)
    return "earlier"


counts = {"c": {}, "f": {}}
out = []
# centralized: validation and test side by side would be too wide; two stacked panels in one table
out.append(r"\begin{table}[!h]")
out.append(r"\centering")
out.append(r"\footnotesize")
out.append(r"\caption{Complete centralized tuning grid (MLP, $\varepsilon = 4$, batch size 64, $C = 1$): mean AUROC over 15 runs by learning rate $\eta$ and number of epochs, on the task-disjoint inner validation (upper; used for selection) and the outer test (lower; not used). Italic: earlier cells outside the main factorial; $^{\dagger}$: added after selection, not candidates; bold: global choice; underlined: a fold's choice (by its own 3-seed validation mean, not shown).}")
out.append(r"\label{tab:app_grid_central}")
out.append(r"\begin{tabular}{l" + "c" * len(E) + "}")
out.append(r"\toprule")
for name, G in (("Validation", cv), ("Test", ct)):
    out.append(r"\multicolumn{" + str(len(E) + 1) + r"}{l}{\textit{" + name + r"}} \\")
    out.append(r"$\eta$ & " + " & ".join(str(e) for e in E) + r" \\")
    out.append(r"\midrule")
    for lr, vals in G.items():
        cells = []
        for e, v in zip(E, vals):
            k = c_class(lr, e)
            if name == "Validation":
                counts["c"][k] = counts["c"].get(k, 0) + 1
            cells.append(cell(v, k, (lr, e) == c_glob, (lr, e) in c_fold))
        out.append(lr_tex(lr) + " & " + " & ".join(cells) + r" \\")
    out.append(r"\midrule" if name == "Validation" else r"\bottomrule")
out.append(r"\end{tabular}")
out.append(r"\end{table}")
out.append("")
out.append(r"\begin{table}[!t]")
out.append(r"\centering")
out.append(r"\scriptsize")
out.append(r"\setlength{\tabcolsep}{1.5pt}")
out.append(r"\caption{Complete FedAvg tuning grid at $N = 4$ (MLP, $\varepsilon = 4$ per host, batch size 64, $C = 1$, task partition): mean AUROC over 15 runs by $\eta$ and schedule $T/L$ ($T$ total local epochs, $L$ local epochs per round), on validation pooled across the hosts' held-out sessions (upper; used for selection) and the outer test (lower; not used). Markings as in Table~\ref{tab:app_grid_central}.}")
out.append(r"\label{tab:app_grid_fl}")
out.append(r"\begin{tabular}{l" + "c" * len(TL) + "}")
out.append(r"\toprule")
for name, G in (("Validation", fv), ("Test", ft)):
    out.append(r"\multicolumn{" + str(len(TL) + 1) + r"}{l}{\textit{" + name + r"}} \\")
    out.append(r"$\eta$ & " + " & ".join(f"{t}/{l}" for t, l in TL) + r" \\")
    out.append(r"\midrule")
    for lr, vals in G.items():
        cells = []
        for (t, l), v in zip(TL, vals):
            k = f_class(lr, t, l)
            if name == "Validation":
                counts["f"][k] = counts["f"].get(k, 0) + 1
            cells.append(cell(v, k, (lr, t, l) == f_glob, (lr, t, l) in f_fold))
        out.append(lr_tex(lr) + " & " + " & ".join(cells) + r" \\")
    out.append(r"\midrule" if name == "Validation" else r"\bottomrule")
out.append(r"\end{tabular}")
out.append(r"\end{table}")
assert counts["c"] == {"factorial": 35, "added": 20, "earlier": 8}, counts
assert counts["f"] == {"factorial": 84, "added": 10, "earlier": 2}, counts
# ---------------------------------------------------------------- E5 convergence traces: read and checked before any
# output is written (explicit checks, also under python -O)
tr = {}
TRACES = Path(sys.argv[3]) if len(sys.argv) > 3 else REP / "small_analyses" / "E5_convergence_traces.csv"
_outs = [Path(sys.argv[1]), Path(sys.argv[2])] + ([Path(SEVEN)] if SEVEN else [])
if len({x.resolve() for x in _outs + [TRACES]}) != len(_outs) + 1:
    sys.exit("appendix: output and input paths must all differ")
with open(TRACES) as fh:
    for r in csv.DictReader(fh):
        tr.setdefault((r["partition"], r["eps"]), []).append((int(r["round"]), float(r["mean_val_auroc"]), float(r["sd_val_auroc"])))
EPS7 = ("inf", "clip", "8.0", "4.0", "2.0", "1.0", "0.5")
EPS_WANT = EPS7 if SEVEN else ("inf", "8.0", "4.0")
if set(tr) != {(p, e) for p in ("task", "random") for e in EPS_WANT}:
    sys.exit(f"{TRACES}: budget grid {sorted(tr)} is not task/random x {EPS_WANT}")
for k, v in tr.items():
    if [x[0] for x in v] != list(range(1, 51)):
        sys.exit(f"{TRACES} {k}: rounds are not exactly 1..50")
    if not all(math.isfinite(m) and 0.0 <= m <= 1.0 and math.isfinite(sd) and sd >= 0.0 for _, m, sd in v):
        sys.exit(f"{TRACES} {k}: a mean outside [0, 1] or a negative / non-finite SD")

Path(sys.argv[1]).write_text("\n".join(out) + "\n")
print("wrote", sys.argv[1], counts, "central global", c_glob, "folds", c_fold, "FL global", f_glob, "folds", f_fold)

# ---------------------------------------------------------------- E5 convergence figure
blue, orange, ink, ink2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                     "ytick.color": ink2, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(4.9, 2.3), sharex=True)
for ax, e, title in zip(axes, ("inf", "8.0", "4.0"), ("No DP", r"$\varepsilon = 8$", r"$\varepsilon = 4$")):
    for p, col, ls, lab in (("task", blue, "-", "Task partition"), ("random", orange, "--", "Random partition")):
        rd = [x[0] for x in tr[(p, e)]]
        m = [x[1] for x in tr[(p, e)]]
        sd = [x[2] for x in tr[(p, e)]]
        ax.fill_between(rd, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=col, alpha=0.13, lw=0)
        ax.plot(rd, m, color=col, ls=ls, lw=1.4, label=lab)
    ax.set_title(title, fontsize=8.5, color=ink, pad=4)
    ax.set_xticks([10, 20, 30, 40, 50]); ax.set_xlim(1, 50)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Validation AUROC")
fig.supxlabel("Communication round", fontsize=8, color=ink, y=0.16)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(w_pad=0.6, rect=(0, 0.13, 1, 1))
fig.savefig(sys.argv[2])
print("wrote", sys.argv[2])

if SEVEN:                                       # seven-panel convergence figure (2 x 4, legend in the 8th slot)
    from matplotlib import font_manager
    titles7 = {"inf": "No DP", "clip": "Zero noise", "8.0": r"$\varepsilon = 8$", "4.0": r"$\varepsilon = 4$",
               "2.0": r"$\varepsilon = 2$", "1.0": r"$\varepsilon = 1$", "0.5": r"$\varepsilon = 0.5$"}
    font_manager.findfont("Times New Roman", fallback_to_default=False)   # fail loudly if the serif face is absent
    font7 = {"font.family": "Times New Roman", "mathtext.fontset": "stix", "pdf.fonttype": 42,   # Figure 2's serif look
             "font.size": 7.4, "axes.labelsize": 7.4, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0}
    with matplotlib.rc_context(font7):          # scoped: the already-saved three-panel figure and defaults are untouched
        fig7, axes7 = plt.subplots(2, 4, figsize=(5.16, 2.9), sharex=True, layout="constrained")   # text width 372 pt; fits under the Appendix D heading
        flat = axes7.ravel()
        for ax, e in zip(flat, EPS7):
            for p, col, ls, lab in (("task", blue, "-", "Task partition"), ("random", orange, "--", "Random partition")):
                rd = [x[0] for x in tr[(p, e)]]
                m = [x[1] for x in tr[(p, e)]]
                sd = [x[2] for x in tr[(p, e)]]
                ax.fill_between(rd, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=col, alpha=0.13, lw=0)
                ax.plot(rd, m, color=col, ls=ls, lw=1.4, label=lab)
            ax.set_title(titles7[e], fontsize=7.4, color=ink, pad=4)
            ax.set_xticks([10, 20, 30, 40, 50]); ax.set_xlim(1, 50)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        # one y range per group (no noise: inf, zero noise; DP: 8 to 0.5), outward to 0.05, so heights compare in a group
        from matplotlib.ticker import FormatStrFormatter, MultipleLocator
        for grp in (("inf", "clip"), ("8.0", "4.0", "2.0", "1.0", "0.5")):
            lo = min(x[1] - x[2] for p in ("task", "random") for e in grp for x in tr[(p, e)])
            hi = max(x[1] + x[2] for p in ("task", "random") for e in grp for x in tr[(p, e)])
            lo, hi = math.floor(lo * 20) / 20, min(1.0, math.ceil(hi * 20) / 20)
            for e in grp:
                ax = flat[EPS7.index(e)]
                ax.set_ylim(lo, hi); ax.yaxis.set_major_locator(MultipleLocator(0.05 if hi - lo <= 0.3 else 0.1))
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))   # same decimals in every panel
        axes7[0, 3].tick_params(labelbottom=True)   # eps = 4: no bottom panel in its column (legend slot below), so label here
        for row in range(2):
            axes7[row, 0].set_ylabel("Validation AUROC")
        h7, l7 = flat[0].get_legend_handles_labels()
        flat[7].axis("off")
        flat[7].legend(h7, l7, loc="center", fontsize=7.0, frameon=False)
        fig7.supxlabel("Communication round", fontsize=7.4, color=ink)   # constrained layout keeps it under the ticks
        fig7.savefig(SEVEN)
    print("wrote", SEVEN)

for e in EPS_WANT:
    print(e, {p: (round(tr[(p, e)][0][1], 3), round(tr[(p, e)][-1][1], 3)) for p in ("task", "random")})
