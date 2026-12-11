"""Make the figures and LaTeX tables of the paper from runs/ and results/ (writes paper/figures and paper/tables).

    python report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

from boiling_chamber_env import BoilingChamberEnv, boiling_params, coldest_safe_inlet, steady_state_Ts
from config import COMBINED, SWEEP, SWEEP_SEEDS, TRAIN_SEEDS, TUNED

FIGURES, TABLES = Path("paper/figures"), Path("paper/tables")
BLUE, ORANGE, DARK, GRAY, VIOLET = "#257de0", "#eb6834", "#333333", "#8c8c8c", "#6a4ce2"
COLOR = {"PPO": BLUE, "SAC": ORANGE, "PID": DARK}
COLUMN, PAGE = 3.45, 7.1                              # IEEE column and text width [in]

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True,
    "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.4,
    "legend.frameon": False, "legend.handlelength": 1.8, "pdf.fonttype": 42,
})


# ------------------------------------------------------------------------------- data
def mean_ci(x, axis=0):
    """Mean and half-width of the 95% t-interval over training seeds."""
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    return x.mean(axis), stats.t.ppf(0.975, n - 1) * x.std(axis, ddof=1) / np.sqrt(n)


def validation_logs(name, seeds):
    """Validation curves of one experiment: DataFrames, one per seed."""
    return [pd.read_csv(Path("runs") / name / f"seed_{s}" / "validation.csv") for s in seeds]


class Results:
    """results/evaluation.csv with a short lookup."""

    def __init__(self):
        self.df = pd.read_csv("results/evaluation.csv")

    def values(self, controller, scenario, metric):
        d = self.df[(self.df.controller == controller) & (self.df.scenario == scenario)]
        if d.empty:
            raise KeyError(f"{controller} / {scenario} is not in results/evaluation.csv")
        return d[metric].to_numpy(float) * (100.0 if metric == "chf" else 1.0)

    def cell(self, controller, scenario, metric, fmt):
        """LaTeX cell. Fixed controller: its value. Agent: mean +/- 95% CI over seeds, or for CHF, a rare event
        with a skewed distribution, mean and range over seeds."""
        v = self.values(controller, scenario, metric)
        if len(v) == 1:
            return format(v[0], fmt)
        if metric == "chf":
            return f"{v.mean():{fmt}} ({v.min():{fmt}}--{v.max():{fmt}})"
        m, h = mean_ci(v)
        return rf"{m:{fmt}}\,$\pm$\,{h:{fmt}}"


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote paper/figures/{name}.pdf")


def write_table(name, lines):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote paper/tables/{name}.tex")


# ------------------------------------------------------------------------------- figures
def fig_boiling_curves():
    fig, ax = plt.subplots(figsize=(COLUMN, 1.65), layout="constrained")
    shades = {20: "#9cc6f5", 25: "#6aa8ec", 30: BLUE, 35: "#1a5cab", 40: "#0d366b"}
    for tin, color in shades.items():
        qchf = boiling_params(tin)[3]
        q = np.linspace(0.5, qchf, 200)
        Ts = [steady_state_Ts(x, tin) for x in q]
        ax.plot(Ts, q, color=color, ls="--" if tin == 25 else "-")
        ax.plot(Ts[-1], qchf, "o", color=color, ms=3.5)
        ax.annotate(f"{tin}", (Ts[-1], qchf), xytext=(-2, 4), textcoords="offset points", ha="center", fontsize=7)
    tins = np.linspace(20, 40, 100)
    ax.plot([boiling_params(t)[2] for t in tins], [boiling_params(t)[3] for t in tins], ":", color=GRAY, lw=1)
    ax.annotate("critical heat flux", (57, 180), xytext=(34, 200), fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY))
    ax.axvline(55, color=GRAY, lw=0.7, ls=(0, (4, 3)))
    ax.text(55.4, 4, "$T_\\mathrm{target}$", fontsize=7)
    ax.set(xlabel="Surface temperature $T_s$ (°C)", ylabel="Heat removed (W/cm²)", xlim=(25, 78), ylim=(0, 232))
    save(fig, "boiling_curves")


def fig_learning_curves(res):
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.15), sharex=True, layout="constrained", height_ratios=[1.5, 1])
    pid = json.loads(Path("results/validation_baselines.json").read_text())
    for algo in ("PPO", "SAC"):
        logs = validation_logs(f"final/{algo}", TRAIN_SEEDS)
        steps = logs[0].timesteps
        for ax, key, scale in ((axes[0], "ret", 1e-3), (axes[1], "chf", 100)):
            curves = scale * np.array([log[key] for log in logs])
            m, h = mean_ci(curves)
            ax.fill_between(steps, m - h, m + h, color=COLOR[algo], alpha=0.18, lw=0)
            ax.plot(steps, m, color=COLOR[algo], label=algo)
    axes[0].axhline(pid["PID + guard"]["ret"] / 1e3, color=DARK, ls="--", lw=1.1)
    axes[1].axhline(100 * pid["PID + guard"]["chf"], color=DARK, ls="--", lw=1.1)
    axes[0].set(ylabel="Return (×10³)", xscale="log", ylim=(12.0, 14.4))
    axes[1].set(ylabel="CHF episodes (%)", xlabel="Environment steps", ylim=(0, 12))
    handles = [Line2D([], [], color=COLOR[a], label=f"{a} (5 seeds)") for a in ("PPO", "SAC")]
    handles.append(Line2D([], [], color=DARK, ls="--", lw=1.1, label="PID + guard"))
    axes[0].legend(handles=handles, loc="lower right")
    save(fig, "learning_curves")


def fig_behaviour():
    """Left: one test episode. Right: inlet temperature each controller settles at under a constant load."""
    fig = plt.figure(figsize=(PAGE, 2.2), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.45, 1])
    axes = left.subplots(3, 1, sharex=True, height_ratios=[1.1, 1.1, 0.8])
    trace = np.load("results/trace.npz")
    t = np.arange(1, 601)
    for algo in ("PPO", "SAC"):
        for ax, key in zip(axes, ("T_chip", "Tin_eff")):
            runs = np.array([trace[f"final/{algo}|{s}|{key}"] for s in TRAIN_SEEDS])
            ax.fill_between(t, np.nanmin(runs, 0), np.nanmax(runs, 0), color=COLOR[algo], alpha=0.2, lw=0)
            ax.plot(t, np.nanmean(runs, 0), color=COLOR[algo], lw=1.2)
    for ax, key in zip(axes, ("T_chip", "Tin_eff")):
        ax.plot(t, trace[f"PID + guard||{key}"], color=DARK, ls="--", lw=1)
    axes[0].axhline(BoilingChamberEnv().T_max, color=GRAY, lw=0.7, ls=(0, (4, 3)))
    axes[0].text(598, 65.4, "65 °C limit", fontsize=6.5, ha="right", va="bottom", color="#555555")
    axes[2].plot(t, trace["PID + guard||q"], color=GRAY, lw=1)
    axes[0].set(ylabel="Chip (°C)", xlim=(0, 600))
    axes[1].set(ylabel="Inlet (°C)")
    axes[2].set(ylabel="Load\n(W/cm²)", xlabel="Time (s)")
    left.align_ylabels(axes)
    left.suptitle("(a) One test episode", fontsize=8)

    ax = right.subplots()
    pm = pd.read_csv("results/policy_map.csv")
    loads = np.arange(20, 201, 2.0)
    limit = np.array([coldest_safe_inlet(q, 1.0) for q in loads])
    ax.fill_between(loads, 19, limit, where=limit > 20, color="#d9d9d9", lw=0)
    ax.text(186, 20.6, "CHF", fontsize=7, color="#444444", ha="center")
    opt = pm[pm.controller == "Optimum"]
    ax.plot(opt.q, opt.Tin, color=VIOLET, lw=4, alpha=0.35, solid_capstyle="butt")
    for algo in ("PPO", "SAC"):
        runs = pm[pm.controller == f"final/{algo}"].pivot(index="q", columns="seed", values="Tin")
        ax.fill_between(runs.index, runs.min(axis=1), runs.max(axis=1), color=COLOR[algo], alpha=0.2, lw=0)
        ax.plot(runs.index, runs.mean(axis=1), color=COLOR[algo])
    p = pm[pm.controller == "PID + guard"]
    ax.plot(p.q, p.Tin, color=DARK, ls="--", lw=1.1)
    ax.set(xlabel="Constant load (W/cm²)", ylabel="Settled inlet temperature (°C)", xlim=(20, 200), ylim=(19, 41.5))
    handles = [Line2D([], [], color=COLOR[a], label=f"{a}, 5 seeds") for a in ("PPO", "SAC")]
    handles += [Line2D([], [], color=DARK, ls="--", lw=1.1, label="PID + guard"),
                Line2D([], [], color=VIOLET, lw=4, alpha=0.35, label="Noise-free optimum")]
    ax.legend(handles=handles, loc="lower left")
    right.suptitle("(b) Policy under constant load", fontsize=8)
    save(fig, "behaviour")


def fig_sweep():
    """Best validation return of every sweep configuration: three seeds and their mean."""
    names = {"learning_rate": "learning rate", "lr_decay": "linear lr decay", "gamma": "discount $\\gamma$",
             "log_std_init": "initial log-std", "ent_coef": "entropy coef."}
    rows = {a: 2 + sum(map(len, SWEEP[a].values())) for a in ("PPO", "SAC")}
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.25), sharex=True, layout="constrained",
                             height_ratios=list(rows.values()))
    for ax, algo in zip(axes, ("PPO", "SAC")):
        configs = [("base", "base setting", {})]
        for key, values in SWEEP[algo].items():
            configs += [(f"{key}={v}", names[key] + ("" if v is True else f" = {v:g}"), {key: v}) for v in values]
        configs.append(("combined", "combined", COMBINED[algo]))
        for y, (config, label, changes) in enumerate(configs):
            best = [log.ret.max() / 1e3 for log in validation_logs(f"sweep/{algo}/{config}", SWEEP_SEEDS)]
            ax.plot(best, [y] * len(best), "o", color=COLOR[algo], ms=3, alpha=0.45, mew=0)
            ax.plot(np.mean(best), y, "|", color=COLOR[algo], ms=9, mew=2)
            if config == "base":
                ax.axvline(np.mean(best), color=GRAY, lw=0.7, ls=(0, (4, 3)))
            if changes == TUNED[algo]:
                chosen = y
        ax.set_yticks(range(len(configs)), [label for _, label, _ in configs])
        ax.get_yticklabels()[chosen].set_fontweight("bold")
        ax.set_ylim(len(configs) - 0.5, -0.5)
        ax.set_title(algo, loc="left", pad=2, fontweight="bold")
        ax.grid(axis="y", visible=False)
    axes[1].set(xlabel="Best validation return (×10³)", xticks=[13.85, 13.9, 13.95, 14.0, 14.05, 14.1])
    save(fig, "sweep")


def guard_margin(res):
    """The tuned PID with a larger minimum CHF margin in its guard. (printed only)"""
    t = pd.read_csv("results/pid_guard_margin.csv")
    for scenario in ("nominal", "randomized"):
        print(f"PID + guard, {scenario} environment:")
        rows = [("2.1 (tuned)", *(res.values("PID + guard", scenario, k)[0] for k in ("ret", "chf", "over_limit")))]
        rows += [(f"{r.margin_min:.1f}", r.ret, 100 * r.chf, r.over_limit) for r in t[t.scenario == scenario].itertuples()]
        for margin, ret, chf, over in rows:
            print(f"  minimum margin {margin:>11} degC: return {ret:.0f}, CHF in {chf:.2f}% of episodes, "
                  f"{over:.1f}% of the time above 65 degC")


def chf_late_in_training():
    """CHF rate on the validation workloads over the second half of training. (printed only)"""
    for algo in ("PPO", "SAC"):
        for name in (f"final/{algo}", f"ablation/{algo}/neither feature"):
            chf = np.mean([100 * log.chf[len(log) // 2:].mean() for log in validation_logs(name, TRAIN_SEEDS)])
            print(f"{name}: CHF in {chf:.1f}% of the validation episodes in the second half of training")


# ------------------------------------------------------------------------------- tables
def table_benchmark(res):
    rows = [("PID, no guard", "PID without guard"), ("PID + guard", "PID + guard"), None,
            ("final/PPO", "PPO"), ("final/SAC", "SAC"), None]
    out = [r"\begin{tabular}{lcccccc}", r"\toprule",
           r" & \multicolumn{4}{c}{Nominal environment} & \multicolumn{2}{c}{Randomized environment} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
           r"Controller & Return & CHF (\% of episodes) & $T>65\,^\circ$C (\% of time) & "
           r"$P_\mathrm{cool}/P_\mathrm{comp}$ & Return & CHF (\% of episodes) \\", r"\midrule"]
    for row in rows:
        if row is None:
            out.append(r"\midrule")
            continue
        key, label = row
        cells = [res.cell(key, "nominal", "ret", ".0f"), res.cell(key, "nominal", "chf", ".2f"),
                 res.cell(key, "nominal", "over_limit", ".1f"), res.cell(key, "nominal", "cool_ratio", ".3f"),
                 res.cell(key, "randomized", "ret", ".0f"), res.cell(key, "randomized", "chf", ".2f")]
        out.append(f"{label} & " + " & ".join(cells) + r" \\")
    ref = [res.cell("Steady-state reference", s, "ret", ".0f") for s in ("nominal", "randomized")]
    out += [rf"Steady-state reference & {ref[0]} & -- & -- & -- & {ref[1]} & -- \\", r"\bottomrule", r"\end{tabular}"]
    write_table("benchmark", out)


def table_aging(res):
    out = [r"\begin{tabular}{@{}l@{\hspace{6pt}}c@{\hspace{6pt}}c@{\hspace{6pt}}c@{}}", r"\toprule",
           r"Controller & Return & CHF (\%) & $T>65\,^\circ$C (\%) \\", r"\midrule"]
    for key, label in (("PID + guard", "PID + guard"), ("PID + guard, retuned", "PID + guard, retuned"),
                       ("final/PPO", "PPO, not retrained"), ("final/SAC", "SAC, not retrained"),
                       ("aged/PPO", "PPO, retrained"), ("aged/SAC", "SAC, retrained")):
        over = res.values(key, "aging", "over_limit").mean()
        out.append(f"{label} & {res.cell(key, 'aging', 'ret', '.0f')} & {res.cell(key, 'aging', 'chf', '.2f')} & "
                   f"{over:.1f} " + r"\\")
    write_table("aging", out + [r"\bottomrule", r"\end{tabular}"])


def table_ablations(res):
    """What the agent sees of CHF (state) and what the reward says about it. Randomized environment."""
    def cells(name):
        return f"{res.cell(name, 'randomized', 'ret', '.0f')} & {res.values(name, 'randomized', 'chf').mean():.2f}"

    out = [r"\begin{tabular}{@{}l@{\hspace{6pt}}c@{\hspace{6pt}}c@{\hspace{8pt}}c@{\hspace{6pt}}c@{}}", r"\toprule",
           r" & \multicolumn{2}{c}{PPO} & \multicolumn{2}{c}{SAC} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
           r"Variant & Return & CHF (\%) & Return & CHF (\%) \\", r"\midrule"]
    groups = ((None, (("", "Full method"),)),
              ("State", (("no margin feature", "No CHF margin"), ("no headroom features", "No headroom"),
                         ("neither feature", "Neither"))),
              ("Reward", (("no margin reward", "No margin term"), ("strong margin reward", r"Margin term $\times3$"),
                          ("high CHF penalty", r"CHF penalty $\times10$"))))
    for title, rows in groups:
        if title:
            out += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for key, label in rows:
            names = [f"ablation/{algo}/{key}" if key else f"final/{algo}" for algo in ("PPO", "SAC")]
            out.append(f"{label} & {cells(names[0])} & {cells(names[1])} " + r"\\")
    write_table("ablations", out + [r"\bottomrule", r"\end{tabular}"])


def main():
    res = Results()
    fig_boiling_curves()
    fig_learning_curves(res)
    fig_behaviour()
    fig_sweep()
    table_benchmark(res)
    table_aging(res)
    table_ablations(res)
    guard_margin(res)
    chf_late_in_training()


if __name__ == "__main__":
    main()
