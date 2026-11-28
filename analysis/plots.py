"""Data figures for the csgo-belief-tactics paper; called by analysis/analyze.py (all numbers from its results dict)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "code"))
from figstyle import style, save, PAL  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MAIN = "student_gatv2"
FIGS = []


def reg(fid, caption, section):
    FIGS.append({"id": fid, "path_pdf": f"{fid}.pdf", "path_png": f"{fid}.png", "caption": caption, "section": section,
                 "generator": f"analysis/analyze.py --only {fid}", "provenance": "measured"})


def plain(lbl):
    return (lbl.replace("$\\mu{=}0$", "μ=0").replace("$-$", "−").replace("$K{=}1$", "K=1").replace("$H{=}", "H=").replace("{=}", "=")
            .replace("$", "").replace("\\", "").replace(" [A1+A5]", "").replace(" [A1]", "").replace(" [A3]", "")
            .replace(" [design default]", "").replace(" (final)", ""))


# ----------------------------------------------------------------------------------------------- figure 1: maps
def fig_maps(R, out):
    from mapviz import MapView, C
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.3))
    keep = {"de_inferno": ["BombsiteA", "BombsiteB", "Banana", "Middle", "TSpawn", "CTSpawn", "Apartments", "Arch", "Ruins", "Pit"],
            "de_mirage": ["BombsiteA", "BombsiteB", "Middle", "TSpawn", "CTSpawn", "Apartments", "Connector", "PalaceInterior", "Jungle", "Catwalk"]}
    info = []
    for i, (ax, m) in enumerate(zip(axes, ["de_inferno", "de_mirage"])):
        mv = MapView(m, os.path.join(EXP, "data", "processed", "maps"))
        mv.base(ax, labels=True, label_places=keep[m])
        n_edges = int(np.triu(mv.adj, 1).sum())
        ax.set_title(f"({chr(97 + i)}) {m}: {mv.n} regions, {len(set(mv.region_place))} places, {n_edges} edges", fontsize=8, pad=2)
        info.append((m, mv.n, n_edges))
    save(fig, os.path.join(out, "fig_01_map_regions"), check=False)
    reg("fig_01_map_regions", "Tactical region graphs on the real CS:GO geometry. Grey: NavMesh walkable area (awpy 1.3.1) with the official radar texture; "
        "nodes: region centroids (place-constrained Ward clustering of NavMesh areas); edges: NavMesh adjacency augmented with observed 0.5-s transitions "
        "(training split). Labels name awpy places.", "III")


# ----------------------------------------------------------------------------------------------- figure 2: WP comparison
def fig_wp(R, out):
    style()
    S = R["wp_summary"]
    order = ["student_kd_gatv2", "student_kdmu0_gatv2", "gcn_student", "tab_lgbm_graph_student", "player_gat_student", "student_kd_hgt",
             "settransformer_student", "tab_xgb_student", "tab_lgbm_student", "deepsets_student", "student_hgt", "mlp_student", "tab_logreg_student"]
    order = [k for k in order if k in S and "dBrier_vs_ref_s0" in S[k]]
    fam_col = {"graph": PAL["ally"], "set": PAL["third"], "tabular": PAL["fourth"]}
    fig = plt.figure(figsize=(7.16, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])
    a = fig.add_subplot(gs[0])
    y = np.arange(len(order))[::-1]
    for yi, k in zip(y, order):
        d = S[k]["dBrier_vs_ref_s0"]; c = fam_col[S[k]["family"]]
        a.errorbar(d["delta"] * 1e3, yi, xerr=[[(d["delta"] - d["ci95"][0]) * 1e3], [(d["ci95"][1] - d["delta"]) * 1e3]], fmt="o", ms=3.5, color=c, capsize=2, lw=0.9)
    a.axvline(0, color="#111827", lw=0.7)
    a.set_yticks(y); a.set_yticklabels([plain(S[k]["label"]).replace(" Student", "") for k in order], fontsize=7)
    a.set_xlabel("(a) ΔBrier ×10³ vs. final Student")
    a.grid(axis="y", visible=False)
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=fam_col[f], label=f) for f in ("graph", "set", "tabular")],
             loc="upper right", frameon=False, fontsize=7, handletextpad=0.2)
    # (b) Brier gap to Teacher by time bucket
    b = fig.add_subplot(gs[1])
    T = R["wp_by_time"]; tb = T["runs"]["teacher_hgt_s0"]["brier"]
    for r, lab, c, mk in ((f"{MAIN}_s0", "GATv2 Student", PAL["ally"], "o"), ("settransformer_student_s0", "Set Transformer", PAL["third"], "s"),
                          ("tab_xgb_student_s0", "XGBoost", PAL["fourth"], "^"), ("tab_logreg_student_s0", "Logistic", PAL["neutral"], "v")):
        v = np.array(T["runs"][r]["brier"]) - np.array(tb)
        b.plot(np.arange(5), v * 1e3, marker=mk, ms=3.5, color=c, lw=1.0, label=lab)
    b.axhline(0, color="#111827", lw=0.7)
    b.set_xticks(np.arange(5)); b.set_xticklabels(["0–20", "20–40", "40–60", ">60", "plant"], fontsize=7)
    b.set_ylabel("Brier − Teacher Brier (×10³)", fontsize=7.5)
    b.set_xlabel("(b) Round phase (s since freeze end)")
    b.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=1.4)
    b.set_ylim(min(-1, b.get_ylim()[0]), 45)
    # (c) per-map delta vs Set Transformer
    c = fig.add_subplot(gs[2])
    M = R["wp_by_map"]; dd = M["delta_main_vs_settransformer"]
    yy = np.arange(len(M["maps"]))[::-1]
    for yi, d in zip(yy, dd):
        sig = d["ci95"][1] < 0
        c.errorbar(d["delta"] * 1e3, yi, xerr=[[(d["delta"] - d["ci95"][0]) * 1e3], [(d["ci95"][1] - d["delta"]) * 1e3]], fmt="o", ms=3.5,
                   color=PAL["ally"] if sig else PAL["neutral"], capsize=2, lw=0.9)
    c.axvline(0, color="#111827", lw=0.7)
    c.set_yticks(yy); c.set_yticklabels([m.replace("de_", "") for m in M["maps"]], fontsize=7)
    c.set_xlabel("(c) ΔBrier ×10³ per map"); c.grid(axis="y", visible=False)
    save(fig, os.path.join(out, "fig_02_wp_comparison"))
    reg("fig_02_wp_comparison", "Win-probability prediction from own-team-visible inputs on the test split. (a) Paired Brier difference of each Student "
        "baseline (seed 0) to the final GATv2 Student (seed 0) with 95% match-clustered bootstrap intervals; positive = worse than the final Student. "
        "(b) Brier excess over the full-information HGT Teacher by round phase (single runs). (c) Per-map Brier difference of the final Student to the "
        "strongest non-graph Student (Set Transformer); blue = interval excludes zero.", "VI")


# ----------------------------------------------------------------------------------------------- figure 3: calibration
def fig_calibration(R, out):
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 4.2), gridspec_kw={})
    W = R["reliability_wp"]
    for r, lab, c, mk in ((f"{MAIN}_s0", "GATv2 Student", PAL["ally"], "o"), ("teacher_hgt_s0", "HGT Teacher", PAL["third"], "s"),
                          ("tab_logreg_student_s0", "Logistic (Student)", PAL["neutral"], "v")):
        e = R["wp_summary"][r.rsplit("_s", 1)[0]]["ece"]["per_seed"][r]
        a.plot(W[r]["p_mean"], W[r]["y_mean"], marker=mk, ms=3.2, color=c, lw=1.0, label=f"{lab}, ECE {e:.4f}")
    a.plot([0, 1], [0, 1], color="#9CA3AF", lw=0.7, ls="--")
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
    a.set_xlabel("(a) Predicted win probability"); a.set_ylabel("Observed win rate")
    a.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    S = R["simulator"]
    for v, c, mk in (("h10", PAL["ally"], "o"), ("main", PAL["fourth"], "s"), ("no_bootstrap", PAL["enemy"], "^"), ("value_only", PAL["third"], "D")):
        b.plot(S[v]["reliability"]["p_mean"], S[v]["reliability"]["y_mean"], marker=mk, ms=3.2, color=c, lw=1.0,
               label=f"{plain(S[v]['label']).replace(' (selected)', '').replace(' [design default]', '')}, Brier {S[v]['brier']:.4f}")
    lr = S["_logreg"]["reliability"]
    b.plot(lr["p_mean"], lr["y_mean"], marker="v", ms=3.2, color=PAL["neutral"], lw=1.0, label=f"Logistic, Brier {S['_logreg']['brier']:.4f}")
    b.plot([0, 1], [0, 1], color="#9CA3AF", lw=0.7, ls="--")
    b.set_xlim(0, 1); b.set_ylim(0, 1); b.set_aspect("equal")
    b.set_xlabel("(b) Simulated win probability")
    b.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, handlelength=1.4)
    save(fig, os.path.join(out, "fig_03_calibration"))
    reg("fig_03_calibration", "Reliability diagrams on the test split. (a) Win-probability models after temperature scaling (seed 0; 2.3 M samples). "
        "(b) Multi-agent Monte-Carlo simulator variants (256 rollouts per state, enemy positions sampled from the own-team belief) against a logistic "
        "regression on survival, economy, time and bomb state. Dashed: perfect calibration.", "VI")


# ----------------------------------------------------------------------------------------------- figure 4: belief
def fig_belief(R, out):
    style()
    Bf = R["belief"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={"width_ratios": [1.1, 1.0]})
    rows = [("HMM filter", Bf["hmm"]["filter"], PAL["ally"]), ("Neural filter", Bf["neural"]["filter"], PAL["ally_light"]),
            ("Time prior", Bf["hmm"]["time_prior"], PAL["third"]), ("Last seen", Bf["hmm"]["last_seen"], PAL["fourth"]),
            ("Reach-uniform", Bf["hmm"]["reach_uniform"], PAL["neutral"])]
    w = 0.16
    for i, (lab, m, c) in enumerate(rows):
        a.bar(np.arange(3) + (i - 2) * w, [m["top1"], m["top3"], m["top5"]], width=w, color=c, edgecolor="#374151", lw=0.4, label=lab)
    a.set_xticks(np.arange(3)); a.set_xticklabels(["Top-1", "Top-3", "Top-5"]); a.set_ylabel("Hit rate (hidden enemies)")
    a.set_ylim(0, 0.75); a.set_xlabel("(a) Region-level localisation accuracy")
    a.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    keys = ["0-2", "2-5", "5-10", "10-20", "20-1000000000.0"]
    for lab, m, c, mk in (("HMM filter", Bf["hmm"]["filter"], PAL["ally"], "o"), ("No sound", Bf["hmm_nosound"]["filter"], PAL["enemy"], "s"),
                          ("Time prior", Bf["hmm"]["time_prior"], PAL["third"], "^"), ("Last seen", Bf["hmm"]["last_seen"], PAL["fourth"], "v"),
                          ("Reach-uniform", Bf["hmm"]["reach_uniform"], PAL["neutral"], "D")):
        b.plot(np.arange(5), [m["by_dt"][k]["top3"] for k in keys], marker=mk, ms=3.2, color=c, lw=1.0, label=lab)
    b.set_xticks(np.arange(5)); b.set_xticklabels(["0–2", "2–5", "5–10", "10–20", ">20"])
    b.set_xlabel("(b) Seconds since the enemy was last exposed"); b.set_ylabel("Top-3 hit rate"); b.set_ylim(0, 1.05)
    b.legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, os.path.join(out, "fig_04_belief"))
    n = Bf["hmm"]["filter"]["n"]
    reg("fig_04_belief", f"Enemy-position belief on the test split ({n:,} hidden enemy-frames; 53–57 regions per map). (a) Top-k hit rates of the "
        "belief filters and reference estimates. (b) Top-3 hit rate as a function of the time since the enemy was last exposed. Single deterministic runs.", "VI")


# ----------------------------------------------------------------------------------------------- figure 5: simulator
def fig_simulator(R, out):
    style()
    S = R["simulator"]
    fig = plt.figure(figsize=(7.16, 2.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.0, 1.0])
    a = fig.add_subplot(gs[0])
    order = ["init_true", "value_only", "h5", "h10", "main", "move_uncond", "duel_const", "init_uniform", "move_gnn", "no_bootstrap"]
    short = {"init_true": "H=20 s, oracle enemy init", "value_only": "Value net only", "h5": "H=5 s", "h10": "H=10 s (selected)",
             "main": "H=20 s", "move_uncond": "H=20 s, uncond. movement", "duel_const": "H=20 s, const. duel",
             "init_uniform": "H=20 s, uniform enemy init", "move_gnn": "H=20 s, GNN movement", "no_bootstrap": "Full rollout"}
    y = np.arange(len(order))[::-1]
    for yi, v in zip(y, order):
        c = S[v]; ok = c["dBrier_vs_logreg"]["ci95"][1] < 0
        a.errorbar(c["brier"], yi, xerr=[[c["brier"] - c["brier_ci95"][0]], [c["brier_ci95"][1] - c["brier"]]], fmt="o", ms=3.5, capsize=2, lw=0.9,
                   color=PAL["ally"] if ok else PAL["enemy"])
    a.axvline(S["_logreg"]["brier"], color=PAL["neutral"], lw=0.9, ls="--")
    a.set_yticks(y); a.set_yticklabels([short[v] for v in order], fontsize=7); a.grid(axis="y", visible=False)
    a.set_xlabel("(a) Brier on test states (dashed: logistic)")
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=PAL["ally"], label="beats logistic (CI)"),
                      Line2D([], [], marker="o", ls="", color=PAL["enemy"], label="does not")], loc="upper center", bbox_to_anchor=(0.5, -0.2),
             ncol=2, frameon=False, fontsize=7)
    z = np.load(os.path.join(EXP, "results", "sim", "fidelity", "fidelity_samples.npz"))
    b = fig.add_subplot(gs[1])
    bins = np.linspace(0, 160, 33)
    b.hist(z["real_dur"], bins=bins, density=True, color=PAL["neutral"], alpha=0.55, label="real")
    b.hist(z["sim_dur"], bins=bins, density=True, histtype="step", color=PAL["ally"], lw=1.1, label="simulated")
    F = S["_fidelity"]
    b.set_xlabel("(b) Round duration (s)"); b.set_ylabel("Density"); b.legend(frameon=False, fontsize=7, loc="upper left")
    c = fig.add_subplot(gs[2])
    kb = np.arange(-0.5, 10.5, 1)
    c.hist(z["real_kills"], bins=kb, density=True, color=PAL["neutral"], alpha=0.55, label="real")
    c.hist(z["sim_kills"], bins=kb, density=True, histtype="step", color=PAL["ally"], lw=1.1, label="simulated")
    c.set_xlabel("(c) Kills per round")
    save(fig, os.path.join(out, "fig_05_simulator"))
    reg("fig_05_simulator", f"Multi-agent Monte-Carlo simulator. (a) Brier score with 95% match-clustered bootstrap intervals on {S['_n_states']:,} test states "
        "for each variant; blue = Brier difference to the logistic baseline has an interval below zero. (b, c) Full-round fidelity on "
        f"{F['n_rounds']} test rounds × {F['n_roll']} rollouts from freeze end with true initial positions (real vs. simulated).", "VI")


# ----------------------------------------------------------------------------------------------- figure 6: tactics
def fig_tactics(R, out):
    style()
    Tc = R["tactics"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={})
    for i, side in enumerate(("T", "CT")):
        t = Tc[side]
        for j, (k, lab, c) in enumerate((("winrate_agree", "executed = recommended", PAL["ally"]), ("winrate_disagree", "otherwise", PAL["neutral"]))):
            v = t[k]; ci = t[k + "_ci95"]; x = i + (j - 0.5) * 0.32
            a.bar(x, v, width=0.3, color=c, alpha=0.8, edgecolor="#374151", lw=0.4, label=lab if i == 0 else None)
            a.errorbar(x, v, yerr=[[v - ci[0]], [ci[1] - v]], color="#111827", capsize=2, lw=0.8)
            a.text(x, ci[1] + 0.015, f"n={int(round(t['n_rounds'] * (t['agree_rate'] if j == 0 else 1 - t['agree_rate'])))}", ha="center", fontsize=7)
    a.set_xticks([0, 1]); a.set_xticklabels([f"T side (Δ {100 * Tc['T']['winrate_diff']['delta']:+.1f} pp)", f"CT side (Δ {100 * Tc['CT']['winrate_diff']['delta']:+.1f} pp)"])
    a.set_ylabel("Actual round win rate"); a.set_ylim(0, 0.85); a.set_xlabel("(a) Executed tactic vs. simulator recommendation")
    a.legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    for side, c, mk, off in (("T", PAL["ally"], "o", -0.06), ("CT", PAL["enemy"], "s", 0.06)):
        d = Tc[side]["dose_response_disagree"]
        x = np.arange(len(d)) + off
        v = [q["winrate"] for q in d]; lo = [q["winrate"] - q["ci95"][0] for q in d]; hi = [q["ci95"][1] - q["winrate"] for q in d]
        dd = Tc[side]["dose_low_minus_high"]
        b.errorbar(x, v, yerr=[lo, hi], marker=mk, ms=3.5, color=c, capsize=2, lw=1.0,
                   label=f"{side}: low − high {100 * dd['delta']:+.1f} pp [{100 * dd['ci95'][0]:+.1f}, {100 * dd['ci95'][1]:+.1f}]")
    b.set_xticks([0, 1, 2]); b.set_xticklabels(["low", "middle", "high"])
    b.set_xlabel("(b) Tercile of simulated advantage (rec. − exec.)")
    b.set_ylabel("Actual round win rate"); b.set_ylim(0.2, 0.85)
    b.legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, os.path.join(out, "fig_06_tactics"))
    reg("fig_06_tactics", f"Simulator-based tactic evaluation at freeze end of 600 random test rounds per side (horizon {Tc['horizon_s']:.0f} s). "
        "(a) Actual win rate when the executed tactic equals the recommendation versus otherwise. (b) Rounds where they differ, split into terciles "
        "of the simulated win-probability advantage of the recommended tactic over the executed one. Error bars: 95% match-clustered bootstrap intervals.", "VI")


# ----------------------------------------------------------------------------------------------- figure 7: ablation
def fig_ablation(R, out):
    style()
    A = R["ablation"]
    keys = [k for k in ("abl_noBelief", "abl_noRegion", "abl_noTemporal", "abl_noSound", "abl_noNeg", "abl_noEquip", "abl_noUtil") if k in A and not A[k].get("missing")]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    y = np.arange(len(keys))[::-1]
    for yi, k in zip(y, keys):
        d = A[k]["dBrier_vs_full"]; sig = d["ci95"][0] > 0 or d["ci95"][1] < 0
        ax.errorbar(d["delta"] * 1e3, yi, xerr=[[(d["delta"] - d["ci95"][0]) * 1e3], [(d["ci95"][1] - d["delta"]) * 1e3]], fmt="o" if A[k]["eval"] == "full test" else "D",
                    ms=3.5, capsize=2, lw=0.9, color=(PAL["enemy"] if d["delta"] > 0 else PAL["ally"]) if sig else PAL["neutral"])
    ax.axvline(0, color="#111827", lw=0.7)
    ax.set_yticks(y); ax.set_yticklabels([plain(A[k]["label"]) for k in keys], fontsize=7); ax.grid(axis="y", visible=False)
    ax.set_xlabel("ΔBrier ×10³ vs. full model")
    save(fig, os.path.join(out, "fig_07_ablation"))
    reg("fig_07_ablation", "Single-factor ablations of the GATv2 Student (seed 0, reduced training budget). Paired Brier difference to the full model on "
        "identical test samples with 95% match-clustered bootstrap intervals; red/blue = interval excludes zero (worse/better without the component), "
        "grey = not distinguishable. Diamond: evaluated on every 10th test sample on CPU.", "VI")


# ----------------------------------------------------------------------------------------------- figure 8: tools
def fig_tools(R, out):
    style()
    To = R["tools"]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.4), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0, 1.05]})
    a, b, c, d = axs
    rows = To["turning"]["by_magnitude"]
    for kind, col, mk, off in (("nonkill", PAL["third"], "o", -0.05), ("kill", PAL["enemy"], "s", 0.05)):
        r = [q for q in rows if q["kind"] == kind]
        a.plot(np.arange(3) + off, [q["agreement"] for q in r], marker=mk, ms=3.5, color=col, lw=1.0, label=kind.replace("nonkill", "non-kill"))
    a.axhline(0.5, color="#9CA3AF", lw=0.7, ls=":")
    a.set_xticks([0, 1, 2]); a.set_xticklabels([".03–.05", ".05–.08", ">.08"], fontsize=7)
    a.set_ylabel("Direction = outcome"); a.set_xlabel("(a) |ΔWP| of turning point"); a.set_ylim(0.45, 0.75)
    a.legend(frameon=False, fontsize=7, loc="upper left")
    q = To["pos"]["quartiles"]
    v = [x["death_rate_5s"] for x in q]; lo = [x["death_rate_5s"] - x["ci95"][0] for x in q]; hi = [x["ci95"][1] - x["death_rate_5s"] for x in q]
    b.bar(np.arange(4), v, color=[PAL["enemy"], "#E58A93", PAL["ally_light"], PAL["ally"]], edgecolor="#374151", lw=0.4)
    b.errorbar(np.arange(4), v, yerr=[lo, hi], fmt="none", color="#111827", capsize=2, lw=0.8)
    b.set_xticks(np.arange(4)); b.set_xticklabels(["Q1", "Q2", "Q3", "Q4"]); b.set_ylabel("Death within 5 s")
    b.set_xlabel("(b) POS quartile (Q1 worst)")
    ft, fr_ = To["attribution"]["_fid"]
    c.boxplot([np.log10(fr_ + 1e-5), np.log10(ft + 1e-5)], positions=[0, 1], widths=0.5, showfliers=False, patch_artist=True,
              boxprops=dict(facecolor=PAL["ally_light"], lw=0.6), medianprops=dict(color="#111827", lw=0.8))
    c.set_xticks([0, 1]); c.set_xticklabels(["random-3", "top-3"]); c.set_ylabel("log10 |ΔWP| when cleared")
    c.set_xlabel("(c) Attribution fidelity")
    L = To["latency"]
    parts = [("belief step", L["belief_step"]["p95_ms"]), ("Student forward", L["student_forward"]["p95_ms"]), ("attribution", L["attribution"]["p95_ms"])]
    d.barh(np.arange(3)[::-1], [p[1] for p in parts], color=[PAL["third"], PAL["ally"], PAL["fourth"]], edgecolor="#374151", lw=0.4, height=0.55)
    d.set_yticks(np.arange(3)[::-1]); d.set_yticklabels([p[0] for p in parts], fontsize=7); d.grid(axis="y", visible=False)
    d.set_xlabel(f"(d) p95 ms (total {L['total']['p95_ms']:.0f} ms)")
    save(fig, os.path.join(out, "fig_08_tools"))
    reg("fig_08_tools", "Coaching-tool diagnostics on the test split. (a) Share of win-probability turning points whose direction matches the final round "
        "outcome, by magnitude, for events with and without a kill within ±1 s. (b) Rate of dying within 5 s by position-optimality (POS) quartile, "
        "95% match-clustered bootstrap intervals. (c) Win-probability change when the three most-attributed versus three random regions are cleared "
        "(2,000 frames; log scale, changes below 1e-5 drawn at 1e-5). (d) 95th-percentile latency of one real-time query on 2 CPU threads.", "VII")


def make_figures(R, out, only=None):
    os.makedirs(out, exist_ok=True)
    FIGS.clear()
    fns = [("fig_01_map_regions", fig_maps), ("fig_02_wp_comparison", fig_wp), ("fig_03_calibration", fig_calibration), ("fig_04_belief", fig_belief),
           ("fig_05_simulator", fig_simulator), ("fig_06_tactics", fig_tactics), ("fig_07_ablation", fig_ablation), ("fig_08_tools", fig_tools)]
    for fid, fn in fns:
        if only and only != fid:
            continue
        print("[figure]", fid, flush=True)
        fn(R, out)
    man_p = os.path.join(out, "manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else []
    ids = {f["id"] for f in FIGS}
    man = [m for m in man if m["id"] not in ids] + FIGS
    man.sort(key=lambda m: m["id"])
    json.dump(man, open(man_p, "w"), indent=1)
