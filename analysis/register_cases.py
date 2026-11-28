"""Copy the case-study figures from results/tool/ into figures/ and register them in figures/manifest.json."""
import json, os, shutil
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(EXP, "figures"); TOOL = os.path.join(EXP, "results", "tool")
CASES = [
    ("fig_09_realtime_inferno", "case_inferno_r40205_T_rt20", "realtime_panel", "VII",
     "Real-time advice from own-team-visible information only (de_inferno, PGL Major Antwerp 2022 test match, round 8, T side, query at 20 s). "
     "Top: win probability up to the query time. (a) Region nodes sized by their attribution to the win logit (red = negative, blue = positive), own players "
     "with view cones, enemy-position belief (red contours), strongest support (blue) and threat (red) edges from Integrated-Gradients region-to-player "
     "attribution, and counterfactual moves with their predicted win-probability gain (dashed teal). (b) Region attribution to the win logit. "
     "(c) Occupancy of own (teal) and enemy (red dotted) agents in the Monte-Carlo rollouts of the recommended execute. (d) Win probability of every "
     "candidate execute over 16 belief-sampled enemy configurations × 16 rollouts (box), mean (dot) and CVaR10% (red bar)."),
    ("fig_10_review_inferno", "case_inferno_r40205_T", "review_panel", "VII",
     "Post-match review of the same round. (a) Student win-probability curve with kills and the three largest non-kill turning points. (b)–(d) Map state at "
     "each turning point, zoomed to the action, with the cue tags detected by the tool; hollow crosses show hidden enemies revealed after the round "
     "(display only, never used by the model)."),
    ("fig_11_tactic_mirage", "case_mirage_r37399_T", "tactic_map", "VII",
     "Tactic decision at 15 s after freeze end in a de_mirage test round (ESL Pro League Season 15, round 13, T side, full buy on both sides), same encoding "
     "as Fig. 9; the executed plan (yellow triangle) is the nearest occupancy cluster of the real round; hollow crosses: hidden enemies revealed after the round."),
    ("fig_12_review_mirage", "case_mirage_r37399_T", "review_panel", "VII",
     "Post-match review of the de_mirage round: the T side won after the Student win probability had fallen below 0.1 following two early deaths; panels as in fig_10_review_inferno."),
    ("fig_13_tactic_dust2_ct", "case_dust2_r35904_CT", "tactic_map", "VII",
     "CT-side setup decision at 15 s in a de_dust2 test round (ESL Pro League Season 15, round 15, CT view, full buy on both sides), encoding as in fig_09_realtime_inferno: "
     "the belief concentrates on Outside Long / Long Doors, the executed setup equals the simulator's best setup (CT2), and the five setups span 0.44–0.47 in mean "
     "win probability and 0.22–0.27 in CVaR10%; the round was lost."),
]
man_p = os.path.join(FIG, "manifest.json")
man = json.load(open(man_p)) if os.path.exists(man_p) else []
ids = {c[0] for c in CASES}
man = [m for m in man if m["id"] not in ids]
for fid, case, base, sec, cap in CASES:
    for ext in ("pdf", "png"):
        shutil.copyfile(os.path.join(TOOL, case, f"{base}.{ext}"), os.path.join(FIG, f"{fid}.{ext}"))
    man.append({"id": fid, "path_pdf": f"{fid}.pdf", "path_png": f"{fid}.png", "caption": cap, "section": sec,
                "generator": f"code/review_tool.py (analysis/make_cases.sh), source results/tool/{case}/advice.json", "provenance": "measured"})
man.sort(key=lambda m: m["id"])
json.dump(man, open(man_p, "w"), indent=1)
print("registered", len(CASES), "case figures")
