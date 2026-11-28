"""Stage 2: consolidate parsed demos, split by series/date, and estimate map statistics on TRAIN only.

Outputs (data/processed/):
  demos.csv                demo table with split, map index, global round/frame offsets
  rounds.npy  int32 [nR, ROUND_COLS + extra]   (extra: demo_idx, map_idx, split, prev-round public features)
  frames.npy  float32 [N, FRAME_COLS]
  players.npy int16  [N, 10, PLAYER_COLS]
  smoke_mask.npy / fire_mask.npy  int64 [N] bitmask over regions (active smoke / fire)
  kills.npy damages.npy grenades.npy bombev.npy (global frame indices)
  maps/<map>_stats.npz     augmented adjacency, geodesic, static region features, empirical visibility
                           V[ra, rb, yaw8, smoke2] (counts+spotted), transition counts, spawn priors
  buy_prob.npy float32 [nR, 2, 4]  enemy-buy posterior from public history (T-buy probs, CT-buy probs)
  split_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import R_MAX, load_map  # noqa: E402
from parse_esta import (ROUND_COLS, FRAME_COLS, PLAYER_COLS, PC, KILL_COLS, DMG_COLS, GREN_COLS,  # noqa: E402
                        BOMB_COLS, UTIL_COLS)

MAPS = ["de_ancient", "de_cache", "de_dust2", "de_inferno", "de_mirage", "de_nuke", "de_overpass",
        "de_train", "de_vertigo"]
EXTRA_ROUND_COLS = ["demo_idx", "map_idx", "split", "prev_t_win", "t_loss_streak", "ct_loss_streak",
                    "prev_t_alive", "prev_ct_alive", "prev_planted", "half_first", "round_in_half",
                    "score_diff_t", "is_ot"]
RC = {c: i for i, c in enumerate(ROUND_COLS + EXTRA_ROUND_COLS)}
FCI = {c: i for i, c in enumerate(FRAME_COLS)}
TIME_BUCKETS = [20.0, 40.0, 60.0]  # seconds after freeze end; bucket 4 = post-plant
N_TB = 5
YAW_SECT = 8


def time_bucket(seconds, planted):
    tb = np.searchsorted(np.array(TIME_BUCKETS), seconds, side="right")
    return np.where(planted > 0, 4, tb)


def yaw_sector(yaw50):
    return ((yaw50.astype(np.float32) / 50.0) % 360.0 // (360.0 / YAW_SECT)).astype(np.int64) % YAW_SECT


def bits_of(mask, R=R_MAX):
    """int64 bitmask [N] -> bool [N, R]."""
    return ((mask[:, None] >> np.arange(R, dtype=np.int64)[None, :]) & 1).astype(bool)


def monotonic_seconds(F, rounds_local, tick_rate):
    """awpy 'seconds' restarts at the bomb plant (time since the last phase change). Replace it by a monotonic
    time since freeze end: seconds of the round's first frame + (tick - first tick) / tick rate. In place on F."""
    fs_c, n_c = ROUND_COLS.index("frame_start"), ROUND_COLS.index("n_frames")
    for s, n in zip(rounds_local[:, fs_c], rounds_local[:, n_c]):
        t = F[s:s + n, FCI["tick"]].astype(np.float64)
        F[s:s + n, FCI["seconds"]] = F[s, FCI["seconds"]] + (t - t[0]) / float(tick_rate)
    return F


def consolidate(interim, out):
    meta = [json.loads(l) for l in open(os.path.join(interim, "demos_meta.jsonl"))]
    ok = [m for m in meta if "demoId" in m and m.get("mapName") in MAPS
          and os.path.exists(os.path.join(interim, "demos", f"{m['demoId']}.npz"))]
    df = pd.DataFrame(ok)
    df["series"] = df["hltvUrl"].fillna(df["matchId"])
    # split by series (BO1/BO3 maps stay together), ordered by date: latest ~15% demos test, prior ~10% val
    g = df.groupby("series")["matchDate"].min().sort_values()
    cnt = df.groupby("series").size().loc[g.index].cumsum() / len(df)
    split_of = pd.Series(np.where(cnt <= 0.75, 0, np.where(cnt <= 0.85, 1, 2)), index=g.index)
    df["split"] = df["series"].map(split_of).astype(int)
    df["map_idx"] = df["mapName"].map({m: i for i, m in enumerate(MAPS)})
    df = df.sort_values(["matchDate", "demoId"]).reset_index(drop=True)
    N = int(df["n_frames"].sum()); nR = int(df["n_rounds"].sum())
    os.makedirs(out, exist_ok=True)
    players = np.lib.format.open_memmap(os.path.join(out, "players.npy"), "w+", np.int16, (N, 10, len(PLAYER_COLS)))
    frames = np.lib.format.open_memmap(os.path.join(out, "frames.npy"), "w+", np.float32, (N, len(FRAME_COLS)))
    rounds = np.zeros((nR, len(ROUND_COLS) + len(EXTRA_ROUND_COLS)), dtype=np.int32)
    smoke = np.zeros(N, dtype=np.int64); fire = np.zeros(N, dtype=np.int64)
    ev = {k: [] for k in ["kills", "damages", "grenades", "bombev"]}
    fo = ro = 0
    df["frame_offset"] = 0; df["round_offset"] = 0
    for i, m in df.iterrows():
        z = np.load(os.path.join(interim, "demos", f"{m['demoId']}.npz"))
        P, F, R = z["players"], z["frames"].copy(), z["rounds"].copy()
        n, r = len(F), len(R)
        F = monotonic_seconds(F, R, m["tickRate"] or 128)
        df.loc[i, "frame_offset"] = fo; df.loc[i, "round_offset"] = ro
        F[:, FCI["round_idx"]] += ro
        R[:, ROUND_COLS.index("frame_start")] += fo
        R[:, ROUND_COLS.index("plant_frame")] = np.where(R[:, ROUND_COLS.index("plant_frame")] >= 0,
                                                         R[:, ROUND_COLS.index("plant_frame")] + R[:, ROUND_COLS.index("frame_start")], -1)
        players[fo:fo + n] = P; frames[fo:fo + n] = F
        rounds[ro:ro + r, :len(ROUND_COLS)] = R
        rounds[ro:ro + r, RC["demo_idx"]] = i; rounds[ro:ro + r, RC["map_idx"]] = m["map_idx"]
        rounds[ro:ro + r, RC["split"]] = m["split"]
        # public history features of each round (only information available to both teams)
        t_ls = ct_ls = 0; prev_win = -1; pta = pca = 5; ppl = 0
        last_side_score = None
        fs = R[:, ROUND_COLS.index("frame_start")] - fo
        for k in range(r):
            rn = R[k, 0]
            half_first = int(rn in (1, 16) or (rn > 30 and (rn - 31) % 3 == 0))
            if half_first:
                t_ls = ct_ls = 0; prev_win = -1; pta = pca = 5; ppl = 0
            rih = (rn - 1) % 15 if rn <= 30 else (rn - 31) % 3
            rounds[ro + k, RC["prev_t_win"]:RC["is_ot"] + 1] = [prev_win, t_ls, ct_ls, pta, pca, ppl, half_first, rih,
                                                                 R[k, ROUND_COLS.index("t_score")] - R[k, ROUND_COLS.index("ct_score")],
                                                                 int(rn > 30)]
            tw = R[k, 1]
            last = fs[k] + R[k, ROUND_COLS.index("n_frames")] - 1
            pta, pca = int(F[last, FCI["t_alive"]]), int(F[last, FCI["ct_alive"]])
            ppl = int(R[k, ROUND_COLS.index("plant_frame")] >= 0)
            prev_win = tw
            if tw: t_ls = 0; ct_ls += 1
            else: ct_ls = 0; t_ls += 1
        U = z["utility"]
        if len(U):
            reg = U[:, 5].astype(np.int64); fr = U[:, 0].astype(np.int64) + fo
            ok_ = (reg >= 0) & (reg < R_MAX)
            for typ, arr in ((0, smoke), (1, fire)):
                sel = ok_ & (U[:, 1] == typ)
                np.bitwise_or.at(arr, fr[sel], np.left_shift(np.int64(1), reg[sel]))
        for k in ev:
            e = z[k].copy()
            if len(e):
                e[:, 0] += ro
                e[:, 1] += fo
                if k == "grenades":
                    e[:, 2] += fo
            ev[k].append(e)
        fo += n; ro += r
    np.save(os.path.join(out, "rounds.npy"), rounds)
    np.save(os.path.join(out, "smoke_mask.npy"), smoke); np.save(os.path.join(out, "fire_mask.npy"), fire)
    for k, lst in ev.items():
        np.save(os.path.join(out, f"{k}.npy"), np.concatenate(lst).astype(np.float32))
    players.flush(); frames.flush()
    df.to_csv(os.path.join(out, "demos.csv"), index=False)
    return df


def map_statistics(out, maps_dir):
    """Empirical adjacency, geodesics, visibility and transition statistics per map (TRAIN split only)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    P = np.load(os.path.join(out, "players.npy"), mmap_mode="r")
    F = np.load(os.path.join(out, "frames.npy"), mmap_mode="r")
    Rr = np.load(os.path.join(out, "rounds.npy"))
    smoke = np.load(os.path.join(out, "smoke_mask.npy"))
    fround = F[:, FCI["round_idx"]].astype(np.int64)
    split_f = Rr[fround, RC["split"]]
    map_f = Rr[fround, RC["map_idx"]]
    places_all = set()
    for mi, m in enumerate(MAPS):
        if os.path.exists(os.path.join(maps_dir, f"{m}.npz")):
            places_all |= set(load_map(m, maps_dir)["region_place"].tolist())
    place_vocab = sorted(places_all)
    for mi, m in enumerate(MAPS):
        idx = np.where((map_f == mi) & (split_f == 0))[0]
        if len(idx) == 0:
            continue
        g = load_map(m, maps_dir); R = int(g["n_regions"])
        trans = np.zeros((2, N_TB, R_MAX, R_MAX), dtype=np.int64)
        vis_n = np.zeros(R_MAX * R_MAX * YAW_SECT * 2, dtype=np.int64); vis_s = np.zeros_like(vis_n)
        spawn = np.zeros((2, R_MAX), dtype=np.int64)
        occ = np.zeros((2, N_TB, R_MAX), dtype=np.int64)
        for c0 in range(0, len(idx), 400_000):
            ii = idx[c0:c0 + 400_000]
            p = np.asarray(P[ii]); f = np.asarray(F[ii])
            reg = p[:, :, PC["region"]].astype(np.int64)
            alive = (p[:, :, PC["flags"]] & 1) > 0
            tb = time_bucket(f[:, FCI["seconds"]], f[:, FCI["bomb_planted"]])
            # transitions to the next frame of the same round
            nxt = np.minimum(ii + 1, len(F) - 1)
            same = fround[nxt] == fround[ii]
            pn = np.asarray(P[nxt]); regn = pn[:, :, PC["region"]].astype(np.int64)
            alive_n = (pn[:, :, PC["flags"]] & 1) > 0
            for s in range(2):
                sl = slice(0, 5) if s == 0 else slice(5, 10)
                ok = same[:, None] & alive[:, sl] & alive_n[:, sl]
                a = reg[:, sl][ok]; b = regn[:, sl][ok]; t = np.broadcast_to(tb[:, None], ok.shape)[ok]
                np.add.at(trans[s], (t, a, b), 1)
                okk = alive[:, sl]
                np.add.at(occ[s], (np.broadcast_to(tb[:, None], okk.shape)[okk], reg[:, sl][okk]), 1)
            first = f[:, FCI["round_idx"]] != F[np.maximum(ii - 1, 0), FCI["round_idx"]]
            first |= ii == 0
            for s in range(2):
                sl = slice(0, 5) if s == 0 else slice(5, 10)
                ok = first[:, None] & alive[:, sl]
                np.add.at(spawn[s], reg[:, sl][ok], 1)
            # empirical visibility: observer i (side s) at ra with yaw sector th, enemy j at rb
            yaw = yaw_sector(p[:, :, PC["yaw50"]])
            sm = smoke[ii]
            spotted_by = p[:, :, PC["spotted_by"]].astype(np.int64)
            for s in range(2):
                obs = range(0, 5) if s == 0 else range(5, 10)
                tgt = range(5, 10) if s == 0 else range(0, 5)
                for i in obs:
                    for j in tgt:
                        ok = alive[:, i] & alive[:, j]
                        ra, rb, th = reg[ok, i], reg[ok, j], yaw[ok, i]
                        smk = (((sm[ok] >> ra) & 1) | ((sm[ok] >> rb) & 1)).astype(np.int64)
                        key = ((ra * R_MAX + rb) * YAW_SECT + th) * 2 + smk
                        sp = ((spotted_by[ok, j] >> (i % 5)) & 1)
                        vis_n += np.bincount(key, minlength=len(vis_n))
                        vis_s += np.bincount(key, weights=sp, minlength=len(vis_s)).astype(np.int64)
        # augmented adjacency = nav adjacency U observed 0.5 s transitions (>= 5 times)
        tr_all = trans.sum((0, 1))[:R, :R]
        emp = (tr_all >= 5) & ~np.eye(R, dtype=bool)
        adj = g["region_adj"][:R, :R] | emp | emp.T
        c = np.stack([g["region_cx"], g["region_cy"], g["region_cz"]], 1)
        dist = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))
        W = csr_matrix(np.where(adj, np.maximum(dist, 1.0), 0.0))
        geo = dijkstra(W, directed=False)
        geo = np.where(np.isfinite(geo), geo, np.nanmax(np.where(np.isfinite(geo), geo, np.nan)) * 1.5)
        names = g["region_place"].tolist()
        def dist_to(sel):
            return geo[:, sel].min(1) if len(sel) else np.full(R, geo.max())
        siteA = [k for k in range(R) if names[k] == "BombsiteA"]; siteB = [k for k in range(R) if names[k] == "BombsiteB"]
        sp_t = spawn[0, :R].argmax(); sp_ct = spawn[1, :R].argmax()
        Vn = vis_n.reshape(R_MAX, R_MAX, YAW_SECT, 2); Vs = vis_s.reshape(R_MAX, R_MAX, YAW_SECT, 2)
        # Beta(0.5, 20) prior shrinks rarely observed pairs towards "not visible"
        Vp = (Vs + 0.5) / (Vn + 20.5)
        vis_any = (Vs.sum((2, 3)) + 0.5) / (Vn.sum((2, 3)) + 20.5)
        stat = np.zeros((R_MAX, 12), dtype=np.float32)
        stat[:R, 0] = np.log1p(g["region_size"]) / 15.0
        stat[:R, 1] = (g["region_cz"] - g["region_cz"].mean()) / 300.0
        stat[:R, 2] = dist_to(siteA) / RUN_SPEED / 30.0
        stat[:R, 3] = dist_to(siteB) / RUN_SPEED / 30.0
        stat[:R, 4] = geo[:, sp_t] / RUN_SPEED / 30.0
        stat[:R, 5] = geo[:, sp_ct] / RUN_SPEED / 30.0
        stat[:R, 6] = [n == "BombsiteA" for n in names]
        stat[:R, 7] = [n == "BombsiteB" for n in names]
        stat[:R, 8] = vis_any[:R, :R].sum(1) / 5.0
        stat[:R, 9] = vis_any[:R, :R].sum(0) / 5.0
        stat[:R, 10] = 1.0  # valid
        stat[:R, 11] = adj.sum(1) / 8.0
        place_id = np.zeros(R_MAX, dtype=np.int64)
        place_id[:R] = [place_vocab.index(n) + 1 for n in names]
        geo_p = np.full((R_MAX, R_MAX), geo.max() * 2, dtype=np.float32); geo_p[:R, :R] = geo
        adj_p = np.zeros((R_MAX, R_MAX), dtype=bool); adj_p[:R, :R] = adj
        cen = np.zeros((R_MAX, 3), dtype=np.float32); cen[:R] = c
        np.savez(os.path.join(out, "maps", f"{m}_stats.npz"), trans=trans, occ=occ, spawn=spawn,
                 vis_n=Vn, vis_s=Vs, V=Vp.astype(np.float32), vis_any=vis_any.astype(np.float32),
                 adj=adj_p, geo=geo_p, static=stat, place_id=place_id, centroid=cen, n_regions=R,
                 nav_adj_edges=int(g["region_adj"].sum() // 2), emp_extra_edges=int((emp & ~g["region_adj"][:R, :R]).sum() // 2))
        nt = (Vn.sum()); ns = Vs.sum()
        print(f"{m}: train frames={len(idx)} R={R} adj_edges={int(adj.sum()//2)} (+{int((emp & ~g['region_adj'][:R,:R]).sum()//2)} empirical) "
              f"spot_rate={ns/max(nt,1):.4f} T->CT spawn geo={geo[sp_t, sp_ct]:.0f}", flush=True)
    with open(os.path.join(out, "place_vocab.json"), "w") as f:
        json.dump(place_vocab, f)


RUN_SPEED = 250.0


def buy_model(out):
    """Enemy buy-type posterior from public history (A4 prior). Multinomial LR fitted on TRAIN rounds."""
    from sklearn.linear_model import LogisticRegression
    Rr = np.load(os.path.join(out, "rounds.npy"))
    def feats(side):
        ls = Rr[:, RC["t_loss_streak"]] if side == 0 else Rr[:, RC["ct_loss_streak"]]
        won_prev = (Rr[:, RC["prev_t_win"]] == (1 if side == 0 else 0)).astype(float)
        nprev = (Rr[:, RC["prev_t_win"]] < 0).astype(float)
        alive_prev = Rr[:, RC["prev_t_alive"]] if side == 0 else Rr[:, RC["prev_ct_alive"]]
        X = np.stack([np.minimum(ls, 5) == k for k in range(6)] + [won_prev, nprev, alive_prev / 5.0,
                      Rr[:, RC["prev_planted"]], Rr[:, RC["half_first"]], Rr[:, RC["round_in_half"]] == 1,
                      Rr[:, RC["round_in_half"]] / 15.0, Rr[:, RC["is_ot"]], np.full(len(Rr), side)], 1).astype(float)
        return X
    prob = np.zeros((len(Rr), 2, 4), dtype=np.float32)
    res = {}
    tr = Rr[:, RC["split"]] == 0
    for side, col in ((0, "t_buy"), (1, "ct_buy")):
        X = feats(side); y = Rr[:, RC[col]]
        ok = tr & (y >= 0)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X[ok], y[ok])
        pr = np.zeros((len(Rr), 4)); pr[:, clf.classes_] = clf.predict_proba(X)
        prob[:, side] = pr
        from sklearn.metrics import f1_score
        for sp in (1, 2):
            s = (Rr[:, RC["split"]] == sp) & (y >= 0)
            res[f"{col}_macroF1_split{sp}"] = float(f1_score(y[s], pr[s].argmax(1), average="macro"))
            # rule baseline: "previous round outcome" -> won previous: Full Buy; lost: Full Eco if streak<2 else Full Buy
            won = (Rr[s, RC["prev_t_win"]] == (1 if side == 0 else 0))
            rule = np.where(won | (Rr[s, RC["prev_t_win"]] < 0), 3, 0)
            rule = np.where(Rr[s, RC["half_first"]] == 1, 0, rule)
            res[f"{col}_rule_macroF1_split{sp}"] = float(f1_score(y[s], rule, average="macro"))
    np.save(os.path.join(out, "buy_prob.npy"), prob)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--skip_consolidate", action="store_true")
    ap.add_argument("--patch_seconds", action="store_true",
                    help="one-off migration: make 'seconds' monotonic in an existing frames.npy, then exit")
    a = ap.parse_args()
    if a.patch_seconds:
        df = pd.read_csv(os.path.join(a.out, "demos.csv"))
        F = np.load(os.path.join(a.out, "frames.npy"), mmap_mode="r+"); Rr = np.load(os.path.join(a.out, "rounds.npy"))
        before = int((np.diff(F[:, FCI["seconds"]]) < -1).sum())
        for _, m in df.iterrows():
            ro, nr = int(m["round_offset"]), int(m["n_rounds"])
            Rl = Rr[ro:ro + nr, :len(ROUND_COLS)].copy()
            monotonic_seconds(F, Rl, m["tickRate"] or 128)   # frame_start in rounds.npy is already global
        F.flush()
        same_round = F[1:, FCI["round_idx"]] == F[:-1, FCI["round_idx"]]
        after = int(((np.diff(F[:, FCI["seconds"]]) < 0) & same_round).sum())
        print(f"patched seconds: backward jumps before={before} (incl. round boundaries), within-round after={after}")
        raise SystemExit(0)
    if not a.skip_consolidate:
        df = consolidate(a.interim, a.out)
    else:
        df = pd.read_csv(os.path.join(a.out, "demos.csv"))
    map_statistics(a.out, a.maps)
    buy = buy_model(a.out)
    Rr = np.load(os.path.join(a.out, "rounds.npy"))
    summ = {"n_demos": int(len(df)), "n_rounds": int(len(Rr)), "n_frames": int(df["n_frames"].sum()),
            "by_split": {}, "by_map": {}, "buy_model": buy}
    for sp, name in enumerate(["train", "val", "test"]):
        d = df[df["split"] == sp]
        summ["by_split"][name] = {"demos": int(len(d)), "series": int(d["series"].nunique()),
                                  "rounds": int(d["n_rounds"].sum()), "frames": int(d["n_frames"].sum()),
                                  "date_min": str(pd.to_datetime(d["matchDate"].min(), unit="ms").date()),
                                  "date_max": str(pd.to_datetime(d["matchDate"].max(), unit="ms").date())}
    for m, d in df.groupby("mapName"):
        summ["by_map"][m] = {s: int((d["split"] == i).sum()) for i, s in enumerate(["train", "val", "test"])}
    with open(os.path.join(a.out, "split_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))
