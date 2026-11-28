"""Stage 1: stream-parse ESTA (.json.xz inside the GitHub tarball) into compact per-demo arrays.

Streaming: the tarball is read sequentially ("r|gz"); every member is decompressed and parsed
in a worker process (<= 8), converted to int16/float32 arrays and written as one .npz per demo.
Nothing is extracted to disk; at most `--workers` demos are held in memory.

Per-demo output  <out>/demos/<demoId>.npz  (np.savez, uncompressed so later stages can concatenate):
  rounds  int32 [nR, len(ROUND_COLS)]
  frames  float32 [nF, len(FRAME_COLS)]
  players int16 [nF, 10, len(PLAYER_COLS)]   slots 0-4 = T, 5-9 = CT (sorted by steamID per round)
  kills / damages / grenades / bombev / utility  float32 event tables (columns below)
and a JSON line with demo metadata appended to <out>/demos_meta.jsonl.
"""
from __future__ import annotations

import argparse
import io
import json
import lzma
import os
import sys
import tarfile
import time
import traceback
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geometry import AreaLocator, load_map  # noqa: E402

WEAPONS = ["", "Knife", "C4", "Zeus x27",
           "Glock-18", "USP-S", "P2000", "P250", "Dual Berettas", "Five-SeveN", "Tec-9", "CZ75 Auto",
           "Desert Eagle", "R8 Revolver",
           "MAC-10", "MP9", "MP7", "MP5-SD", "UMP-45", "P90", "PP-Bizon",
           "Nova", "XM1014", "Sawed-Off", "MAG-7", "M249", "Negev",
           "Galil AR", "FAMAS", "AK-47", "M4A4", "M4A1", "SG 553", "AUG",
           "SSG 08", "AWP", "SCAR-20", "G3SG1",
           "Smoke Grenade", "Flashbang", "HE Grenade", "Molotov", "Incendiary Grenade", "Decoy Grenade",
           "World", "Other"]
WID = {w: i for i, w in enumerate(WEAPONS)}
# weapon category: 0 none/knife/other, 1 pistol, 2 smg, 3 heavy, 4 rifle, 5 sniper(AWP/autos), 6 scout, 7 grenade, 8 bomb
WCAT = np.zeros(len(WEAPONS), dtype=np.int8)
for w, i in WID.items():
    if i in range(4, 14): WCAT[i] = 1
    elif i in range(14, 21): WCAT[i] = 2
    elif i in range(21, 27): WCAT[i] = 3
    elif i in range(27, 34): WCAT[i] = 4
    elif w in ("AWP", "SCAR-20", "G3SG1"): WCAT[i] = 5
    elif w == "SSG 08": WCAT[i] = 6
    elif i in range(38, 44): WCAT[i] = 7
    elif w == "C4": WCAT[i] = 8
PRIMARY_RANK = {c: r for r, c in enumerate([0, 1, 2, 3, 6, 4, 5])}  # higher is "more primary"

ROUND_COLS = ["round_num", "t_win", "end_reason", "t_buy", "ct_buy", "t_eq", "ct_eq", "t_score", "ct_score",
              "plant_frame", "frame_start", "n_frames", "t_spend", "ct_spend", "t_start_eq", "ct_start_eq"]
END_REASONS = ["TargetBombed", "BombDefused", "CTWin", "TerroristsWin", "TargetSaved", "Other"]
BUY_TYPES = ["Full Eco", "Semi Eco", "Semi Buy", "Full Buy"]
FRAME_COLS = ["round_idx", "tick", "seconds", "clock", "bomb_planted", "bombsite", "bomb_x", "bomb_y", "bomb_z",
              "t_alive", "ct_alive", "t_eqval", "ct_eqval", "is_kill_frame", "bomb_region", "t_util", "ct_util"]
PLAYER_COLS = ["x", "y", "z", "yaw50", "hp", "armor", "flags", "active_w", "primary_w", "secondary_w", "nades",
               "eqval", "cash", "spotted_by", "area", "region", "speed", "fires", "dmg_taken", "dmg_dealt"]
PC = {c: i for i, c in enumerate(PLAYER_COLS)}
FLAG_BITS = ["isAlive", "hasHelmet", "hasDefuse", "hasBomb", "isBlinded", "isDucking", "isWalking", "isScoped",
             "isReloading", "isPlanting", "isDefusing", "isAirborne"]
KILL_COLS = ["round_idx", "frame", "att_slot", "vic_slot", "weapon", "headshot", "thru_smoke", "att_blinded",
             "is_trade", "distance", "att_x", "att_y", "att_z", "vic_x", "vic_y", "vic_z", "seconds", "assist_slot",
             "flash_assist_slot"]
DMG_COLS = ["round_idx", "frame", "att_slot", "vic_slot", "hp_dmg", "armor_dmg", "weapon", "distance", "seconds",
            "att_x", "att_y", "att_z"]
GREN_COLS = ["round_idx", "throw_frame", "destroy_frame", "thrower_slot", "type", "x", "y", "z", "region",
             "thrower_x", "thrower_y", "throw_seconds"]
GREN_TYPES = ["Smoke Grenade", "Flashbang", "HE Grenade", "Molotov", "Incendiary Grenade", "Decoy Grenade"]
BOMB_COLS = ["round_idx", "frame", "slot", "action", "site"]
BOMB_ACTIONS = ["plant_begin", "plant", "plant_abort", "defuse_start", "defuse", "defuse_aborted", "Other"]
UTIL_COLS = ["frame", "type", "x", "y", "z", "region"]  # active smokes (0) and fires (1) per frame

_LOC = {}


def _locator(map_name, maps_dir):
    if map_name not in _LOC:
        p = os.path.join(maps_dir, f"{map_name}.npz")
        _LOC[map_name] = AreaLocator(load_map(map_name, maps_dir)) if os.path.exists(p) else None
    return _LOC[map_name]


def _clock_to_sec(s):
    try:
        m, sec = s.split(":"); return 60 * int(m) + int(sec)
    except Exception:
        return -1


def _nade_pack(inv):
    s = f = mo = he = de = 0
    for it in inv or []:
        n = it.get("weaponName", "")
        c = int(it.get("ammoInMagazine") or 0) + int(it.get("ammoInReserve") or 0)
        c = max(c, 1)
        if n == "Smoke Grenade": s += c
        elif n == "Flashbang": f += c
        elif n in ("Molotov", "Incendiary Grenade"): mo += c
        elif n == "HE Grenade": he += c
        elif n == "Decoy Grenade": de += c
    return min(s, 1) | (min(f, 2) << 1) | (min(mo, 1) << 3) | (min(he, 1) << 4) | (min(de, 1) << 5)


def _weapons(inv):
    prim, sec, best = 0, 0, -1
    for it in inv or []:
        w = WID.get(it.get("weaponName", ""), WID["Other"])
        c = int(WCAT[w])
        if c == 1 and sec == 0:
            sec = w
        if c in PRIMARY_RANK and c not in (0, 1) and PRIMARY_RANK[c] > best:
            best, prim = PRIMARY_RANK[c], w
    return prim, sec


def parse_demo(raw: bytes, path: str, out_dir: str, maps_dir: str):
    import orjson
    d = orjson.loads(lzma.decompress(raw))
    map_name = d.get("mapName", "")
    loc = _locator(map_name, maps_dir)
    if loc is None:
        return {"path": path, "skip": f"no geometry for {map_name}"}
    demo_id = d.get("demoId") or os.path.basename(path).split(".")[0]
    rounds, frames, players = [], [], []
    kills, dmgs, grens, bombs, utils = [], [], [], [], []
    stats = {"rounds_total": 0, "rounds_kept": 0, "frames_total": 0, "excl_warmup": 0, "excl_short": 0,
             "excl_noside": 0, "excl_players": 0}
    fcount = 0
    for r in d.get("gameRounds") or []:
        stats["rounds_total"] += 1
        fr = r.get("frames") or []
        stats["frames_total"] += len(fr)
        # frames run until endOfficialTick (~5 s after the round is decided): keep only frames up to endTick
        end_tick = r.get("endTick")
        if end_tick:
            n0 = len(fr)
            fr = [f for f in fr if f["tick"] <= end_tick]
            stats["frames_after_end"] = stats.get("frames_after_end", 0) + n0 - len(fr)
        if r.get("isWarmup"):
            stats["excl_warmup"] += 1; continue
        if r.get("winningSide") not in ("T", "CT"):
            stats["excl_noside"] += 1; continue
        if len(fr) < 10:
            stats["excl_short"] += 1; continue
        # slot assignment from the first frame with 5 players per side
        slot = {}
        ok = False
        for f in fr[:6]:
            tp = (f.get("t") or {}).get("players") or []
            cp = (f.get("ct") or {}).get("players") or []
            if len(tp) == 5 and len(cp) == 5:
                for k, p in enumerate(sorted(tp, key=lambda q: q["steamID"])): slot[p["steamID"]] = k
                for k, p in enumerate(sorted(cp, key=lambda q: q["steamID"])): slot[p["steamID"]] = 5 + k
                ok = True; break
        if not ok:
            stats["excl_players"] += 1; continue
        ridx = len(rounds)
        nF = len(fr)
        P = np.zeros((nF, 10, len(PLAYER_COLS)), dtype=np.float64)
        F = np.zeros((nF, len(FRAME_COLS)), dtype=np.float64)
        ticks = np.array([f["tick"] for f in fr], dtype=np.int64)
        for k, f in enumerate(fr):
            bomb = f.get("bomb") or {}
            site = f.get("bombsite") or ""
            F[k, :14] = [ridx, f["tick"], f.get("seconds") or 0.0, _clock_to_sec(f.get("clockTime", "")),
                         float(bool(f.get("bombPlanted"))), {"A": 1, "B": 2}.get(site, 0),
                         bomb.get("x") or 0.0, bomb.get("y") or 0.0, bomb.get("z") or 0.0,
                         (f.get("t") or {}).get("alivePlayers") or 0, (f.get("ct") or {}).get("alivePlayers") or 0,
                         (f.get("t") or {}).get("teamEqVal") or 0, (f.get("ct") or {}).get("teamEqVal") or 0,
                         float(bool(f.get("isKillFrame")))]
            F[k, 15] = (f.get("t") or {}).get("totalUtility") or 0
            F[k, 16] = (f.get("ct") or {}).get("totalUtility") or 0
            for side in ("t", "ct"):
                for p in (f.get(side) or {}).get("players") or []:
                    s = slot.get(p["steamID"])
                    if s is None:
                        continue
                    flags = 0
                    for b, name in enumerate(FLAG_BITS):
                        if p.get(name): flags |= (1 << b)
                    prim, sec = _weapons(p.get("inventory"))
                    spot = 0
                    for sid in p.get("spotters") or []:
                        e = slot.get(sid)
                        if e is not None and (e < 5) != (s < 5):
                            spot |= 1 << (e % 5)
                    vx, vy = p.get("velocityX") or 0.0, p.get("velocityY") or 0.0
                    P[k, s, :14] = [p["x"], p["y"], p["z"], (p.get("viewX") or 0.0) * 50.0, p.get("hp") or 0,
                                    p.get("armor") or 0, flags, WID.get(p.get("activeWeapon") or "", WID["Other"]),
                                    prim, sec, _nade_pack(p.get("inventory")), p.get("equipmentValue") or 0,
                                    p.get("cash") or 0, spot]
                    P[k, s, PC["speed"]] = np.hypot(vx, vy)
            for u in f.get("smokes") or []:
                utils.append([fcount + k, 0, u["x"], u["y"], u["z"], -1])
            for u in f.get("fires") or []:
                utils.append([fcount + k, 1, u["x"], u["y"], u["z"], -1])
        # awpy 'seconds' restarts at the bomb plant -> monotonic time since freeze end from ticks
        tr = float(d.get("tickRate") or 128)
        F[:, 2] = F[0, 2] + (ticks - ticks[0]) / tr
        alive = (P[:, :, PC["flags"]].astype(np.int64) & 1) > 0
        # area / region of every alive player position
        xs, ys, zs = P[:, :, 0].ravel(), P[:, :, 1].ravel(), P[:, :, 2].ravel()
        areas = loc.area(xs, ys, zs).reshape(nF, 10)
        P[:, :, PC["area"]] = np.where(alive, areas, -1)
        P[:, :, PC["region"]] = np.where(alive, loc.region[areas], -1)
        bomb_reg = loc.region_of(F[:, 6], F[:, 7], F[:, 8])
        F[:, 14] = bomb_reg

        def mono(tick):  # monotonic seconds since freeze end for an event tick
            return float(F[0, 2] + (tick - ticks[0]) / tr)

        def fidx(tick):
            return int(min(np.searchsorted(ticks, tick, side="left"), nF - 1))
        for e in [e for e in (r.get("weaponFires") or []) if not end_tick or e["tick"] <= end_tick]:
            s = slot.get(e.get("playerSteamID"))
            if s is not None:
                P[fidx(e["tick"]), s, PC["fires"]] += 1
        for e in [e for e in (r.get("damages") or []) if not end_tick or e["tick"] <= end_tick]:
            a = slot.get(e.get("attackerSteamID")); v = slot.get(e.get("victimSteamID"))
            k = fidx(e["tick"])
            hp = e.get("hpDamageTaken") or 0
            if v is not None: P[k, v, PC["dmg_taken"]] += hp
            if a is not None and v is not None and (a < 5) != (v < 5): P[k, a, PC["dmg_dealt"]] += hp
            dmgs.append([ridx, fcount + k, -1 if a is None else a, -1 if v is None else v, hp,
                         e.get("armorDamageTaken") or 0, WID.get(e.get("weapon") or "", WID["Other"]),
                         e.get("distance") or 0.0, mono(e["tick"]),
                         e.get("attackerX") or 0.0, e.get("attackerY") or 0.0, e.get("attackerZ") or 0.0])
        for e in [e for e in (r.get("kills") or []) if not end_tick or e["tick"] <= end_tick]:
            a = slot.get(e.get("attackerSteamID")); v = slot.get(e.get("victimSteamID"))
            asd = slot.get(e.get("assisterSteamID")); fl = slot.get(e.get("flashThrowerSteamID"))
            kills.append([ridx, fcount + fidx(e["tick"]), -1 if a is None else a, -1 if v is None else v,
                          WID.get(e.get("weapon") or "", WID["Other"]), float(bool(e.get("isHeadshot"))),
                          float(bool(e.get("thruSmoke"))), float(bool(e.get("attackerBlinded"))),
                          float(bool(e.get("isTrade"))), e.get("distance") or 0.0,
                          e.get("attackerX") or 0.0, e.get("attackerY") or 0.0, e.get("attackerZ") or 0.0,
                          e.get("victimX") or 0.0, e.get("victimY") or 0.0, e.get("victimZ") or 0.0,
                          mono(e["tick"]), -1 if asd is None else asd, -1 if fl is None else fl])
        for e in [e for e in (r.get("grenades") or []) if not end_tick or e["throwTick"] <= end_tick]:
            t = e.get("grenadeType", "")
            if t not in GREN_TYPES:
                continue
            s = slot.get(e.get("throwerSteamID"))
            gx, gy, gz = e.get("grenadeX") or 0.0, e.get("grenadeY") or 0.0, e.get("grenadeZ") or 0.0
            grens.append([ridx, fcount + fidx(e["throwTick"]), fcount + fidx(e.get("destroyTick") or e["throwTick"]),
                          -1 if s is None else s, GREN_TYPES.index(t), gx, gy, gz,
                          int(loc.region_of([gx], [gy], [gz])[0]), e.get("throwerX") or 0.0,
                          e.get("throwerY") or 0.0, mono(e["throwTick"])])
        for e in [e for e in (r.get("bombEvents") or []) if not end_tick or e["tick"] <= end_tick]:
            s = slot.get(e.get("playerSteamID"))
            act = e.get("bombAction", "Other")
            bombs.append([ridx, fcount + fidx(e["tick"]), -1 if s is None else s,
                          BOMB_ACTIONS.index(act) if act in BOMB_ACTIONS else len(BOMB_ACTIONS) - 1,
                          {"A": 1, "B": 2}.get(e.get("bombSite") or "", 0)])
        pt = r.get("bombPlantTick")
        er = r.get("roundEndReason", "Other")
        rounds.append([r.get("roundNum") or 0, int(r["winningSide"] == "T"),
                       END_REASONS.index(er) if er in END_REASONS else len(END_REASONS) - 1,
                       BUY_TYPES.index(r["tBuyType"]) if r.get("tBuyType") in BUY_TYPES else -1,
                       BUY_TYPES.index(r["ctBuyType"]) if r.get("ctBuyType") in BUY_TYPES else -1,
                       r.get("tFreezeTimeEndEqVal") or 0, r.get("ctFreezeTimeEndEqVal") or 0,
                       r.get("tScore") or 0, r.get("ctScore") or 0,
                       -1 if pt is None else fidx(pt), fcount, nF,
                       r.get("tRoundSpendMoney") or 0, r.get("ctRoundSpendMoney") or 0,
                       r.get("tRoundStartEqVal") or 0, r.get("ctRoundStartEqVal") or 0])
        P[:, :, :3] = np.round(P[:, :, :3])
        P = np.clip(P, -32768, 32767)
        frames.append(F); players.append(P)
        fcount += nF
        stats["rounds_kept"] += 1
    if not rounds:
        return {"path": path, "skip": "no usable rounds", **stats}
    U = np.array(utils, dtype=np.float32).reshape(-1, len(UTIL_COLS))
    if len(U):
        U[:, 5] = loc.region_of(U[:, 2], U[:, 3], U[:, 4])
    arr = dict(rounds=np.array(rounds, dtype=np.int32),
               frames=np.concatenate(frames).astype(np.float32),
               players=np.concatenate(players).astype(np.int16),
               kills=np.array(kills, dtype=np.float32).reshape(-1, len(KILL_COLS)),
               damages=np.array(dmgs, dtype=np.float32).reshape(-1, len(DMG_COLS)),
               grenades=np.array(grens, dtype=np.float32).reshape(-1, len(GREN_COLS)),
               bombev=np.array(bombs, dtype=np.float32).reshape(-1, len(BOMB_COLS)),
               utility=U)
    os.makedirs(os.path.join(out_dir, "demos"), exist_ok=True)
    tmp = os.path.join(out_dir, "demos", f".{demo_id}.tmp.npz")
    np.savez(tmp, **arr)
    os.replace(tmp, os.path.join(out_dir, "demos", f"{demo_id}.npz"))
    meta = {"path": path, "demoId": demo_id, "matchId": d.get("matchId"), "mapName": map_name,
            "matchDate": d.get("matchDate"), "competitionName": d.get("competitionName"),
            "hltvUrl": d.get("hltvUrl"), "matchName": d.get("matchName"), "tickRate": d.get("tickRate"),
            "parseRate": (d.get("parserParameters") or {}).get("parseRate"),
            "source": "lan" if "/lan/" in path else ("online" if "/online/" in path else "?"),
            "n_rounds": len(rounds), "n_frames": int(fcount),
            "n_rounds_in_file": len(d.get("gameRounds") or []), **stats}
    return meta


def _worker(args):
    raw, path, out_dir, maps_dir = args
    try:
        return parse_demo(raw, path, out_dir, maps_dir)
    except Exception as e:  # keep going; record the failure
        return {"path": path, "error": repr(e), "tb": traceback.format_exc()[-800:]}


def _iter_members(tar_path, done, limit):
    n = 0
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".json.xz")):
                continue
            if m.name in done:
                continue
            raw = tf.extractfile(m).read()
            yield raw, m.name
            n += 1
            if limit and n >= limit:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True, help="ESTA GitHub tarball (codeload.github.com/pnxenopoulos/esta, commit 0e81f74)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", required=True, help="dir with geometry.py outputs")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, "demos_meta.jsonl")
    done = set()
    if os.path.exists(meta_path):
        for line in open(meta_path):
            try:
                done.add(json.loads(line)["path"])
            except Exception:
                pass
    print(f"resume: {len(done)} members already processed", flush=True)
    t0 = time.time(); n = 0
    from collections import deque
    inflight = deque()
    max_inflight = 2 * a.workers  # bounded: at most this many raw demos held in memory

    def drain(block):
        nonlocal n
        while inflight and (block or inflight[0].ready()):
            res = inflight.popleft().get()
            fh.write(json.dumps(res) + "\n"); fh.flush()
            n += 1
            if n % 25 == 0 or "error" in res:
                print(f"{n} demos  {time.time()-t0:.0f}s  last={res.get('path')} "
                      f"{'ERROR '+res['error'] if 'error' in res else ''}", flush=True)
            if not block:
                continue
            if len(inflight) < max_inflight:
                break

    with Pool(a.workers, maxtasksperchild=40) as pool, open(meta_path, "a") as fh:
        for raw, p in _iter_members(a.tar, done, a.limit):
            inflight.append(pool.apply_async(_worker, ((raw, p, a.out, a.maps),)))
            drain(block=False)
            if len(inflight) >= max_inflight:
                drain(block=True)
        while inflight:
            drain(block=True)
    print(f"done {n} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
