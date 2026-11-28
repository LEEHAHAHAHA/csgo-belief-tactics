"""Map geometry for CS:GO maps from the awpy 1.3.1 NavMesh.

Builds, for every map, a *tactical region graph*: NavMesh areas are grouped into
regions (connectivity-constrained clustering inside each named place), and the
module provides
  * a fast vectorised point -> NavMesh area -> region lookup,
  * region static attributes (centroid, area, place name, mean z),
  * walk adjacency between regions and all-pairs geodesic distances (game units),
  * radar-image coordinate transform (awpy map_data.json).

Only awpy's packaged data are used (no demo parsing, no Go dependency).
Output: <out_dir>/<map>.npz + <map>.json (region table) for every map.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components

R_MAX = 64            # hard cap on regions per map (models pad to this)
TARGET_REGIONS = 56   # target region count per map
RUN_SPEED = 250.0     # u/s, knife run speed in CS:GO (used to turn distances into seconds)
GRID = 32.0           # lookup grid resolution (game units)


def _awpy_data():
    from awpy.data import NAV, NAV_GRAPHS, MAP_DATA  # awpy==1.3.1
    return NAV, NAV_GRAPHS, MAP_DATA


def radar_transform(map_name: str, x, y, map_data=None):
    """Game (x,y) -> radar pixel coordinates (1024x1024 image), awpy 1.x convention."""
    if map_data is None:
        _, _, map_data = _awpy_data()
    md = map_data[map_name]
    px = (np.asarray(x) - md["pos_x"]) / md["scale"]
    py = (md["pos_y"] - np.asarray(y)) / md["scale"]
    return px, py


def _area_table(nav_map):
    ids = np.array(sorted(nav_map.keys()), dtype=np.int64)
    rec = [nav_map[i] for i in ids]
    nwx = np.array([r["northWestX"] for r in rec]); nwy = np.array([r["northWestY"] for r in rec])
    sex = np.array([r["southEastX"] for r in rec]); sey = np.array([r["southEastY"] for r in rec])
    nwz = np.array([r["northWestZ"] for r in rec]); sez = np.array([r["southEastZ"] for r in rec])
    x0 = np.minimum(nwx, sex); x1 = np.maximum(nwx, sex)
    y0 = np.minimum(nwy, sey); y1 = np.maximum(nwy, sey)
    z = (nwz + sez) / 2.0
    place = [r["areaName"] for r in rec]
    return ids, x0, x1, y0, y1, z, place


def build_region_graph(map_name: str, target: int = TARGET_REGIONS, seed: int = 0):
    from sklearn.cluster import AgglomerativeClustering
    NAV, NAV_GRAPHS, MAP_DATA = _awpy_data()
    ids, x0, x1, y0, y1, z, place = _area_table(NAV[map_name])
    A = len(ids)
    idx_of = {int(a): k for k, a in enumerate(ids)}
    cx = (x0 + x1) / 2; cy = (y0 + y1) / 2
    size = np.maximum((x1 - x0) * (y1 - y0), 1.0)
    # undirected weighted adjacency between areas
    g = NAV_GRAPHS[map_name]
    rows, cols, w = [], [], []
    for u, v, d in g.edges(data=True):
        if int(u) in idx_of and int(v) in idx_of:
            i, j = idx_of[int(u)], idx_of[int(v)]
            dist = float(np.sqrt((cx[i] - cx[j]) ** 2 + (cy[i] - cy[j]) ** 2 + (z[i] - z[j]) ** 2))
            rows += [i, j]; cols += [j, i]; w += [max(dist, 1.0)] * 2
    # de-duplicate (the directed nav graph lists most edges in both directions; csr would SUM duplicates)
    ded = {}
    for i, j, ww in zip(rows, cols, w):
        ded[(i, j)] = min(ww, ded.get((i, j), np.inf))
    rows = [k[0] for k in ded]; cols = [k[1] for k in ded]; w = list(ded.values())
    # stitch disconnected NavMesh components (ladders / drop-downs are missing from awpy's graph):
    # connect every non-main component to its spatially nearest area outside it (weight = 1.5 x distance)
    W = csr_matrix((w, (rows, cols)), shape=(A, A))
    for _ in range(A):
        ncomp, lab = connected_components(W, directed=False)
        if ncomp == 1:
            break
        main = np.bincount(lab).argmax()
        c = next(k for k in range(ncomp) if k != main)
        ins = np.where(lab == c)[0]; outs = np.where(lab != c)[0]
        d = ((cx[ins, None] - cx[None, outs]) ** 2 + (cy[ins, None] - cy[None, outs]) ** 2
             + (z[ins, None] - z[None, outs]) ** 2)
        k = np.unravel_index(np.argmin(d), d.shape)
        i, j = ins[k[0]], outs[k[1]]
        dist = 1.5 * max(float(np.sqrt(d[k])), 1.0)
        rows += [i, j]; cols += [j, i]; w += [dist, dist]
        W = csr_matrix((w, (rows, cols)), shape=(A, A))
    adj = (W > 0).astype(np.int8)
    # fill empty place names from nearest named neighbour (BFS on adjacency)
    place = list(place)
    for _ in range(50):
        empty = [k for k in range(A) if place[k] == ""]
        if not empty:
            break
        changed = False
        for k in empty:
            nb = adj[k].indices
            named = [place[j] for j in nb if place[j] != ""]
            if named:
                place[k] = max(set(named), key=named.count); changed = True
        if not changed:
            break
    for k in range(A):  # isolated unnamed areas -> nearest named area by centre distance
        if place[k] == "":
            named = np.array([j for j in range(A) if place[j] != ""])
            d = (cx[named] - cx[k]) ** 2 + (cy[named] - cy[k]) ** 2
            place[k] = place[named[np.argmin(d)]]
    places = sorted(set(place))
    parea = {p: size[[k for k in range(A) if place[k] == p]].sum() for p in places}
    wts = {p: parea[p] ** 0.6 for p in places}
    tot = sum(wts.values())
    nclu = {p: max(1, int(round(target * wts[p] / tot))) for p in places}
    region_of = -np.ones(A, dtype=np.int64)
    next_r = 0
    for p in places:
        ks = np.array([k for k in range(A) if place[k] == p])
        sub = adj[ks][:, ks]
        ncomp, lab = connected_components(sub, directed=False)
        # allocate clusters to components proportionally to their area
        carea = np.array([size[ks[lab == c]].sum() for c in range(ncomp)])
        order = np.argsort(-carea)
        budget = nclu[p]
        for c in order:
            kc = ks[lab == c]
            share = carea[c] / carea.sum()
            n = max(1, int(round(budget * share))) if carea[c] > 0.02 * parea[p] else 1
            n = min(n, len(kc))
            if n == 1 or len(kc) < 3:
                region_of[kc] = next_r; next_r += 1; continue
            X = np.stack([cx[kc], cy[kc], 2.0 * z[kc]], 1)
            conn = adj[kc][:, kc]
            lab2 = AgglomerativeClustering(n_clusters=n, connectivity=conn, linkage="ward").fit_predict(X)
            for c2 in range(n):
                region_of[kc[lab2 == c2]] = next_r; next_r += 1
    # merge tiny regions into their adjacent region with the largest shared border (by count)
    min_area = 0.12 * size.sum() / target
    def region_sizes():
        return np.bincount(region_of, weights=size, minlength=region_of.max() + 1)
    for _ in range(500):
        rs = region_sizes()
        nreg = len(np.unique(region_of))
        small = [r for r in np.unique(region_of) if rs[r] < min_area]
        if not small and nreg <= R_MAX:
            break
        if small:
            r = min(small, key=lambda q: rs[q])
        else:  # too many regions: merge smallest
            live = np.unique(region_of); r = live[np.argmin(rs[live])]
        ks = np.where(region_of == r)[0]
        nb = defaultdict(int)
        for k in ks:
            for j in adj[k].indices:
                if region_of[j] != r:
                    nb[region_of[j]] += 1
        if not nb:  # isolated: merge to nearest region centre
            others = np.where(region_of != r)[0]
            d = (cx[others] - cx[ks].mean()) ** 2 + (cy[others] - cy[ks].mean()) ** 2
            tgt = region_of[others[np.argmin(d)]]
        else:
            # prefer same place, then most shared edges
            cand = sorted(nb.items(), key=lambda kv: (-(place[np.where(region_of == kv[0])[0][0]] == place[ks[0]]), -kv[1], rs[kv[0]]))
            tgt = cand[0][0]
        region_of[ks] = tgt
    # relabel 0..R-1 ordered by place then x
    uniq = np.unique(region_of)
    remap = {r: i for i, r in enumerate(uniq)}
    region_of = np.array([remap[r] for r in region_of])
    R = len(uniq)
    assert R <= R_MAX, (map_name, R)
    rsize = np.bincount(region_of, weights=size, minlength=R)
    rcx = np.bincount(region_of, weights=size * cx, minlength=R) / rsize
    rcy = np.bincount(region_of, weights=size * cy, minlength=R) / rsize
    rcz = np.bincount(region_of, weights=size * z, minlength=R) / rsize
    rplace = []
    for r in range(R):
        ks = np.where(region_of == r)[0]
        ps = [place[k] for k in ks]
        rplace.append(max(set(ps), key=lambda q: size[[k for k in ks if place[k] == q]].sum()))
    # medoid area of each region (closest area centre to region centroid)
    medoid = np.zeros(R, dtype=np.int64)
    for r in range(R):
        ks = np.where(region_of == r)[0]
        d = (cx[ks] - rcx[r]) ** 2 + (cy[ks] - rcy[r]) ** 2 + (z[ks] - rcz[r]) ** 2
        medoid[r] = ks[np.argmin(d)]
    # geodesic region distances: shortest path between medoid areas (undirected)
    D = dijkstra(W, directed=False, indices=medoid)  # (R, A)
    geo = D[:, medoid]
    finite = np.isfinite(geo)
    big = np.nanmax(np.where(finite, geo, np.nan)) * 1.5 if finite.any() else 1e4
    geo = np.where(finite, geo, big)
    geo = (geo + geo.T) / 2
    # region walk adjacency
    radj = np.zeros((R, R), dtype=bool)
    coo = adj.tocoo()
    radj[region_of[coo.row], region_of[coo.col]] = True
    np.fill_diagonal(radj, False)
    radj = radj | radj.T
    # numbered names: Place, Place#2, ...
    cnt = defaultdict(int); names = []
    for r in np.lexsort((rcx, np.array(rplace))):
        pass
    for r in range(R):
        cnt[rplace[r]] += 1
    seen = defaultdict(int)
    for r in range(R):
        seen[rplace[r]] += 1
        names.append(rplace[r] if cnt[rplace[r]] == 1 else f"{rplace[r]}#{seen[rplace[r]]}")
    return dict(area_ids=ids, area_x0=x0, area_x1=x1, area_y0=y0, area_y1=y1, area_z=z,
                area_region=region_of, area_size=size, region_cx=rcx, region_cy=rcy, region_cz=rcz,
                region_size=rsize, region_adj=radj, region_geo=geo.astype(np.float32),
                region_medoid=medoid, region_place=np.array(rplace), region_name=np.array(names),
                n_regions=R)


class AreaLocator:
    """Vectorised point -> NavMesh area index lookup using a coarse candidate grid."""

    def __init__(self, g: dict, grid: float = GRID, max_cand: int = 12):
        self.x0, self.x1, self.y0, self.y1, self.z = g["area_x0"], g["area_x1"], g["area_y0"], g["area_y1"], g["area_z"]
        self.region = g["area_region"]
        self.grid = grid
        self.gx0 = self.x0.min() - grid; self.gy0 = self.y0.min() - grid
        nx = int(np.ceil((self.x1.max() - self.gx0) / grid)) + 2
        ny = int(np.ceil((self.y1.max() - self.gy0) / grid)) + 2
        self.nx, self.ny = nx, ny
        cells = [[] for _ in range(nx * ny)]
        pad = grid  # tolerance so points slightly outside an area still find it
        for a in range(len(self.x0)):
            i0 = int((self.x0[a] - pad - self.gx0) // grid); i1 = int((self.x1[a] + pad - self.gx0) // grid)
            j0 = int((self.y0[a] - pad - self.gy0) // grid); j1 = int((self.y1[a] + pad - self.gy0) // grid)
            for i in range(max(i0, 0), min(i1, nx - 1) + 1):
                for j in range(max(j0, 0), min(j1, ny - 1) + 1):
                    cells[i * ny + j].append(a)
        K = min(max_cand, max(len(c) for c in cells))
        cand = -np.ones((nx * ny, K), dtype=np.int32)
        for c, lst in enumerate(cells):
            if lst:
                # keep the K areas nearest to the cell centre
                ci, cj = divmod(c, ny)
                ccx = self.gx0 + (ci + .5) * grid; ccy = self.gy0 + (cj + .5) * grid
                lst = np.array(lst)
                dx = np.maximum(np.maximum(self.x0[lst] - ccx, ccx - self.x1[lst]), 0)
                dy = np.maximum(np.maximum(self.y0[lst] - ccy, ccy - self.y1[lst]), 0)
                lst = lst[np.argsort(dx + dy, kind="stable")][:K]
                cand[c, :len(lst)] = lst
        self.cand = cand
        from scipy.spatial import cKDTree
        self.tree = cKDTree(np.stack([(self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2, self.z], 1))

    def area(self, x, y, z):
        x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
        i = np.clip(((x - self.gx0) // self.grid).astype(np.int64), 0, self.nx - 1)
        j = np.clip(((y - self.gy0) // self.grid).astype(np.int64), 0, self.ny - 1)
        cand = self.cand[i * self.ny + j]  # (N, K)
        valid = cand >= 0
        c = np.where(valid, cand, 0)
        dx = np.maximum(np.maximum(self.x0[c] - x[:, None], x[:, None] - self.x1[c]), 0)
        dy = np.maximum(np.maximum(self.y0[c] - y[:, None], y[:, None] - self.y1[c]), 0)
        dz = np.abs(self.z[c] - z[:, None])
        # horizontal distance to box (0 if inside) dominates; z breaks ties between stacked areas
        cost = 4.0 * (dx + dy) + np.maximum(dz - 40.0, 0.0) + 0.01 * dz
        cost = np.where(valid, cost, np.inf)
        best = np.argmin(cost, axis=1)
        out = c[np.arange(len(x)), best]
        bad = ~np.isfinite(cost[np.arange(len(x)), best]) | (cost[np.arange(len(x)), best] > 4.0 * 3 * self.grid)
        if bad.any():
            _, nn = self.tree.query(np.stack([x[bad], y[bad], z[bad]], 1))
            out[bad] = nn
        return out

    def region_of(self, x, y, z):
        return self.region[self.area(x, y, z)]


def save_map(g: dict, map_name: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    arrays = {k: v for k, v in g.items() if isinstance(v, np.ndarray) and v.dtype.kind != "U"}
    np.savez_compressed(os.path.join(out_dir, f"{map_name}.npz"), **arrays)
    meta = {"map": map_name, "n_regions": int(g["n_regions"]),
            "region_name": [str(s) for s in g["region_name"]],
            "region_place": [str(s) for s in g["region_place"]],
            "places": sorted(set(str(s) for s in g["region_place"]))}
    with open(os.path.join(out_dir, f"{map_name}.json"), "w") as f:
        json.dump(meta, f, indent=1)


def load_map(map_name: str, maps_dir: str) -> dict:
    z = np.load(os.path.join(maps_dir, f"{map_name}.npz"))
    g = {k: z[k] for k in z.files}
    with open(os.path.join(maps_dir, f"{map_name}.json")) as f:
        meta = json.load(f)
    g["region_name"] = np.array(meta["region_name"]); g["region_place"] = np.array(meta["region_place"])
    g["n_regions"] = meta["n_regions"]
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--maps", nargs="+", default=["de_ancient", "de_dust2", "de_inferno", "de_mirage",
                                                   "de_nuke", "de_overpass", "de_vertigo", "de_train", "de_cache"])
    a = ap.parse_args()
    for m in a.maps:
        g = build_region_graph(m)
        save_map(g, m, a.out)
        loc = AreaLocator(g)
        # self-check: area centres must map back to their own area's region
        cx = (g["area_x0"] + g["area_x1"]) / 2; cy = (g["area_y0"] + g["area_y1"]) / 2
        acc = (loc.region_of(cx, cy, g["area_z"]) == g["area_region"]).mean()
        print(f"{m}: areas={len(g['area_ids'])} regions={g['n_regions']} places={len(set(g['region_place']))} "
              f"adj_edges={int(g['region_adj'].sum()//2)} centre->region self-consistency={acc:.3f} "
              f"max_geo={g['region_geo'].max():.0f}")
