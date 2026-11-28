"""Map drawing helpers on the real CS:GO radar (awpy 1.3.1 radar PNG + map_data transform) and the NavMesh region graph.

Visual grammar follows the attachment's map figure (grey region nodes/edges, blue own players + view cones, red belief
contours, blue support / red threat arcs). All geometry is data-driven: area boxes and region centroids come from the
awpy NavMesh (data/processed/maps/<map>.npz), player positions / yaw from ESTA frames.
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge, FancyArrowPatch, Circle
from scipy.ndimage import gaussian_filter

C = {"ally": "#2F5BC4", "ally_dark": "#1E3A8A", "enemy": "#D2404D", "enemy_dark": "#991B1B", "support": "#2B59C3", "threat": "#C8323F",
     "node": "#B8C2D3", "edge": "#C3CCDA", "wall": "#8FA3BF", "ink": "#111827", "ink2": "#374151", "ink3": "#4B5563",
     "move": "#2A9D8F", "roll": "#2A9D8F", "grid": "#E5E7EB"}
BELIEF_RAMP = ["#F2C4C8", "#E58A93", "#D2505C", "#C23A47"]


def _awpy_dir():
    import awpy
    return os.path.join(os.path.dirname(awpy.__file__), "data")


class MapView:
    def __init__(self, map_name, maps_dir):
        from awpy.data import MAP_DATA
        self.name = map_name
        z = np.load(os.path.join(maps_dir, f"{map_name}.npz"))
        self.g = {k: z[k] for k in z.files}
        import json
        meta = json.load(open(os.path.join(maps_dir, f"{map_name}.json")))
        self.region_name = meta["region_name"]; self.region_place = meta["region_place"]
        st = np.load(os.path.join(maps_dir, f"{map_name}_stats.npz"))
        self.n = int(meta["n_regions"])
        self.adj = st["adj"][: self.n, : self.n] > 0
        self.md = MAP_DATA[map_name]
        self.cx, self.cy = self.to_px(self.g["region_cx"], self.g["region_cy"])
        img = plt.imread(os.path.join(_awpy_dir(), "map", f"{map_name}.png"))
        self.radar = img[..., :3].mean(-1) if img.ndim == 3 else img
        ax0, ax1 = self.to_px(self.g["area_x0"], self.g["area_y1"]); bx0, bx1 = self.to_px(self.g["area_x1"], self.g["area_y0"])
        self.area_box = (ax0, ax1, bx0, bx1)   # px: x0, y0(top), x1, y1(bottom)
        pad = 40
        self.extent = (max(0, np.min(ax0) - pad), min(1024, np.max(bx0) + pad), min(1024, np.max(bx1) + pad), max(0, np.min(ax1) - pad))

    def to_px(self, x, y):
        return (np.asarray(x, float) - self.md["pos_x"]) / self.md["scale"], (self.md["pos_y"] - np.asarray(y, float)) / self.md["scale"]

    # ------------------------------------------------------------------ layers
    def base(self, ax, labels=True, label_places=None, node_size=None, node_color=None, alpha_radar=0.10, edges=True, fontsize=7):
        # floor plan: NavMesh walkable mask (light fill + wall outline) with the radar texture faintly inside it
        m = self.walk_mask()
        from matplotlib.colors import ListedColormap
        ax.imshow(np.where(m, 1.0, np.nan), cmap=ListedColormap(["#F4F6FA"]), vmin=0, vmax=1, extent=(0, 1024, 1024, 0), zorder=0, interpolation="nearest")
        ax.imshow(np.where(m, self.radar, np.nan), cmap="gray", vmin=0, vmax=1, alpha=alpha_radar, extent=(0, 1024, 1024, 0), zorder=0, interpolation="bilinear")
        ax.contour(np.arange(1024), np.arange(1024), m.astype(float), levels=[0.5], colors=[C["wall"]], linewidths=0.7, zorder=0.5)
        if edges:
            ii, jj = np.where(np.triu(self.adj, 1))
            for i, j in zip(ii, jj):
                ax.plot([self.cx[i], self.cx[j]], [self.cy[i], self.cy[j]], color=C["edge"], lw=0.6, zorder=1)
        s = node_size if node_size is not None else np.full(self.n, 34.0)
        ax.scatter(self.cx, self.cy, s=s, c=node_color if node_color is not None else C["node"], edgecolors="white", linewidths=0.4, zorder=2)
        if labels:
            self.place_labels(ax, label_places, fontsize)
        x0, x1, y1, y0 = self.extent
        ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_aspect("equal"); ax.axis("off")

    def place_labels(self, ax, places=None, fontsize=7):
        size = self.g["region_size"]
        done = set()
        for r in np.argsort(-size):
            pl = self.region_place[r]
            if pl in done or (places is not None and pl not in places):
                continue
            done.add(pl)
            t = ax.text(self.cx[r], self.cy[r] - 14, pl, fontsize=fontsize, color=C["ink3"], ha="center", va="bottom", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.6))
            if not label_fits(ax, t):      # skip a place label that would collide with one already drawn
                t.remove()

    def walk_mask(self):
        if getattr(self, "_mask", None) is None:
            from scipy.ndimage import binary_closing, binary_fill_holes
            M = np.zeros((1024, 1024), bool); x0, y0, x1, y1 = self.area_box
            for a in range(len(x0)):
                i0, i1 = int(max(0, np.floor(y0[a]))), int(min(1024, np.ceil(y1[a]) + 1)); j0, j1 = int(max(0, np.floor(x0[a]))), int(min(1024, np.ceil(x1[a]) + 1))
                if i1 > i0 and j1 > j0:
                    M[i0:i1, j0:j1] = True
            M = binary_closing(M, iterations=3)
            self._mask = M
        return self._mask

    def region_raster(self, mass, sigma=6.0):
        """Spread region mass uniformly over its NavMesh areas (by area size) on a 1024 px grid, then blur."""
        H = np.zeros((1024, 1024), np.float32)
        reg = self.g["area_region"]; sz = self.g["area_size"].astype(float)
        rs = np.bincount(reg, weights=sz, minlength=self.n)
        x0, y0, x1, y1 = self.area_box
        for a in range(len(reg)):
            r = reg[a]
            if r < 0 or r >= len(mass) or mass[r] <= 0:
                continue
            i0, i1 = int(max(0, np.floor(y0[a]))), int(min(1024, np.ceil(y1[a]) + 1))
            j0, j1 = int(max(0, np.floor(x0[a]))), int(min(1024, np.ceil(x1[a]) + 1))
            if i1 <= i0 or j1 <= j0:
                continue
            H[i0:i1, j0:j1] += mass[r] * (sz[a] / rs[r]) / ((i1 - i0) * (j1 - j0))
        return gaussian_filter(H, sigma)

    def belief(self, ax, mass, levels_q=(0.5, 0.7, 0.85, 0.95), rel_levels=(0.12, 0.3, 0.55, 0.8), sigma=6.0, alpha=0.75, colors=None, lines=False, zorder=3, ls="solid"):
        H = self.region_raster(mass, sigma)
        if H.max() <= 0:
            return
        if rel_levels is not None:   # levels relative to the peak (compact clouds)
            lv = [float(H.max()) * q for q in rel_levels] + [float(H.max()) * 1.001]
        else:
            hv = H[H > H.max() * 1e-3]
            lv = sorted(set(float(np.quantile(hv, q)) for q in levels_q)) + [float(H.max()) * 1.001]
        xs = np.arange(1024)
        if lines:
            ax.contour(xs, xs, H, levels=lv[:-1], colors=colors or [C["move"]], linewidths=0.9, zorder=zorder, linestyles=ls)
        else:
            ax.contourf(xs, xs, H, levels=lv, colors=colors or BELIEF_RAMP[: len(lv) - 1], alpha=alpha, zorder=zorder, antialiased=True)

    def players(self, ax, x, y, yaw_deg, alive, color=None, cone_len=520.0, cone_deg=40.0, cones=True, size=26, marker="o", zorder=5):
        px, py = self.to_px(x, y)
        L = cone_len / self.md["scale"]
        for k in range(len(px)):
            if not alive[k]:
                continue
            if cones:
                ang = -float(yaw_deg[k])  # game yaw is counter-clockwise from +x; image y axis points down
                for f, a in ((1.0, 0.10), (0.7, 0.14), (0.42, 0.20)):
                    ax.add_patch(Wedge((px[k], py[k]), L * f, ang - cone_deg / 2, ang + cone_deg / 2, color=color or C["ally"], alpha=a, lw=0, zorder=zorder - 1))
            ax.scatter([px[k]], [py[k]], s=size, c=color or C["ally"], marker=marker, edgecolors="white", linewidths=0.6, zorder=zorder)
        return px, py

    def arc(self, ax, p0, p1, color, width, rad=0.25, style="-|>", ls="-", zorder=4, alpha=0.9, shrink=4):
        ax.add_patch(FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", arrowstyle=f"{style},head_length=3.2,head_width=1.8",
                                     color=color, lw=width, ls=ls, alpha=alpha, zorder=zorder, shrinkA=shrink, shrinkB=shrink))


def label_fits(ax, t, grow=1.35):
    """Register text artist `t` in a per-axes list of label boxes; False if it would overlap a registered label.
    Boxes are enlarged by `grow` because the final layout may still shrink the axes (labels keep their point size)."""
    r = ax.figure.canvas.get_renderer()
    bb = t.get_window_extent(renderer=r)
    w, h = bb.width * (grow - 1) / 2, bb.height * (grow - 1) / 2
    from matplotlib.transforms import Bbox
    bb = Bbox.from_extents(bb.x0 - w, bb.y0 - h, bb.x1 + w, bb.y1 + h)
    boxes = ax.__dict__.setdefault("_label_boxes", [])
    if any(bb.overlaps(b) for b in boxes):
        return False
    boxes.append(bb)
    return True
