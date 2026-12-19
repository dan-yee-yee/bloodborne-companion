"""Route finding on the dense Havok navmesh (data/navmesh/<map>.json from tools/nvmdump export).
Faces are stitched by shared edges (quantised endpoints, also across the 116 sub-meshes), A* runs over faces
(centroid hops), and the face path is straightened with the funnel algorithm into a few waypoints."""
import heapq, json, math, os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "navmesh")
CELL = 10.0
DROP_MIN, DROP_MAX, DROP_COST = 1.0, 6.0, 15.0  # metres; drop links (see Mesh._add_drops)
AVOID_COST, AVOID_R = 500.0, 1.5  # crossing a portal near a spot the walker reported blocked (route(avoid=...))
GAP_COST = {"walk": 0.0, "drop": DROP_COST, "jump": 20.0}  # extra cost of <map>.gaps.json links (build_nav_gaps.py)
CLIMB_COST_PER_M, LIFT_COST = 2.5, 25.0
WALL_R = 0.45  # clearance kept from wall corners (route portals are shrunk at wall vertices)
PROP_R = 0.5  # metres kept clear of prop footprints (character radius + margin)  # ladder cost = 2.5 x height (slow), lift = fixed wait
_cache = {}


def _model_id(tile_name):
    """'n24_01_00_00_001057.hkx' -> 1057 (= NVA navmesh ModelID)."""
    return int(tile_name.rsplit("_", 1)[1].split(".")[0])


def _placements(path):
    """ModelID -> (pos, rot_y) from <map>.nva.json (full tools/nvadump output), or None if there is no NVA file.
    Tile vertices are in local space; world = pos + R_y(rot_y) * local (verified on m27 items, m24_01 tiles).
    Tiles missing from the NVA are not placed in the map (m24_01: tiles 0 and 5 are coarse whole-map overlays
    lying over the real floor), so the caller skips them."""
    nva = path[:-5] + ".nva.json"
    if not os.path.exists(nva):
        return None
    out = {}
    for n in json.load(open(nva))["navmeshes"]:
        if abs(n["rot"][0]) > 1e-4 or abs(n["rot"][2]) > 1e-4:
            raise ValueError(f"{nva}: navmesh {n['NameID']} has x/z rotation, not handled")
        moved = any(abs(c) > 1e-4 for c in n["pos"]) or abs(n["rot"][1]) > 1e-4
        out[n["ModelID"]] = (tuple(n["pos"]), n["rot"][1]) if moved else None
    return out


def _to_world(p, pos, ry):
    c, s = math.cos(ry), math.sin(ry)
    return (pos[0] + c * p[0] + s * p[2], pos[1] + p[1], pos[2] - s * p[0] + c * p[2])


class Mesh:
    def __init__(self, path, tol=0.25, gaps=True):
        d = json.load(open(path))
        place = _placements(path)
        # MSB map offset (from <map>.links.json, tools/build_nav_links.py): m22 (-185.8,-13.9,418), m26 (0,1000,0)
        lk = path[:-5] + ".links.json"
        off = json.load(open(lk)).get("map_offset") if os.path.exists(lk) else None
        off = off if off and any(abs(c) > 1e-6 for c in off) else None
        self.faces, self.cent, self.adj = [], [], []
        border = []      # (face, a, b) edges without an in-mesh neighbour
        for m in d["meshes"]:
            v = m["v"]
            pts = [(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)]
            if place is not None and _model_id(m["name"]) not in place:
                continue
            t = place and place[_model_id(m["name"])]
            if t:
                pts = [_to_world(p, *t) for p in pts]
            if off:
                pts = [_to_world(p, tuple(off[:3]), math.radians(off[3])) for p in pts]
            base = len(self.faces)
            for fi, f in enumerate(m["f"]):
                self.faces.append([pts[i] for i in f])
            for fi, f in enumerate(m["f"]):
                poly = self.faces[base + fi]
                for k, opp in enumerate(m["o"][fi]):
                    a, b = poly[k], poly[(k + 1) % len(poly)]
                    if 0 <= opp < len(m["f"]):
                        self.adj_pending = None
                        self._link(base + fi, base + opp, a, b)
                    else:
                        border.append((base + fi, a, b))
        # cross-tile links: border edges (of any faces) that lie on the same line and overlap. Tiles are often
        # split at different points along a shared border (T-junctions), so endpoints alone miss most joins.
        cell = 2.0
        grid = {}
        for k, (fi, a, b) in enumerate(border):
            for cx in range(int(min(a[0], b[0]) // cell), int(max(a[0], b[0]) // cell) + 1):
                for cz in range(int(min(a[2], b[2]) // cell), int(max(a[2], b[2]) // cell) + 1):
                    grid.setdefault((cx, cz), []).append(k)
        done, linked = set(), set()
        for cellk in grid.values():
            for i in range(len(cellk)):
                for j in range(i + 1, len(cellk)):
                    k1, k2 = sorted((cellk[i], cellk[j]))
                    if (k1, k2) in done:
                        continue
                    done.add((k1, k2))
                    (fi, a, b), (fj, c, e) = border[k1], border[k2]
                    if fi == fj:
                        continue
                    portal = _overlap(a, b, c, e, tol)
                    # real neighbours lie on opposite sides of the shared edge; overlapping copies (alternate
                    # tiles over the same floor) lie on the same side and must not be joined
                    if portal and _side(a, b, self.faces[fi]) * _side(a, b, self.faces[fj]) < 0:
                        self._link(fi, fj, *portal)
                        linked.add(k1); linked.add(k2)
        # wall vertices: ends of border edges that joined nothing (route corners there get WALL_R clearance)
        self.wall = {_q(p) for k, (fi, a, b) in enumerate(border) if k not in linked for p in (a, b)}
        self.open_border = [e for k, e in enumerate(border) if k not in linked]  # walls/ledges (gap + cross-map links)
        while len(self.adj) < len(self.faces):
            self.adj.append([])
        for poly in self.faces:
            n = len(poly)
            self.cent.append((sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n, sum(p[2] for p in poly) / n))
        # spatial grid
        self.grid = {}
        for fi, poly in enumerate(self.faces):
            xs = [p[0] for p in poly]; zs = [p[2] for p in poly]
            for cx in range(int(min(xs) // CELL), int(max(xs) // CELL) + 1):
                for cz in range(int(min(zs) // CELL), int(max(zs) // CELL) + 1):
                    self.grid.setdefault((cx, cz), []).append(fi)
        self.drops = set()
        gf = path[:-5] + ".gaps.json"
        self.climbs = {}   # (face_u, face_v) -> {type, depart, arrive, name}: ladder/lift/gap hops
        self.gap_links = {}
        # gaps: True = <map>.gaps.json if built (geometry-checked links replace the unchecked geometric drops),
        # False = old geometric drops only, "raw" = neither (what tools/build_nav_gaps.py searches)
        if gaps is True and os.path.exists(gf):
            self._add_gaps(gf)
        elif gaps != "raw":
            self._add_drops(border)
        self._add_links(path)
        self._load_props(path)

    def _load_props(self, path):
        """Props the navmesh floor runs under (statues, coffins, railings): <map>.props.json from
        tools/build_nav_links.py. Footprints are grown by PROP_R (character radius) and indexed in the face grid."""
        self.props, self.pgrid = [], {}
        pf = path[:-5] + ".props.json"
        if not os.path.exists(pf):
            return
        for pr in json.load(open(pf))["props"]:
            P = pr["poly"]; n = len(P)
            cx, cz = sum(q[0] for q in P) / n, sum(q[1] for q in P) / n
            grown = []
            for x, z in P:
                d = math.hypot(x - cx, z - cz) or 1.0
                grown.append((cx + (x - cx) * (1 + PROP_R / d), cz + (z - cz) * (1 + PROP_R / d)))
            k = len(self.props)
            self.props.append((grown, pr["y0"], pr["y1"], pr["name"]))
            xs = [q[0] for q in grown]; zs = [q[1] for q in grown]
            for gx in range(int(min(xs) // CELL), int(max(xs) // CELL) + 1):
                for gz in range(int(min(zs) // CELL), int(max(zs) // CELL) + 1):
                    self.pgrid.setdefault((gx, gz), []).append(k)

    def _add_drops(self, border):
        """One-way drop links between islands. The navmesh has no ladder/drop/lift data (no streaming sets, no
        user edges; NVA connectors carry no usable points), so where a border edge has floor of ANOTHER island
        DROP_MIN..DROP_MAX m straight below, just past the edge, the walker can step off. Railings are not in
        the navmesh, so these are guesses: costed with DROP_COST and reported in route()["drops"]."""
        comp = [-1] * len(self.faces)
        for s in range(len(self.faces)):
            if comp[s] < 0:
                comp[s], stack = s, [s]
                while stack:
                    for v, _, _ in self.adj[stack.pop()]:
                        if comp[v] < 0:
                            comp[v] = s; stack.append(v)
        for fi, a, b in border:
            dx, dz = b[0] - a[0], b[2] - a[2]
            L = math.hypot(dx, dz)
            if L < 0.5:
                continue
            out = -_side(a, b, self.faces[fi])  # +1 = the (dz, -dx) side of a->b
            ox, oz = out * dz / L, -out * dx / L
            best = None
            for t in (0.25, 0.5, 0.75):
                ex, ey, ez = a[0] + dx * t, a[1] + (b[1] - a[1]) * t, a[2] + dz * t
                g = self.locate((ex + ox * 0.6, ey - (DROP_MIN + DROP_MAX) / 2, ez + oz * 0.6),
                                max_dy=(DROP_MAX - DROP_MIN) / 2, snap=0.0)
                if g is not None and comp[g] != comp[fi] and (best is None or self.cent[g][1] > self.cent[best][1]):
                    best = g
            if best is not None and not any(n == best for n, _, _ in self.adj[fi]):
                self.adj[fi].append((best, a, b))
                self.drops.add((fi, best))

    def _add_links(self, path):
        """Ladders and lifts. The navmesh itself holds most of them as near-vertical face strips (walkable faces
        whose normal is < 60 deg from horizontal); those strips are grouped and named by the nearest entry of
        data/navmesh/<map>.links.json (tools/build_nav_links.py: model marker points + MSB) within 3 m. Entries with
        no strip get a hop link between their snapped bottom and top stop (one hop each way). Unnamed strips taller
        than 4 m are kept as type "climb"."""
        lk = path[:-5] + ".links.json"
        L = json.load(open(lk)) if os.path.exists(lk) else {}
        stops = [("ladder", it) for it in L.get("ladders", [])] + [("lift", it) for it in L.get("lifts", [])]
        self.vgroup, self.vinfo, self.link_skipped = {}, [], []
        vert = {fi for fi, P in enumerate(self.faces) if _normal_y(P) < 0.5 and max(p[1] for p in P) - min(p[1] for p in P) > 1.0}
        used = set()
        for s in sorted(vert):
            if s in self.vgroup:
                continue
            g, st = [s], [s]
            self.vgroup[s] = -1
            while st:
                for v, _, _ in self.adj[st.pop()]:
                    if v in vert and v not in self.vgroup:
                        self.vgroup[v] = -1; st.append(v); g.append(v)
            ys = [p[1] for fi in g for p in self.faces[fi]]
            cx, cz = sum(self.cent[f][0] for f in g) / len(g), sum(self.cent[f][2] for f in g) / len(g)
            near = [(math.hypot(it["bottom"][0] - cx, it["bottom"][2] - cz), k, it) for k, it in stops]
            d, kind, it = min(near, key=lambda t: t[0], default=(1e9, None, None))
            h = max(ys) - min(ys)
            if d < 3.0:
                used.add(id(it)); info = {"type": kind, "name": it["name"]}
            elif h >= 4.0:
                info = {"type": "climb", "name": f"climb@{cx:.0f},{cz:.0f}"}
            else:
                for f in g:
                    del self.vgroup[f]
                continue
            info["cost"] = LIFT_COST if info["type"] == "lift" else (CLIMB_COST_PER_M - 1) * h
            for f in g:
                self.vgroup[f] = len(self.vinfo)
            self.vinfo.append(info)
        # doors: faces at the door (centroid within 2 m, height within 2.5 m) -> reported when a route crosses them.
        # levers: their flag is attached to a ladder/lift whose stop lies within 4 m (e.g. the lowered "trick ladder").
        self.door_faces, self.gates = {}, L.get("gates", [])
        levers = [gt for gt in self.gates if gt["kind"] == "lever"]
        def lever_flag(it):
            for gt in levers:
                if any(math.hypot(gt["pos"][0] - q[0], gt["pos"][2] - q[2]) < 4.0 and abs(gt["pos"][1] - q[1]) < 3.0
                       for q in (it["bottom"], it["top"])):
                    return gt["flag"]
            return None
        for k, it in stops:
            fl = lever_flag(it)
            if fl is not None:
                for info in self.vinfo:
                    if info["name"] == it["name"]:
                        info["flag"] = fl
                it["flag"] = fl
        for gi, gt in enumerate(self.gates):
            if gt["kind"] != "door":
                continue
            x, y, z = gt["pos"]
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for fi in self.grid.get((int(x // CELL) + dx, int(z // CELL) + dz), []):
                        c = self.cent[fi]
                        if math.hypot(c[0] - x, c[2] - z) < 2.0 and abs(c[1] - y) < 2.5:
                            self.door_faces.setdefault(fi, gi)
        for kind, it in stops:
            if id(it) in used:
                continue
            b, t = tuple(it["bottom"]), tuple(it["top"])
            fb = self.locate((b[0], b[1] + 0.3, b[2]), max_dy=3.5, snap=6.0)
            ft = self.locate((t[0], t[1] + 0.3, t[2]), max_dy=3.5, snap=6.0)
            if fb is None or ft is None or fb == ft:
                self.link_skipped.append(it["name"]); continue
            cost = LIFT_COST if kind == "lift" else CLIMB_COST_PER_M * abs(t[1] - b[1])
            for u, v, dep, arr in ((fb, ft, b, t), (ft, fb, t, b)):
                self.adj[u].append((v, dep, dep))
                self.climbs[(u, v)] = {"type": kind, "depart": dep, "arrive": arr, "name": it["name"], "cost": cost}
                if it.get("flag") is not None:
                    self.climbs[(u, v)]["flag"] = it["flag"]

    def _add_gaps(self, gf):
        """Links across navmesh gaps from <map>.gaps.json (tools/build_nav_gaps.py): walk (unstitched seam), drop
        (one-way, <= 6 m), jump (sprint + jump, <= 2.5 m). Each passed an offline wall/railing check against the render
        geometry; none is walk-tested. Walk links are silent in route()["links"]; drops and jumps are reported."""
        for k, g in enumerate(json.load(open(gf))["links"]):
            a, b = tuple(g["from"]), tuple(g["to"])
            fa = self.locate((a[0], a[1] + 0.2, a[2]), max_dy=1.0, snap=0.6)
            fb = self.locate((b[0], b[1] + 0.2, b[2]), max_dy=1.0, snap=0.6)
            if fa is None or fb is None or fa == fb:
                continue
            name = f"{g['type']}@{a[0]:.0f},{a[2]:.0f}"
            pairs = [(fa, fb, a, b)] + ([(fb, fa, b, a)] if g.get("two_way") else [])
            for u, v, dep, arr in pairs:
                if (u, v) in self.climbs:
                    continue
                self.adj[u].append((v, dep, dep))
                self.climbs[(u, v)] = {"type": g["type"], "depart": dep, "arrive": arr, "name": name,
                                       "cost": GAP_COST[g["type"]], "silent": g["type"] == "walk"}
                self.gap_links[(u, v)] = self.climbs[(u, v)]

    def _link(self, f1, f2, a, b):
        while len(self.adj) <= max(f1, f2):
            self.adj.append([])
        if not any(n == f2 for n, _, _ in self.adj[f1]):
            self.adj[f1].append((f2, a, b))
        if not any(n == f1 for n, _, _ in self.adj[f2]):
            self.adj[f2].append((f1, a, b))

    def locate(self, p, max_dy=4.0, snap=8.0):
        """Face containing (x, z) at about height y; otherwise the nearest face centroid within `snap` metres."""
        x, y, z = p
        best, bdy = None, 1e9
        for fi in self.grid.get((int(x // CELL), int(z // CELL)), []):
            poly = self.faces[fi]
            pos = neg = False
            for i in range(len(poly)):
                a, b = poly[i], poly[(i + 1) % len(poly)]
                c = (b[0] - a[0]) * (z - a[2]) - (b[2] - a[2]) * (x - a[0])
                if c > 0: pos = True
                elif c < 0: neg = True
            if not (pos and neg):
                dy = abs(self.cent[fi][1] - y)
                if dy < bdy and dy < max_dy:
                    best, bdy = fi, dy
        if best is not None:
            return best
        cands = set()
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cands.update(self.grid.get((int(x // CELL) + dx, int(z // CELL) + dz), []))
        d = lambda fi: math.dist(self.cent[fi], p)
        c = min(cands, key=d, default=None)
        return c if c is not None and d(c) <= snap else None

    def face_path(self, s, g, sp=None, gp=None, avoid=None):
        """A* over faces. Cost = walk between portal midpoints (entry point of each face), not face centroids:
        centroid hops overrate big faces and push the path through narrow side links."""
        if s == g:
            return [s]
        gc = tuple(gp) if gp else self.cent[g]
        dist, prev = {s: 0.0}, {}
        at = {s: tuple(sp) if sp else self.cent[s]}
        pq = [(math.dist(at[s], gc), s)]
        while pq:
            _, u = heapq.heappop(pq)
            if u == g:
                break
            for v, a, b in self.adj[u]:
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)
                cl = self.climbs.get((u, v))
                if cl:
                    mid = cl["arrive"]  # after a ladder/lift hop we stand at the far stop
                    nd = dist[u] + math.dist(at[u], cl["depart"]) + cl["cost"] + (math.dist(mid, gc) if v == g else 0.0)
                else:
                    nd = dist[u] + math.dist(at[u], mid) + (math.dist(mid, gc) if v == g else 0.0) \
                        + (DROP_COST if (u, v) in self.drops else 0.0)
                    gv = self.vgroup.get(v)
                    if gv is not None and gv != self.vgroup.get(u):
                        nd += self.vinfo[gv]["cost"]
                if avoid and not cl and any(_seg_dist(a, b, p) < (p[3] if len(p) > 3 else AVOID_R)
                                            and abs(mid[1] - p[1]) < 2.5 for p in avoid):
                    nd += AVOID_COST
                if nd < dist.get(v, 1e18):
                    dist[v] = nd; prev[v] = u; at[v] = mid
                    heapq.heappush(pq, (nd + (0.0 if v == g else math.dist(mid, gc)), v))
        if g not in prev:
            return None
        path = [g]
        while path[-1] != s:
            path.append(prev[path[-1]])
        return path[::-1]


def _seg_dist(a, b, p):
    """x/z distance from point p to segment a-b."""
    dx, dz = b[0] - a[0], b[2] - a[2]
    L2 = dx * dx + dz * dz
    t = 0.0 if L2 < 1e-12 else min(max(((p[0] - a[0]) * dx + (p[2] - a[2]) * dz) / L2, 0.0), 1.0)
    return math.hypot(a[0] + dx * t - p[0], a[2] + dz * t - p[2])


def _side(a, b, poly):
    """Which side of line a-b (in x, z) the polygon's mean point is on: +1 / -1."""
    n = len(poly)
    return 1 if _tri2(a, b, (sum(p[0] for p in poly) / n, 0, sum(p[2] for p in poly) / n)) > 0 else -1


def _overlap(a, b, c, e, tol, max_dy=0.8, min_len=0.3):
    """Shared part of border edges a-b and c-e if they are collinear in (x, z) within tol, at about the same
    height, and overlap by >= min_len metres. Returns the shared segment (p, q) on a-b, else None."""
    dx, dz = b[0] - a[0], b[2] - a[2]
    L = math.hypot(dx, dz)
    if L < 1e-6:
        return None
    ux, uz = dx / L, dz / L
    ts = []
    for p in (c, e):
        rx, rz = p[0] - a[0], p[2] - a[2]
        if abs(rx * uz - rz * ux) > tol:  # off the line
            return None
        t = rx * ux + rz * uz
        if abs(a[1] + (b[1] - a[1]) * min(max(t / L, 0), 1) - p[1]) > max_dy:
            return None
        ts.append(t)
    lo, hi = max(0.0, min(ts)), min(L, max(ts))
    if hi - lo < min(min_len, 0.9 * min(L, math.hypot(e[0] - c[0], e[2] - c[2]))):
        return None
    pt = lambda t: (a[0] + ux * t, a[1] + (b[1] - a[1]) * t / L, a[2] + uz * t)
    return pt(lo), pt(hi)


def _normal_y(P):
    """|y| of the unit normal of polygon P (Newell's method): 1 = flat floor, 0 = vertical wall/ladder."""
    nx = ny = nz = 0.0
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        nx += (a[1] - b[1]) * (a[2] + b[2]); ny += (a[2] - b[2]) * (a[0] + b[0]); nz += (a[0] - b[0]) * (a[1] + b[1])
    return abs(ny) / (math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0)


def _tri2(a, b, c):  # signed area*2 in the (x, z) plane
    return (c[0] - a[0]) * (b[2] - a[2]) - (b[0] - a[0]) * (c[2] - a[2])


def _funnel(portals):
    """portals: list of (left, right) 3D points incl. start and goal as degenerate portals. Returns corner points."""
    pts = [portals[0][0]]
    apex, left, right = portals[0][0], portals[0][0], portals[0][1]
    ai = li = ri = 0
    i = 1
    n = len(portals)
    guard = 0
    while i < n and guard < 100000:
        guard += 1
        l, r = portals[i]
        if _tri2(apex, right, r) <= 0:
            if apex == right or _tri2(apex, left, r) > 0:
                right, ri = r, i
            else:
                pts.append(left); apex, ai = left, li
                left = right = apex; li = ri = ai; i = ai + 1
                continue
        if _tri2(apex, left, l) >= 0:
            if apex == left or _tri2(apex, right, l) < 0:
                left, li = l, i
            else:
                pts.append(right); apex, ai = right, ri
                left = right = apex; li = ri = ai; i = ai + 1
                continue
        i += 1
    if pts[-1] != portals[-1][0]:
        pts.append(portals[-1][0])
    return pts


def _funnel_3d(m, portals, depth=0):
    """The funnel works in (x, z) only, so on switchback stairs or paths that pass over themselves it cuts across
    floors. Where a straightened leg leaves the mesh, pin the portal midpoint that lies farthest (in height) from
    the leg, and straighten both halves again."""
    pts = _funnel(portals)
    if depth > 12 or len(portals) < 3 or off_mesh(m, pts) < 1.0:
        return pts
    mid = lambda pr: tuple((pr[0][i] + pr[1][i]) / 2 for i in range(3))
    a, b = portals[0][0], portals[-1][0]
    L = math.hypot(b[0] - a[0], b[2] - a[2]) or 1.0
    def dev(k):  # height gap between portal k and the straight start->goal line at its spot
        q = mid(portals[k])
        t = min(max(((q[0] - a[0]) * (b[0] - a[0]) + (q[2] - a[2]) * (b[2] - a[2])) / (L * L), 0.0), 1.0)
        return abs(q[1] - (a[1] + (b[1] - a[1]) * t)) + 1e-3 * min(k, len(portals) - 1 - k)
    k = max(range(1, len(portals) - 1), key=dev)
    pin = mid(portals[k])
    left = _funnel_3d(m, portals[:k] + [(pin, pin)], depth + 1)
    right = _funnel_3d(m, [(pin, pin)] + portals[k + 1:], depth + 1)
    return left + right[1:]


def _q(p):
    return (round(p[0] * 20), round(p[1] * 20), round(p[2] * 20))


def _shrink(m, l, r):
    """Pull portal ends that are wall corners inward by WALL_R (at most 40% of the portal each)."""
    L = math.dist(l, r)
    if L < 1e-6:
        return l, r
    k = min(WALL_R, 0.4 * L) / L
    lw, rw = _q(l) in m.wall, _q(r) in m.wall
    nl = tuple(l[i] + (r[i] - l[i]) * k for i in range(3)) if lw else l
    nr = tuple(r[i] + (l[i] - r[i]) * k for i in range(3)) if rw else r
    return nl, nr


def _in_poly(P, x, z):
    pos = neg = False
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        c = (b[0] - a[0]) * (z - a[1]) - (b[1] - a[1]) * (x - a[0])
        if c > 0: pos = True
        elif c < 0: neg = True
    return not (pos and neg)


def _seg_cross(p, q, a, b):
    d = lambda o, u, v: (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    return d(p, q, a) * d(p, q, b) < 0 and d(a, b, p) * d(a, b, q) < 0


def _blocking(m, p, q):
    """First prop whose (grown) footprint the walking leg p->q crosses at body height, else None."""
    cells = set()
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        x, z = p[0] + (q[0] - p[0]) * t, p[2] + (q[2] - p[2]) * t
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                cells.add((int(x // CELL) + dx, int(z // CELL) + dz))
    best = None
    for k in {k for c in cells for k in m.pgrid.get(c, [])}:
        P, y0, y1, _ = m.props[k]
        ly = (p[1] + q[1]) / 2
        if not (y0 < ly + 1.0 and y1 > ly + 0.3):  # not at body height (under the floor / overhead)
            continue
        if _in_poly(P, p[0], p[2]) or _in_poly(P, q[0], q[2]):  # an end is inside: cannot go around, leave it
            continue
        if any(_seg_cross((p[0], p[2]), (q[0], q[2]), P[i], P[(i + 1) % len(P)]) for i in range(len(P))):
            t = min(math.hypot(v[0] - p[0], v[1] - p[2]) for v in P)
            if best is None or t < best[0]:
                best = (t, k)
    return None if best is None else best[1]


def _avoid_props(m, pts):
    """Detour walking legs around prop footprints: replace a blocked leg by the shorter on-mesh side of the
    (convex) footprint. Iterates until clear or 60 detours."""
    pts = list(pts)
    # funnel corners hug navmesh edges, which can lie inside a prop's grown footprint: push them out (on-mesh only)
    for j in range(1, len(pts) - 1):
        x, y, z = pts[j]
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for k in m.pgrid.get((int(x // CELL) + dx, int(z // CELL) + dz), []):
                    P, y0, y1, _ = m.props[k]
                    if y0 < y + 1.0 and y1 > y + 0.3 and _in_poly(P, x, z):
                        best = None
                        for i2 in range(len(P)):
                            a, b = P[i2], P[(i2 + 1) % len(P)]
                            ex, ez = b[0] - a[0], b[1] - a[1]
                            t = min(max(((x - a[0]) * ex + (z - a[1]) * ez) / ((ex * ex + ez * ez) or 1.0), 0.0), 1.0)
                            qx, qz = a[0] + ex * t, a[1] + ez * t
                            d = math.hypot(qx - x, qz - z)
                            if best is None or d < best[0]:
                                best = (d, qx, qz)
                        d, qx, qz = best
                        ox, oz = (qx - x) / (d or 1.0), (qz - z) / (d or 1.0)
                        np_ = (qx + ox * 0.1, y, qz + oz * 0.1)
                        if d < 1.5 and m.locate(np_, max_dy=2.5, snap=0.0) is not None:
                            x, z = np_[0], np_[2]; pts[j] = np_
    i, guard = 0, 0
    while i < len(pts) - 1 and guard < 60:
        p, q = pts[i], pts[i + 1]
        k = _blocking(m, p, q)
        if k is None:
            i += 1; continue
        guard += 1
        P = m.props[k][0]
        dx, dz = q[0] - p[0], q[2] - p[2]
        L2 = dx * dx + dz * dz or 1.0
        best = None
        for sgn in (1, -1):
            side = [v for v in P if sgn * (dx * (v[1] - p[2]) - dz * (v[0] - p[0])) > 0]
            side.sort(key=lambda v: ((v[0] - p[0]) * dx + (v[1] - p[2]) * dz) / L2)
            chain = []
            for v in side:
                t = min(max(((v[0] - p[0]) * dx + (v[1] - p[2]) * dz) / L2, 0.0), 1.0)
                y = p[1] + (q[1] - p[1]) * t
                if m.locate((v[0], y, v[1]), max_dy=2.5, snap=0.0) is None:
                    chain = None; break
                chain.append((v[0], y, v[1]))
            if not chain or off_mesh(m, [p] + chain + [q]) > 0.5 + off_mesh(m, [p, q]):
                continue  # the detour must not leave the mesh more than the straight leg did
            ln = _length([p] + chain + [q])
            if best is None or ln < best[0]:
                best = (ln, chain)
        if best is None:
            i += 1; continue  # both sides off the mesh: keep the leg (walker's unstick handles it)
        pts[i + 1:i + 1] = best[1]
    return pts


def off_mesh(m, pts, step=1.0, max_dy=2.5):
    """Metres of the polyline pts that do not lie over a navmesh face (point-in-polygon, height within max_dy).
    A good route is ~0; a leg cutting through walls or over gaps scores high."""
    bad = 0.0
    for p, q in zip(pts, pts[1:]):
        n = max(1, int(math.dist(p, q) / step))
        for k in range(n):
            t = (k + 0.5) / n
            x = (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t)
            if m.locate(x, max_dy=max_dy, snap=0.0) is None:
                bad += math.dist(p, q) / n
    return bad


def _length(pts):
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def load(map_name, gaps=True):
    key = map_name if gaps is True else (map_name, str(gaps))
    if key not in _cache:
        path = os.path.join(ROOT, map_name[:-2] + "00.json" if not os.path.exists(f"{ROOT}/{map_name}.json") else f"{map_name}.json")
        _cache[key] = Mesh(path, gaps=gaps) if os.path.exists(path) else None
    return _cache[key]


def route(map_name, start, goal, avoid=None):
    """Returns {waypoints:[(x,y,z)...goal], length, straight, via_graph, router, faces, drops, links, gates} or None
    (no mesh / off-mesh / no path). links = ladders/lifts used in order: {type, name, from, to[, flag]}; the walker
    presses interact at `from` (flag = lever event flag that lowers/enables it). gates = doors crossed
    {name, part, flag, pos}; routes treat them as open (flag set = opened). avoid = [(x,y,z)] spots the walker found
    blocked (railing, one-way door) or (x,y,z,r) closed doors: crossing a face border within AVOID_R (or r) of one
    costs AVOID_COST more (still allowed when there is no other way)."""
    m = load(map_name)
    if m is None:
        return None
    s, g = m.locate(start), m.locate(goal)
    if s is None or g is None:
        return None
    fp = m.face_path(s, g, start, goal, [tuple(p) for p in avoid] if avoid else None)
    if fp is None:
        return None
    # split the face path at ladder/lift hops; straighten each stretch alone, join them through the stops
    pts, links, seg, seg_start = [tuple(start)], [], [fp[0]], tuple(start)

    def stretch(faces, p0, p1):
        portals = [(p0, p0)]
        for a, b in zip(faces, faces[1:]):
            _, q1, q2 = next(t for t in m.adj[a] if t[0] == b)
            # orient: q1 = the endpoint on the left of the crossing. Face a lies behind the portal, so the sign of
            # face a's side of the line fixes the handedness (centroid-to-centroid direction was unreliable for long
            # thin faces, and picking the shorter of both handednesses let bogus straight lines win).
            portals.append(_shrink(m, *((q1, q2) if _side(q1, q2, m.faces[a]) > 0 else (q2, q1))))
        portals.append((p1, p1))
        return _avoid_props(m, _funnel_3d(m, portals)) if m.props else _funnel_3d(m, portals)
    def portal_mid(u, v):
        _, q1, q2 = next(t for t in m.adj[u] if t[0] == v)
        return tuple((q1[i] + q2[i]) / 2 for i in range(3))
    i = 0
    while i < len(fp) - 1:
        a, b = fp[i], fp[i + 1]
        cl = m.climbs.get((a, b))
        gv = m.vgroup.get(b)
        if cl:
            pts += stretch(seg, seg_start, tuple(cl["depart"]))[1:]
            pts.append(tuple(cl["arrive"]))
            if not cl.get("silent"):
                links.append({"type": cl["type"], "name": cl["name"], "from": list(cl["depart"]), "to": list(cl["arrive"])}
                             | ({"flag": cl["flag"]} if "flag" in cl else {}))
            seg, seg_start = [b], tuple(cl["arrive"])
        elif gv is not None and gv != m.vgroup.get(a):
            # ladder / lift strip in the mesh: walk to where we step on, then jump to where we step off
            j = i + 1
            while j + 1 < len(fp) and m.vgroup.get(fp[j + 1]) == gv:
                j += 1
            dep = portal_mid(a, b)
            arr = portal_mid(fp[j], fp[j + 1]) if j + 1 < len(fp) else tuple(goal)
            pts += stretch(seg, seg_start, dep)[1:]
            pts.append(arr)
            info = m.vinfo[gv]
            links.append({"type": info["type"], "name": info["name"], "from": list(dep), "to": list(arr)}
                         | ({"flag": info["flag"]} if "flag" in info else {}))
            if j + 1 >= len(fp):
                return _result(m, fp, pts, links)
            seg, seg_start = [fp[j + 1]], arr
            i = j + 1
            continue
        else:
            seg.append(b)
        i += 1
    pts += stretch(seg, seg_start, tuple(goal))[1:]
    return _result(m, fp, pts, links)


def _result(m, fp, pts, links):
    start, goal = pts[0], pts[-1]
    wps = [tuple(p) for p in pts[1:]] or [tuple(goal)]
    gates, seen = [], set()
    for f in fp:
        gi = m.door_faces.get(f)
        if gi is not None and gi not in seen:
            seen.add(gi); gt = m.gates[gi]
            gates.append({"name": gt["name"], "part": gt["part"], "flag": gt["flag"], "pos": gt["pos"]})
    return {"waypoints": wps, "length": _length(pts), "straight": math.dist(start, goal), "via_graph": True,
            "router": "navmesh", "faces": len(fp), "drops": sum((u, v) in m.drops or m.climbs.get((u, v), {}).get("type") == "drop" for u, v in zip(fp, fp[1:])),
            "links": links, "gates": gates}


_cross = {}


def _crossmap():
    if "d" not in _cross:
        p = os.path.join(ROOT, "crossmap.json")
        _cross["d"] = json.load(open(p)) if os.path.exists(p) else None
    return _cross["d"]


def _base(map_name):
    """Layer copies (m24_01_00_01 / _11) share the base map's mesh: m24_01_00_00."""
    return map_name if os.path.exists(f"{ROOT}/{map_name}.json") else map_name[:-2] + "00"


def _xcost(c):
    """Cost of stepping through crossing c: walk = the gap, lift = LIFT_COST, ladder = climb cost per metre."""
    if c.get("type") == "lift":
        return LIFT_COST
    if c.get("type") == "ladder":
        return CLIMB_COST_PER_M * abs(c["a"][1] - c["b"][1])
    return math.dist(c["a"], c["b"])


def route_cross(map_a, start, map_b, goal):
    """Walking route from (map_a, start) to (map_b, goal) through map crossings (data/navmesh/crossmap.json,
    tools/build_nav_crossmap.py). Dijkstra over crossings with precomputed same-map leg lengths; only the start and
    goal legs are routed live. Returns {legs: [{map, from, to, route}], length, maps, crossings} or None.
    Each leg's route is navmesh.route() output (waypoints, links, gates); the walker follows legs in order and
    crosses into the next map at the end of each leg. Same map: one leg."""
    map_a, map_b = _base(map_a), _base(map_b)
    if map_a == map_b:
        r = route(map_a, start, goal)
        return None if r is None else {"legs": [{"map": map_a, "from": list(start), "to": list(goal), "route": r}],
                                       "length": r["length"], "maps": [map_a], "crossings": []}
    cm = _crossmap()
    if cm is None:
        return None
    X = {c["id"]: c for c in cm["crossings"]}
    def end(c, mp):  # the crossing's point on map mp
        return tuple(c["a"] if c["maps"][0] == mp else c["b"])
    def other(c, mp):
        return c["maps"][1] if c["maps"][0] == mp else c["maps"][0]
    # node = (crossing id, map we are on after crossing it)
    dist, prev, pq, first = {}, {}, [], {}
    for c in cm["crossings"]:
        if map_a in c["maps"]:
            r = route(map_a, start, end(c, map_a))
            if r is not None:
                node = (c["id"], other(c, map_a))
                d = r["length"] + 15.0 * r.get("drops", 0) + _xcost(c)
                if d < dist.get(node, 1e18):
                    dist[node] = d; first[node] = r; heapq.heappush(pq, (d, node))
    best, best_goal = None, None
    goal_cache = {}
    while pq:
        d, (cid, mp) = heapq.heappop(pq)
        if d > dist.get((cid, mp), 1e18) or (best is not None and d >= best):
            continue
        c = X[cid]
        if mp == map_b:
            if cid not in goal_cache:
                goal_cache[cid] = route(map_b, end(c, map_b), goal)
            r = goal_cache[cid]
            if r is not None and d + r["length"] < (best or 1e18):
                best, best_goal = d + r["length"], (cid, mp)
        for c2 in cm["crossings"]:
            if c2["id"] == cid or mp not in c2["maps"]:
                continue
            leg = cm["dist"].get(f"{mp}|{cid}|{c2['id']}")
            if leg is None:
                continue
            nxt = (c2["id"], other(c2, mp))
            nd = d + leg + _xcost(c2)
            if nd < dist.get(nxt, 1e18):
                dist[nxt] = nd; prev[nxt] = (cid, mp); heapq.heappush(pq, (nd, nxt))
    if best_goal is None:
        return None
    chain = [best_goal]
    while chain[-1] in prev:
        chain.append(prev[chain[-1]])
    chain.reverse()
    legs, here, p = [], map_a, tuple(start)
    for k, (cid, mp) in enumerate(chain):
        c = X[cid]
        q = end(c, here)
        r = first[chain[0]] if k == 0 else route(here, p, q)
        if r is None:
            return None
        legs.append({"map": here, "from": list(p), "to": list(q), "route": r, "cross_to": mp,
                     "cross": {"type": c.get("type", "walk"), "name": c.get("name"), "from": list(q), "to": list(end(c, mp))}})
        here, p = mp, end(c, mp)
    r = goal_cache[best_goal[0]]
    legs.append({"map": here, "from": list(p), "to": list(goal), "route": r})
    return {"legs": legs, "length": sum(l["route"]["length"] for l in legs), "maps": [l["map"] for l in legs],
            "crossings": [X[cid] for cid, _ in chain]}
