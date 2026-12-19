"""Route finding on the NVA node graph (data/navgraph/<map>.json, from tools/nvadump --compact).
Graph: nodes = NVA map nodes merged by position (adjacent navmeshes share nodes at identical positions);
edges = SiblingDistances > 0 inside each navmesh. Start/goal attach to their nearest nodes by straight line
(no polygon data, so walls between a point and its nearest node are NOT checked)."""
import heapq, json, math, os

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "navgraph")
_cache = {}


def _key(p):
    return (round(p[0], 1), round(p[1], 1), round(p[2], 1))


def load(map_name):
    base = map_name[:-2] + "00" if not os.path.exists(f"{ROOT}/{map_name}.json") else map_name
    path = f"{ROOT}/{base}.json"
    if map_name in _cache:
        return _cache[map_name]
    if not os.path.exists(path):
        _cache[map_name] = None
        return None
    d = json.load(open(path))
    nodes, idx, adj = [], {}, {}
    def nid(p):
        k = _key(p)
        if k not in idx:
            idx[k] = len(nodes); nodes.append(tuple(p)); adj[idx[k]] = {}
        return idx[k]
    for nm in d["navmeshes"]:
        ids = [nid(n["pos"]) for n in nm["nodes"]]
        for i, n in enumerate(nm["nodes"]):
            for j, dist in enumerate(n["d"]):
                if j != i and dist > 0 and j < len(ids) and ids[i] != ids[j]:
                    a, b = ids[i], ids[j]
                    w = min(dist, adj[a].get(b, 1e18))
                    adj[a][b] = w; adj[b][a] = w
    g = {"nodes": nodes, "adj": adj}
    _cache[map_name] = g
    return g


def _nearest(g, p, k):
    return sorted(range(len(g["nodes"])), key=lambda i: math.dist(g["nodes"][i], p))[:k]


def route(map_name, start, goal, k=4):
    """start/goal = (x,y,z). Returns {waypoints:[(x,y,z)...], length, straight, via_graph} or None."""
    g = load(map_name)
    straight = math.dist(start, goal)
    if not g or not g["nodes"]:
        return None
    srcs = {i: math.dist(start, g["nodes"][i]) for i in _nearest(g, start, k)}
    dsts = {i: math.dist(goal, g["nodes"][i]) for i in _nearest(g, goal, k)}
    dist = dict(srcs); prev = {}
    pq = [(c, i) for i, c in srcs.items()]; heapq.heapify(pq)
    best, best_end = 1e18, None
    while pq:
        c, u = heapq.heappop(pq)
        if c > dist.get(u, 1e18):
            continue
        if c >= best:
            break
        if u in dsts and c + dsts[u] < best:
            best, best_end = c + dsts[u], u
        for v, w in g["adj"][u].items():
            nc = c + w
            if nc < dist.get(v, 1e18):
                dist[v] = nc; prev[v] = u; heapq.heappush(pq, (nc, v))
    if best_end is None:  # graph does not connect start and goal
        return {"waypoints": [goal], "length": straight, "straight": straight, "via_graph": False}
    path, u = [], best_end
    while True:
        path.append(g["nodes"][u])
        if u not in prev:
            break
        u = prev[u]
    path.reverse()
    return {"waypoints": path + [tuple(goal)], "length": best, "straight": straight, "via_graph": True}
