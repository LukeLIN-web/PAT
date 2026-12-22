#!/usr/bin/env python3
"""Generate RoboLab tasks: put one object in / on one container, with distractors.

No goal and no scene's object set is that of a RoboLab benchmark or RoboVoLo task.

  PY=envs/RoboLab/.venv/bin/python
  $PY robolab/make_tasks.py --out tasks/bootstrap --n 200 --seed 0                                       # the bootstrap round's
  $PY robolab/make_tasks.py --out tasks/gen729-2 --n 243 --seed 2 --object-pool configs/object_pool.json   # RoboLab-Gen-729: seeds 2, 3, 4
  $PY robolab/make_tasks.py --out tasks/gen243-2 --n 81 --seed 2 --object-pool configs/object_pool.json    # RoboLab-Gen-243: seeds 2, 3, 4

Writes <out>/<Task>.py, <out>/scenes/<Task>.usda and <out>/tasks.txt. CPU only. Run them with TASK_DIR=<out> robolab/eval.sh.
"""

import argparse
import ast
import contextlib
import io
import json
import math
import os
import pathlib
import random
import re
import statistics
import sys
import sysconfig
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

try:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
except ImportError:   # Isaac Sim ships pxr in its omni.usd.libs extension; its libraries load only via LD_LIBRARY_PATH
    USD_LIBS = next(pathlib.Path(sysconfig.get_paths()["purelib"], "isaacsim", "extscache").glob("omni.usd.libs-*"))
    if str(USD_LIBS) in os.environ.get("PYTHONPATH", ""):
        raise
    os.execve(sys.executable, [sys.executable, *sys.argv], {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(USD_LIBS), os.environ.get("PYTHONPATH")])),
        "LD_LIBRARY_PATH": os.pathsep.join(filter(None, [str(USD_LIBS / "bin"), sysconfig.get_config_var("LIBDIR"),
                                                          os.environ.get("LD_LIBRARY_PATH")]))})

import robolab.constants as rc  # noqa: E402

sys.modules["isaacsim"] = None   # keeps RoboLab's scene code from booting Isaac Sim
from robolab.core.scenes.utils import find_scene_file  # noqa: E402
from robolab.scene_gen.llm_scene_gen import ObjectState, PlaceOnBasePredicate, SpatialSolver  # noqa: E402

ROBOLAB = pathlib.Path(rc.PACKAGE_DIR)
TASKS = pathlib.Path(rc.TASK_DIR)
EVAL_DIRS = ("benchmark", "robovolo")
CONDITIONALS = pathlib.Path(rc.SOURCE_DIR, "core", "task", "conditionals.py")
BASE_SCENE = pathlib.Path(rc.SCENE_DIR, "base_empty.usda")
TABLE_PRIMS = ("table", "franka_table")
RELATION = {f: "in" for f in ("object_in_container", "pick_and_place", "pick_and_place_grouped", "object_inside",
                              "object_groups_in_containers", "objects_placed_in_container_in_order", "object_enclosed",
                              "object_on_bottom", "object_above_bottom")}
RELATION |= {f: "on" for f in ("object_on_top", "pick_and_place_on_surface", "object_on_center", "object_above", "stacked")}
SUCCESS = {"in": ("object_in_container", "container", "pick_and_place", "container"),
           "on": ("object_on_top", "reference_object", "pick_and_place_on_surface", "surface")}
TEMPLATES = {"in": ("Put the {o} in the {r}", "Pick up the {o} and place it in the {r}"),
             "on": ("Put the {o} on the {r}", "Pick up the {o} and put it on the {r}")}
GRIPPER_OPENING = 0.085                           # Robotiq 2F-85 (m, as every length here)
OBJECT_MAX = (0.42, 0.25)                         # longest side, height
IN_MAX, ON_MAX = (0.42, 0.25), (0.42, 0.15)       # containers: longest side, height
CAVITY_DEPTH, CAVITY_SHARE = 0.04, 0.5            # a cavity is this deep and this share of the height
LEVEL_SPREAD, FLAT_SHARE = 0.01, 0.5              # a flat top: this share of the footprint within this of its centre
SCENE_PRIM = re.compile(r'def (?:\w+ )?"(\w+)"\s*\(((?:(?!\n\s*\)).)*)\n\s*\)', re.S)
SCENE_ASSET = re.compile(r'prepend (?:payload|references) = @([^@]+)@')
CLEARANCE = {"in": 0.01, "on": 0.0}               # object footprint vs the mouth / the top, per side
PLACE_BOUNDS = (0.30, 0.80, -0.40, 0.40)          # x, y
SPACING = 0.02                                    # gap the spatial solver keeps around each footprint's circle
DISTRACTORS = (2, 5)
DROP = 0.002                                      # objects start this far above the table
TABLE_MARGIN = 0.01
ATTEMPTS = 10
GRID, SAMPLES = 24, 20000                         # height map of an asset's top: cells per side, surface samples


@dataclass(frozen=True)
class Asset:
    name: str          # prim name in a scene
    say: str           # what an instruction calls it
    usd: str           # relative to the RoboLab root
    lo: tuple          # box of the asset as authored, root at the origin
    hi: tuple
    orient: tuple      # the root's rotation (w, x, y, z) and scale, which a scene prim's own ops replace
    scale: tuple
    depth: float       # rim above the floor at the centre
    mouth: tuple       # sorted extents of the cavity's opening, (0, 0) without one
    thickness: float   # diameter of the largest circle inside the silhouette seen from above
    flat: float        # share of the footprint whose top lies within LEVEL_SPREAD of the top at the centre
    rigid: bool        # the root is a dynamic rigid body

    @property
    def footprint(self):
        return tuple(sorted(np.subtract(self.hi, self.lo)[:2].tolist()))

    @property
    def height(self):
        return self.hi[2] - self.lo[2]

    @property
    def cavity(self):
        return self.mouth[0] > 0 and self.depth >= max(CAVITY_DEPTH, CAVITY_SHARE * self.height)

    @property
    def platform(self):
        """A flat top at least twice the gripper across."""
        return self.flat >= FLAT_SHARE and self.thickness >= 2 * GRIPPER_OPENING


def spoken(name):
    """bin_a01, lime01, plate_large -> bin, lime, large plate."""
    words = re.sub(r"(_[a-z]?\d+|\d+)$", "", name.lower()).split("_")
    if len(words) > 1 and words[-1] in ("small", "medium", "large", "big"):
        words = words[-1:] + words[:-1]
    return " ".join(words)


def camel(words):
    return "".join(w.capitalize() for w in re.split(r"[\s_]+", words))


def meshes(root):
    """(world points, face vertex counts, face vertex indices) of every default / render mesh under root."""
    xf = UsdGeom.XformCache()
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputePurpose() not in ("default", "render"):
            continue
        mesh = UsdGeom.Mesh(prim)
        points, counts = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get()
        if points and counts:
            m = np.array(xf.GetLocalToWorldTransform(prim))
            yield (np.asarray(points, dtype=np.float64) @ m[:3, :3] + m[3, :3], np.asarray(counts),
                   np.asarray(mesh.GetFaceVertexIndicesAttr().Get()))


def triangles(root):
    """Every mesh triangle under root in the authored pose, root at the origin, (n, 3, 3)."""
    origin = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(root))[3, :3]
    out = []
    for p, counts, index in meshes(root):
        p = p - origin
        start = np.r_[0, np.cumsum(counts)[:-1]]
        for k in range(3, counts.max() + 1):
            s = start[counts == k]
            out += [np.stack([p[index[s]], p[index[s + j]], p[index[s + j + 1]]], 1) for j in range(1, k - 1)]
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def samples_on(tri, seed):
    """SAMPLES area-weighted points on the triangles (n, 3, 3)."""
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    i = rng.choice(len(tri), SAMPLES, p=area / area.sum()) if area.sum() > 0 else np.zeros(0, int)
    u, v = rng.random((2, len(i)))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return tri[i, 0] + u[:, None] * (tri[i, 1] - tri[i, 0]) + v[:, None] * (tri[i, 2] - tri[i, 0])


def measure(name, say, usd):
    """The asset's box, root rotation and scale, cavity depth and mouth, silhouette thickness and flatness; None without meshes."""
    stage = Usd.Stage.Open(str(ROBOLAB / usd))
    root = stage.GetDefaultPrim()
    tri = triangles(root)
    if not len(tri):
        return None
    pts = tri.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    pts = np.r_[pts, samples_on(tri, zlib.crc32(usd.encode()))]
    cell = np.minimum(((pts[:, :2] - lo[:2]) / np.maximum(hi[:2] - lo[:2], 1e-9) * GRID).astype(int), GRID - 1)
    top = np.full((GRID, GRID), -np.inf)
    np.maximum.at(top, (cell[:, 0], cell[:, 1]), pts[:, 2] - lo[2])
    occupied = np.isfinite(top)
    size = (hi[:2] - lo[:2]) / GRID
    centre = top[int(GRID * 0.3):int(GRID * 0.7), int(GRID * 0.3):int(GRID * 0.7)]
    centre = centre[np.isfinite(centre)]
    floor = float(np.median(centre)) if len(centre) else float(hi[2] - lo[2])
    depth = float(hi[2] - lo[2] - floor)
    interior, _ = ndimage.label(occupied & (top <= floor + depth / 2))
    mouth = (0.0, 0.0)
    if interior[GRID // 2, GRID // 2]:
        xs, ys = np.nonzero(interior == interior[GRID // 2, GRID // 2])
        mouth = tuple(sorted([(np.ptp(xs) + 1) * size[0], (np.ptp(ys) + 1) * size[1]]))
    thickness = 2 * float(ndimage.distance_transform_edt(np.pad(occupied, 1), sampling=size).max())
    flat = float(np.mean(occupied & (np.abs(top - floor) <= LEVEL_SPREAD)))
    tf = Gf.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(root))
    q = tf.GetRotation().GetQuat()
    rigid = (root.HasAPI(UsdPhysics.RigidBodyAPI) and bool(UsdPhysics.RigidBodyAPI(root).GetRigidBodyEnabledAttr().Get())
             and not UsdPhysics.RigidBodyAPI(root).GetKinematicEnabledAttr().Get())
    return Asset(name, say, usd, tuple(lo.round(6).tolist()), tuple(hi.round(6).tolist()),
                 tuple(round(x, 7) for x in (q.GetReal(), *q.GetImaginary())), tuple(round(x, 6) for x in tf.GetScale()),
                 round(depth, 4), tuple(round(x, 4) for x in mouth), round(thickness, 4), round(flat, 3), bool(rigid))


def catalog():
    """Every asset of RoboLab's object catalog whose file exists, measured."""
    entries = json.loads(pathlib.Path(rc.OBJECT_CATALOG_PATH).read_text())
    assets = [measure(e["name"], spoken(e["name"]), e["usd_path"]) for e in entries if (ROBOLAB / e["usd_path"]).exists()]
    return [a for a in assets if a is not None]


def role(a):
    """'in' / 'on' for a container, 'object', or None, from the asset's geometry."""
    long, h = a.footprint[1], a.height
    if not a.rigid:
        return None
    if a.cavity:
        return "in" if long <= IN_MAX[0] and h <= IN_MAX[1] else None
    if a.thickness <= GRIPPER_OPENING:
        return "object" if long <= OBJECT_MAX[0] and h <= OBJECT_MAX[1] else None
    return "on" if a.platform and long <= ON_MAX[0] and h <= ON_MAX[1] else None


def pools(assets, pool_file, name_of):
    """(objects, containers as (asset, relation)): the catalog's by geometry, or those a pool file lists by USD path."""
    if pool_file is None:
        return [a for a in assets if role(a) == "object"], [(a, role(a)) for a in assets if role(a) in ("in", "on")]
    spec, known = json.loads(pool_file.read_text()), {a.usd: a for a in assets}
    objects, containers = ([known.get(usd) or measure(*name_of(usd), usd) for usd in spec[k]] for k in ("objects", "containers"))
    return objects, [(a, role(a)) for a in containers]


def lit(node, consts):
    if isinstance(node, ast.Name):
        return consts[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [lit(e, consts) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {lit(k, consts): lit(v, consts) for k, v in zip(node.keys, node.values)}
    return ast.literal_eval(node)


def func_name(node):
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None


def relation_terms(tree, signatures):
    """(function, {argument: node}) of every in / on conditional a task file calls, partials, success terms
    (DoneTerm params) and ground-truth check dicts ({"predicate": ...}) included."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name, args = func_name(node.func), list(node.args)
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            if name == "partial" and args:
                name, args = func_name(args[0]), args[1:]
            if name == "DoneTerm" and func_name(kw.get("func")) in RELATION:
                name, args, params = func_name(kw["func"]), [], kw["params"]
                kw = {ast.literal_eval(k): v for k, v in zip(params.keys, params.values)}
            if name in RELATION:
                yield name, {**dict(zip(signatures[name], args)), **kw}
        elif isinstance(node, ast.Dict):
            kw = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
            if isinstance(kw.get("predicate"), ast.Constant) and kw["predicate"].value in RELATION:
                yield kw["predicate"].value, kw


def pairs(name, params):
    if "groups" in params:
        return [p for g in params["groups"] for p in pairs("object_in_container", g)]
    objects = params.get("objects", params.get("object"))
    objects = [objects] if isinstance(objects, str) else objects
    if name == "stacked":
        return [(a, b) for a in objects for b in objects if a != b]
    dest = params.get("container") or params.get("reference_object") or params.get("surface")
    return [(o, dest) for o in objects]


def scene_assets(path):
    """{prim: asset path relative to the RoboLab root} of a scene's payload / reference prims."""
    out = {}
    for prim, meta in SCENE_PRIM.findall(path.read_text()):
        found = SCENE_ASSET.search(meta)
        if found:
            asset = pathlib.Path(os.path.normpath(path.parent / found.group(1)))
            out[prim] = str(asset.relative_to(ROBOLAB)) if asset.is_relative_to(ROBOLAB) else str(asset)
    return out


def evaluation():
    """RoboLab benchmark and RoboVoLo tasks: {prim: asset} of the scene, (object, destination, relation) prim triples
    of the in / on terms, default instruction and episode length."""
    signatures = {f.name: [a.arg for a in f.args.args] for f in ast.parse(CONDITIONALS.read_text()).body
                  if isinstance(f, ast.FunctionDef)}
    tasks = []
    for path in sorted(p for d in EVAL_DIRS for p in (TASKS / d).glob("*.py") if p.name != "__init__.py"):
        tree = ast.parse(path.read_text())
        consts = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                with contextlib.suppress(Exception):
                    consts[node.targets[0].id] = lit(node.value, consts)
        scene = next(lit(n.args[0], consts) for n in ast.walk(tree)
                     if isinstance(n, ast.Call) and func_name(n.func) == "import_scene")
        triples = set()
        for name, kw in relation_terms(tree, signatures):
            params = {k: lit(kw[k], consts) for k in ("groups", "objects", "object", "container", "reference_object",
                                                      "surface") if k in kw}
            triples |= {(o, d, RELATION[name]) for o, d in pairs(name, params)}
        assigned = {func_name(t): n.value for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign))
                    for t in getattr(n, "targets", [getattr(n, "target", None)])}
        instruction = lit(assigned["instruction"], consts)
        tasks.append(dict(prims=scene_assets(pathlib.Path(find_scene_file(scene, rc.SCENE_DIR))), prim_triples=sorted(triples),
                          suite=path.parent.name,
                          instruction=instruction if isinstance(instruction, str) else instruction["default"],
                          episode_length_s=lit(assigned.get("episode_length_s", ast.Constant(None)), consts)))
    return tasks


def naming(eval_tasks, catalog_names):
    """name_of(asset) -> (prim name, spoken name). A catalog asset goes by its catalog name. Any other goes by what the
    evaluation tasks call it: of the word endings of its prim names there (serving_bowl: "serving bowl", "bowl"), the one
    their instructions use most, longest on ties, else its most common prim name; the prim name is the most common one
    ending in those words. An asset no evaluation scene holds goes by its file name without the numbering."""
    uses = defaultdict(list)
    for t in eval_tasks:
        for prim, asset in t["prims"].items():
            uses[asset].append((prim, t["instruction"].lower()))

    def name_of(asset):
        if asset in catalog_names:
            return catalog_names[asset], spoken(catalog_names[asset])
        if not uses[asset]:
            prim = re.sub(r"(_[a-z]?\d+|\d+)$", "", pathlib.Path(asset).stem)
            return prim, spoken(prim)
        prims = Counter(p for p, _ in uses[asset])
        votes = Counter()
        for prim, text in uses[asset]:
            words = spoken(prim).split()
            votes.update(w for w in (" ".join(words[i:]) for i in range(len(words)))
                         if re.search(rf"\b{re.escape(w)}\b", text))
        say = (max(votes, key=lambda w: (votes[w], len(w), w)) if votes
               else spoken(min(prims, key=lambda p: (-prims[p], len(p), p))))
        ending = say.split()
        prim = min((p for p in prims if spoken(p).split()[-len(ending):] == ending), key=lambda p: (-prims[p], len(p), p))
        return prim, say
    return name_of


def add_spoken(tasks, name_of):
    """Each evaluation task's in / on terms and scene objects in spoken names, added to its dict."""
    for t in tasks:
        say = {p: name_of(a)[1] for p, a in t["prims"].items()}
        t["triples"] = sorted({(say.get(o, spoken(o)), say.get(d, spoken(d)), rel) for o, d, rel in t["prim_triples"]})
        t["objects"] = tuple(sorted(v for p, v in say.items() if p not in TABLE_PRIMS))


def episode_lengths(tasks):
    """Per relation, the median time budget of the benchmark tasks with a single (object, container) subtask."""
    budgets = defaultdict(list)
    for t in tasks:
        if t["suite"] == "benchmark" and len(t["triples"]) == 1 and t["episode_length_s"]:
            budgets[t["triples"][0][2]].append(t["episode_length_s"])
    return {rel: int(statistics.median(v)) for rel, v in budgets.items()}


def fits(o, r, rel):
    return all(a + CLEARANCE[rel] <= b for a, b in zip(o.footprint, r.mouth if rel == "in" else r.footprint))


def combos(objects, containers, eval_triples):
    """{(object, container, relation) in spoken names: [(object, container) assets]} of the pairs that fit and are no
    evaluation subtask."""
    out = defaultdict(list)
    for r, rel in containers:
        for o in objects:
            key = (o.say, r.say, rel)
            if fits(o, r, rel) and key[0] != key[1] and key not in eval_triples:
                out[key].append((o, r))
    return {k: out[k] for k in sorted(out)}


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def footprint_corners(a, x, y, yaw):
    lo, hi = np.array(a.lo[:2]), np.array(a.hi[:2])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) - (lo + hi) / 2
    return corners @ rot.T + [x, y]


def overlap(p, q):
    """Whether two convex point sets' hulls overlap (separating axis test)."""
    for pts in (p, q):
        hull = pts[ConvexHull(pts).vertices]
        for e in hull - np.roll(hull, 1, axis=0):
            n = np.array([-e[1], e[0]])
            if (p @ n).max() <= (q @ n).min() or (q @ n).max() <= (p @ n).min():
                return False
    return True


def inside(pts, rect, margin):
    return bool(np.all((pts[:, 0] >= rect[0] + margin) & (pts[:, 0] <= rect[1] - margin)
                       & (pts[:, 1] >= rect[2] + margin) & (pts[:, 1] <= rect[3] - margin)))


def table_box():
    """The base scene's table: top height and (x0, x1, y0, y1)."""
    stage = Usd.Stage.Open(str(BASE_SCENE))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeWorldBound(stage.GetDefaultPrim().GetChild("table")).ComputeAlignedRange()
    return r.GetMax()[2], (r.GetMin()[0], r.GetMax()[0], r.GetMin()[1], r.GetMax()[1])


def layout(assets, prims, seed, table):
    """[(x, y, yaw)] of the footprint centres from RoboLab's spatial solver, or None when it finds no layout that keeps
    every footprint on the table and apart."""
    random.seed(seed)
    states = {p: ObjectState(name=p, predicates=[PlaceOnBasePredicate(p)]) for p in prims}
    with contextlib.redirect_stdout(io.StringIO()):
        ok, _ = SpatialSolver(table_bounds=PLACE_BOUNDS, collision_margin=SPACING).solve(
            states, {p: (*np.subtract(a.hi, a.lo)[:2].tolist(), a.height) for a, p in zip(assets, prims)}, fixed_objects=[])
    if not ok:
        return None
    out = [(float(states[p].x), float(states[p].y), math.radians(states[p].yaw)) for p in prims]
    corners = [footprint_corners(a, *xy) for a, xy in zip(assets, out)]
    if not all(inside(c, table, TABLE_MARGIN) for c in corners):
        return None
    if any(overlap(corners[i], corners[j]) for i in range(len(corners)) for j in range(i)):
        return None
    return out


def prim_names(assets):
    """Each asset's prim name in a scene, a repeat suffixed _01, _02."""
    seen, out = Counter(), []
    for a in assets:
        out.append(f"{a.name}_{seen[a.name]:02d}" if seen[a.name] else a.name)
        seen[a.name] += 1
    return out


def prim_block(a, prim, x, y, yaw, table_top):
    """A scene prim placing the asset's footprint centre at (x, y) turned by yaw, its bottom DROP above the table."""
    c = (np.array(a.lo) + np.array(a.hi)) / 2
    t = (x - math.cos(yaw) * c[0] + math.sin(yaw) * c[1], y - math.sin(yaw) * c[0] - math.cos(yaw) * c[1],
         table_top - a.lo[2] + DROP)
    q = quat_mul((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)), a.orient)
    return (f'    def "{prim}" (\n        prepend payload = @{ROBOLAB / a.usd}@\n    )\n    {{\n'
            f'        quatf xformOp:orient = ({", ".join(f"{v:.7f}" for v in q)})\n'
            f'        float3 xformOp:scale = ({", ".join(f"{v:.6g}" for v in a.scale)})\n'
            f'        double3 xformOp:translate = ({", ".join(f"{v:.6f}" for v in t)})\n'
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]\n    }\n')


def scene_text(name, blocks):
    """base_empty.usda with absolute asset paths and the object prims added to its default prim."""
    base = BASE_SCENE.read_text().replace("./base_empty.usda", f"./{name}.usda")
    base = re.sub(r"@\.\./([^@]+)@", lambda m: f"@{pathlib.Path(rc.ASSET_DIR) / m.group(1)}@", base).rstrip()
    return base[:-1] + "\n" + "\n".join(blocks) + "}\n"


MODULE = '''\
# Generated by robolab/make_tasks.py (task seed {seed}).
import os
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import {success}, {subtask}
from robolab.core.task.task import Task


@configclass
class Terminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func={success}, params={params!r})


@dataclass
class {name}(Task):
    contact_object_list = {contacts!r}
    scene = import_scene(os.path.join(os.path.dirname(os.path.abspath(__file__)), {scene!r}), contact_object_list)
    terminations = Terminations
    instruction = {{"default": {instruction!r}}}
    episode_length_s: int = {episode_s}
    attributes = []
    subtasks = [{subtask}(object={objects!r}, {dest_kw}={dest!r}, logical="all", score=1.0)]
'''


def make_task(index, key, obj, rec, objects, task_seed, table_top, table, eval_scenes, budgets):
    """(name, module text, scene text) of one task, or None when no layout is found."""
    rng = random.Random(task_seed)
    rel = key[2]
    groups = defaultdict(list)
    for a in objects:
        if a.say not in key[:2]:
            groups[a.say].append(a)
    for _ in range(ATTEMPTS):
        picked = rng.sample(sorted(groups), min(rng.randint(*DISTRACTORS), len(groups)))
        placed = [obj, rec, *(rng.choice(groups[s]) for s in picked)]
        prims = prim_names(placed)
        where = layout(placed, prims, rng.getrandbits(32), table)
        if where and tuple(sorted(a.say for a in placed)) not in eval_scenes:
            break
    else:
        return None
    o, r = prims[:2]
    name = f"Gen{index:04d}{camel(key[0])}{rel.capitalize()}{camel(key[1])}Task"
    instruction = rng.choice(TEMPLATES[rel]).format(o=key[0], r=key[1])
    success, dest_kw, subtask, sub_kw = SUCCESS[rel]
    params = {"object": [o], dest_kw: r, "logical": "all", "require_gripper_detached": True}
    module = MODULE.format(seed=task_seed, success=success, subtask=subtask, params=params, name=name,
                           contacts=["table", *prims], scene=f"scenes/{name}.usda", instruction=instruction,
                           episode_s=budgets[rel], objects=[o], dest_kw=sub_kw, dest=r)
    return name, module, scene_text(name, [prim_block(a, p, *xy, table_top) for a, p, xy in zip(placed, prims, where)])


def generate(n, seed, objects, containers, eval_triples, eval_scenes, budgets):
    """n tasks on distinct (object, container) asset pairs, every spoken combination once before any comes back."""
    table_top, table = table_box()
    found = combos(objects, containers, eval_triples)
    rng = random.Random(seed)
    keys = rng.sample(list(found), len(found))
    queues = {k: rng.sample(found[k], len(found[k])) for k in keys}
    rounds = max(map(len, queues.values()), default=0)
    tasks = []
    for key, (obj, rec) in [(k, queues[k][i]) for i in range(rounds) for k in keys if i < len(queues[k])]:
        if len(tasks) == n:
            break
        made = make_task(len(tasks), key, obj, rec, objects, rng.getrandbits(32), table_top, table, eval_scenes, budgets)
        if made:
            tasks.append(made)
    if len(tasks) < n:
        sys.exit(f"the assets give only {len(tasks)} tasks")
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=pathlib.Path, help="new or empty directory")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--object-pool", type=pathlib.Path,
                    help='json {"objects": [USD path in RoboLab, ...], "containers": [...]} (default: RoboLab\'s object catalog)')
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty")

    assets, eval_tasks = catalog(), evaluation()
    name_of = naming(eval_tasks, {a.usd: a.name for a in assets})
    add_spoken(eval_tasks, name_of)
    objects, containers = pools(assets, args.object_pool, name_of)
    tasks = generate(args.n, args.seed, objects, containers, {x for t in eval_tasks for x in t["triples"]},
                     {t["objects"] for t in eval_tasks}, episode_lengths(eval_tasks))

    (args.out / "scenes").mkdir(parents=True, exist_ok=True)
    for name, module, scene in tasks:
        (args.out / f"{name}.py").write_text(module)
        (args.out / "scenes" / f"{name}.usda").write_text(scene)
    (args.out / "tasks.txt").write_text("".join(f"{name}\n" for name, *_ in tasks))
    print(f"{len(tasks)} tasks in {args.out}")


if __name__ == "__main__":
    main()
