# SPDX-License-Identifier: MIT
# Octree/POI coverage & MIG computation using Blender BVH + S² grid.
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from pathlib import Path
import re

# ---------- S² Grid ----------
def _grid_s2_equal_angle(step_deg: float) -> np.ndarray:
    """Return Nx3 unit directions for an equal-angle grid (theta in [0,180), phi in [0,360))."""
    step = float(step_deg)
    thetas = np.deg2rad(np.arange(step/2.0, 180.0, step))
    phis   = np.deg2rad(np.arange(0.0, 360.0, step))
    dirs = []
    for th in thetas:
        sth, cth = np.sin(th), np.cos(th)
        for ph in phis:
            cph, sph = np.cos(ph), np.sin(ph)
            dirs.append([cph*sth, sph*sth, cth])
    D = np.asarray(dirs, dtype=np.float32)
    # normalize (guard numerical drift)
    D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-12
    return D

# ---------- Mesh / POI Sampling ----------
def _collect_mesh_world(obj: bpy.types.Object) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather triangulated WORLD-space geometry from obj and its mesh descendants.

    Returns (V Nx3 float32, F Mx3 int32, A M float64) where A are triangle areas.
    """
    _meshes = []
    if obj.type == 'MESH':
        _meshes.append(obj)
    for ch in obj.children_recursive:
        if ch.type == 'MESH':
            _meshes.append(ch)
    if not _meshes:
        return (np.zeros((0,3), np.float32),
                np.zeros((0,3), np.int32),
                np.zeros((0,),   np.float64))

    depsgraph = bpy.context.evaluated_depsgraph_get()
    V_all: list[np.ndarray] = []
    F_all: list[np.ndarray] = []
    A_all: list[np.ndarray] = []
    v_offset = 0

    for mobj in _meshes:
        obj_eval = mobj.evaluated_get(depsgraph)
        me = obj_eval.to_mesh()
        try:
            # bake to WORLD space
            me.transform(mobj.matrix_world)
            me.calc_loop_triangles()
            verts = np.array([v.co[:] for v in me.vertices], dtype=np.float32)
            if len(me.loop_triangles) == 0:
                continue
            tris = np.array([lt.vertices[:] for lt in me.loop_triangles], dtype=np.int32)
            # triangle areas via cross product
            p0, p1, p2 = verts[tris[:,0]], verts[tris[:,1]], verts[tris[:,2]]
            area = 0.5*np.linalg.norm(np.cross(p1-p0, p2-p0), axis=1)
            # drop degenerate/NaN
            valid = np.isfinite(area) & (area > 1e-18)
            if not np.any(valid):
                continue
            tris = tris[valid]
            area = area[valid].astype(np.float64)
            F_all.append(tris + v_offset)
            A_all.append(area)
            V_all.append(verts)
            v_offset += verts.shape[0]
        finally:
            obj_eval.to_mesh_clear()

    if not V_all:
        return (np.zeros((0,3), np.float32),
                np.zeros((0,3), np.int32),
                np.zeros((0,),   np.float64))

    V = np.concatenate(V_all, axis=0).astype(np.float32)
    F = np.concatenate(F_all, axis=0).astype(np.int32) if F_all else np.zeros((0,3), np.int32)
    A = np.concatenate(A_all, axis=0).astype(np.float64) if A_all else np.zeros((0,), np.float64)
    return V, F, A

def _face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = F.shape[0]
    N = np.zeros((n,3), dtype=np.float32)
    if n == 0: return N
    p0, p1, p2 = V[F[:,0]], V[F[:,1]], V[F[:,2]]
    C = np.cross(p1 - p0, p2 - p0)
    L = np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
    N = C / L
    return N

def _tri_centroids(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    if F.size == 0: return np.zeros((0,3), np.float32)
    return (V[F[:,0]] + V[F[:,1]] + V[F[:,2]]) / 3.0

def _sample_pois_area_weighted(V: np.ndarray, F: np.ndarray, A: np.ndarray, n_poi: int) -> Tuple[np.ndarray, np.ndarray]:
    """Sample POIs as triangle centroids with probability proportional to area.

    Returns (poi_xyz Nx3 float32, poi_normals Nx3 float32).
    """
    Ntri = F.shape[0]
    if Ntri == 0 or A.size == 0:
        return np.zeros((0,3), np.float32), np.zeros((0,3), np.float32)

    # area-weighted probs; fall back to uniform if total area is 0
    A = A.astype(np.float64)
    total = float(A.sum())
    if not np.isfinite(total) or total <= 0.0:
        probs = np.ones((Ntri,), dtype=np.float64) / float(Ntri)
    else:
        probs = A / total
        probs = probs / float(probs.sum())  # force exact sum==1

    if not math.isclose(float(probs.sum()), 1.0, rel_tol=1e-10, abs_tol=1e-12):
        print(f"[OCT][WARN] probs sum={float(probs.sum()):.12f}, Ntri={Ntri}, total_area={total:.6e}")

    k = int(min(n_poi, Ntri))
    # weighted sampling without replacement
    idx = np.random.choice(Ntri, size=k, replace=False, p=probs)

    C = _tri_centroids(V, F)[idx].astype(np.float32)
    N = _face_normals(V, F)[idx].astype(np.float32)
    # flip normals outward via mesh-centroid heuristic
    ctr = V.mean(axis=0, keepdims=True)
    d = C - ctr
    flip = (np.sum(N * d, axis=1) < 0.0)
    N[flip] *= -1.0
    return C, N

def _build_bvh_from_mesh(V: np.ndarray, F: np.ndarray) -> BVHTree:
    bm = bmesh.new()
    bm_verts = [bm.verts.new((float(v[0]), float(v[1]), float(v[2]))) for v in V]
    bm.verts.ensure_lookup_table()
    for tri in F:
        v0, v1, v2 = bm_verts[int(tri[0])], bm_verts[int(tri[1])], bm_verts[int(tri[2])]
        try:
            bm.faces.new((v0, v1, v2))
        except ValueError:
            # duplicate face; skip
            pass
    bm.faces.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm, epsilon=1e-8)
    bm.free()
    return bvh

# ---------- Visibility DB ----------
@dataclass
class VisibilityDB:
    s2_dirs: np.ndarray           # (M,3) unit directions
    poi_xyz: np.ndarray           # (N,3)
    poi_normals: np.ndarray       # (N,3)
    bvh: Optional[BVHTree]
    # For each S² dir j, a bitset (numpy bool array) of visible POIs
    vis_sets: List[np.ndarray]

    @classmethod
    def build(cls, rso_obj: bpy.types.Object, s2_step_deg: float, n_poi: int) -> "VisibilityDB":
        V, F, A = _collect_mesh_world(rso_obj)

        # repo-relative cache folder, keyed by mesh name + grid + POI count
        repo_root = Path(__file__).resolve().parents[2]
        cache_dir = repo_root / 'Scene' / 'coverage' / 'cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        name_safe = re.sub(r'[^0-9A-Za-z_.-]', '_', str(rso_obj.name))
        cache_file = cache_dir / f"{name_safe}_s2{int(s2_step_deg)}_poi{int(n_poi)}.npz"

        if cache_file.exists():
            try:
                with np.load(str(cache_file), allow_pickle=False) as d:
                    s2_dirs = d['s2_dirs']
                    poi_xyz = d['poi_xyz']
                    poi_normals = d['poi_normals']
                    vis_packed = d['vis_packed']
                    n_poi_saved = int(d['n_poi'])
                    vis_bits = np.unpackbits(vis_packed, axis=1)[:, :n_poi_saved]
                    vis_sets = [vis_bits[i].astype(bool) for i in range(vis_bits.shape[0])]
                print(f"[OCT] Loaded cache: {cache_file} (POIs={poi_xyz.shape[0]}, S2_dirs={s2_dirs.shape[0]})")
                # BVH is optional for runtime queries, but build it for completeness
                try:
                    bvh = _build_bvh_from_mesh(V, F) if V.shape[0] > 0 and F.shape[0] > 0 else None
                except Exception:
                    bvh = None
                return cls(s2_dirs=s2_dirs, poi_xyz=poi_xyz, poi_normals=poi_normals, bvh=bvh, vis_sets=vis_sets)
            except Exception as e:
                print(f"[OCT][WARN] Failed to load cache {cache_file}: {e}; rebuilding...")

        poi_xyz, poi_normals = _sample_pois_area_weighted(V, F, A, n_poi=n_poi)
        if poi_xyz.shape[0] == 0:
            print("[OCT][WARN] No POIs sampled (empty or degenerate mesh).")
        else:
            print(f"[OCT] POIs={poi_xyz.shape[0]} (from {F.shape[0]} tris)")
        bvh = _build_bvh_from_mesh(V, F)
        s2_dirs = _grid_s2_equal_angle(s2_step_deg)
        print(f"[OCT] S2_dirs step={s2_step_deg}\u00b0 -> {s2_dirs.shape[0]} directions")
        vis_sets = []
        eps = 1e-4  # ray origin offset to avoid self-hit (scene units)
        maxdist = 1e9
        for j, d in enumerate(s2_dirs):
            # a POI is visible from dir d if it's front-facing and nothing blocks along +d
            front = (np.sum(poi_normals * d[None, :], axis=1) > 1e-6)  # n·d > 0
            mask = np.zeros((poi_xyz.shape[0],), dtype=bool)
            for i in np.where(front)[0]:
                org = poi_xyz[i] + d * eps
                res = bvh.ray_cast(Vector(org.tolist()), Vector(d.tolist()), maxdist)
                # res is (location, normal, index, distance) or all-None
                if res is None:
                    mask[i] = True
                else:
                    loc, nrm, idx_hit, dist = res
                    # visible if no hit, or hit is essentially at the origin (self)
                    if idx_hit is None:
                        mask[i] = True
                    else:
                        try:
                            mask[i] = not (dist is not None and float(dist) > 1e-7)
                        except Exception:
                            mask[i] = False
            vis_sets.append(mask)
        # cache, packing the POI dimension to bits
        try:
            vis_arr = np.vstack(vis_sets).astype(np.uint8) if len(vis_sets) > 0 else np.zeros((0, poi_xyz.shape[0]), dtype=np.uint8)
            vis_packed = np.packbits(vis_arr, axis=1)
            np.savez_compressed(str(cache_file), s2_dirs=s2_dirs, poi_xyz=poi_xyz, poi_normals=poi_normals,
                                vis_packed=vis_packed, n_s2=vis_arr.shape[0], n_poi=poi_xyz.shape[0])
            print(f"[OCT] Saved cache to {cache_file}")
        except Exception as e:
            print(f"[OCT][WARN] Failed to save cache {cache_file}: {e}")

        return cls(s2_dirs=s2_dirs, poi_xyz=poi_xyz, poi_normals=poi_normals, bvh=bvh, vis_sets=vis_sets)

    def visible_pois_from_cam(self, cam_T_world: Matrix = None, cam_T_rso: Matrix = None, fov_deg: float = 45.0, debug: bool=False) -> np.ndarray:
        """Boolean mask over POIs visible to a camera.

        Pass cam_T_world (world space) or cam_T_rso (same frame as the POIs);
        cam_T_world wins if both given. fov_deg is the FULL field-of-view; the
        S² cone test uses the half-angle. Camera forward is -Z in camera local.
        """
        # accept a mathutils.Matrix or a 4x4 numpy array (for non-Blender callers)
        cam_T = cam_T_world if cam_T_world is not None else cam_T_rso
        try:
            if isinstance(cam_T, np.ndarray):
                cam_T = Matrix(cam_T.tolist())
        except Exception:
            # leave as-is; downstream will raise a useful error
            pass
        if cam_T is None:
            raise ValueError("visible_pois_from_cam requires cam_T_world or cam_T_rso")

        # camera rotation in the POI coordinate frame
        cam_R_world = cam_T.to_3x3()
        look_dir_world = (cam_R_world @ Vector((0.0, 0.0, -1.0))).normalized()
        look = np.array(look_dir_world[:], dtype=np.float32)

        # S² directions within the FOV cone around look (both in WORLD)
        half_angle = float(fov_deg) * 0.5
        cos_thr = math.cos(math.radians(half_angle))
        dots = self.s2_dirs @ look
        in_cone = dots >= cos_thr
        if debug:
            print(f"[OCT] fov_deg(full)={fov_deg:.2f}, half={half_angle:.2f}, cone_dirs={int(in_cone.sum())}/{len(dots)}")

        if not np.any(in_cone):
            return np.zeros((self.poi_xyz.shape[0],), dtype=bool)

        mask = np.zeros((self.poi_xyz.shape[0],), dtype=bool)
        for j in np.where(in_cone)[0]:
            mask |= self.vis_sets[j]
        if debug:
            print(f"[OCT] visible_pois_now={int(mask.sum())} / {self.poi_xyz.shape[0]}")
        return mask


@dataclass
class CoverageTracker:
    n_poi: int
    hits: np.ndarray
    def __init__(self, n_poi: int):
        self.n_poi = n_poi
        self.hits = np.zeros((n_poi,), dtype=np.int32)
    def update(self, vis_mask: np.ndarray):
        self.hits[:len(vis_mask)] += vis_mask.astype(np.int32)
    def coverage_pct(self) -> float:
        return float((self.hits > 0).sum()) / float(self.n_poi + 1e-9)

# ---------- Info Tracker / MIG ----------
@dataclass
class InfoTracker:
    poi_xyz: np.ndarray
    poi_normals: np.ndarray
    C: float
    beta: float
    norm: float
    J: float = 0.0
    def frame_mig(self,
                  vis_mask: np.ndarray,
                  cam_world: Vector,
                  cam_R_world: Matrix) -> float:
        """Compute MIG for the current frame; update internal J and return normalized ΔU in [0,1]."""
        idx = np.where(vis_mask)[0]
        if idx.size == 0:
            return 0.0
        P = self.poi_xyz[idx]          # WORLD
        N = self.poi_normals[idx]      # WORLD
        cam = np.array(cam_world[:], dtype=np.float32)[None, :]  # (1,3) WORLD
        # cam->POI vectors, inverse-square falloff weighted by incidence cosine
        v = P - cam
        d2 = np.sum(v * v, axis=1) + 1e-12
        vhat = v / np.sqrt(d2)[:, None]
        cos_inc = np.clip(np.sum(N * vhat, axis=1), 0.0, 1.0)
        lam = (self.C / d2) * (np.maximum(0.0, cos_inc) ** self.beta)
        # concave utility: log1p of accumulated J, return the increment
        dJ = float(np.sum(lam))
        U_prev = math.log1p(self.J)
        U_new = math.log1p(self.J + dJ)
        deltaU = U_new - U_prev
        self.J += dJ
        return float(np.clip(deltaU * self.norm, 0.0, 1.0))

# ---------- Self-test (run inside Blender) ----------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args, _ = parser.parse_known_args()
    if args.selftest:
        # icosphere if the scene has no mesh
        if not any(o.type == 'MESH' for o in bpy.data.objects):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0, location=(0,0,0))
        rso = next((o for o in bpy.data.objects if o.type == 'MESH'), None)
        assert rso is not None, "Need a mesh for selftest."
        db = VisibilityDB.build(rso_obj=rso, s2_step_deg=10.0, n_poi=500)
        # cam at +Z, looking down -Z
        cam_T = Matrix.Translation((0.0, 0.0, 3.0)) @ Matrix.Identity(4)
        fov_deg = 30.0
        vm = db.visible_pois_from_cam(cam_T_world=cam_T, fov_deg=fov_deg, debug=True)
        cov = CoverageTracker(n_poi=db.poi_xyz.shape[0])
        cov.update(vm)
        info = InfoTracker(poi_xyz=db.poi_xyz, poi_normals=db.poi_normals, C=1.0, beta=1.5, norm=0.25)
        mig = info.frame_mig(vm, cam_world=Vector((0.0,0.0,3.0)), cam_R_world=Matrix.Identity(3))
        print(f"[SELFTEST] POIs: {db.poi_xyz.shape[0]}, visible_now: {int(vm.sum())}, coverage%: {cov.coverage_pct():.3f}, MIG:{mig:.3f}")
