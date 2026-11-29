"""Read-only, CPU-only reference overlap measurement for the audited Gripper assets.
Input actor poses use metres and qw,qx,qy,qz; output volumes use mm^3.
This helper changes no simulator state or project files.
"""

from dataclasses import dataclass

from pathlib import Path

import hashlib

import struct

import numpy as np

from scipy.optimize import linprog

from scipy.spatial import ConvexHull, HalfspaceIntersection

def load_stl(path):
    raw = path.read_bytes()
    count = struct.unpack_from("<I", raw, 80)[0]
    if len(raw) != 84 + count * 50:
        raise ValueError("Unexpected STL encoding")
    return np.array([struct.unpack_from("<9f", raw, 84 + 50 * i + 12)
                     for i in range(count)]).reshape(-1, 3, 3)

def signed_volume(triangles):
    return float(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6.)

@dataclass
class Poly:
    vertices: np.ndarray
    normal: np.ndarray
    offset: np.ndarray
    edges: np.ndarray
    volume: float
    name: str

    def transform(self, rotation, translation):
        normal = np.einsum("ij,kj->ik", self.normal, rotation)
        vertices = np.einsum("ij,kj->ik", self.vertices, rotation) + translation
        return Poly(vertices, normal, self.offset + np.einsum("ij,j->i", normal, translation),
                    self.edges, self.volume, self.name)

def prism(points2, axes, axis, lower, upper, name):
    hull = ConvexHull(np.unique(points2, axis=0))
    polygon = hull.points[hull.vertices]
    count = len(polygon)
    vertices = np.zeros((2 * count, 3))
    vertices[:, axes] = np.vstack([polygon, polygon])
    vertices[:count, axis] = lower
    vertices[count:, axis] = upper
    normal = np.zeros((len(hull.equations) + 2, 3))
    normal[:-2, axes] = hull.equations[:, :2]
    normal[-2, axis], normal[-1, axis] = 1., -1.
    offset = np.r_[-hull.equations[:, 2], upper, -lower]
    index = np.arange(count)
    edges = np.vstack([np.c_[index, np.roll(index, -1)],
                       np.c_[index + count, np.roll(index, -1) + count],
                       np.c_[index, index + count]])
    return Poly(vertices, normal, offset, edges, float(hull.volume * (upper - lower)), name)

def quaternion_matrix(q):
    q = np.array(q, float, copy=True)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("UNKNOWN: invalid quaternion")
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)]])

def load_assets(project):
    assets = project / "kinova_wheel/assets/custom/wheel_and_mount"
    wheel = load_stl(assets / "wheel_gripper.stl")
    hub = load_stl(assets / "wheel_mount_hub.stl")
    wv = np.unique(wheel.reshape(-1, 3), axis=0)
    hv = np.unique(hub.reshape(-1, 3), axis=0)
    if not np.array_equal(np.unique(wv[:, 2]), [0., 30., 90.]):
        raise ValueError("Wheel is not the audited three-level geometry")
    if not np.array_equal(np.unique(hv[:, 1]), [25., 33., 73.]):
        raise ValueError("Hub is not the audited three-level geometry")
    phi = np.radians(90 + 72 * np.arange(5))
    centres = np.c_[30*np.cos(phi), 30*np.sin(phi)]
    bottom = wv[wv[:, 2] == 0., :2]
    outer = prism(bottom, (0, 1), 2, 0., 30., "wheel_outer")
    holes = [prism(bottom[np.linalg.norm(bottom-c, axis=1) < 10.1], (0, 1), 2,
                   0., 30., f"hole_{i}") for i, c in enumerate(centres)]
    block = prism(wv[wv[:, 2] == 90., :2], (0, 1), 2, 30., 90., "grip_block")
    block_polygon = block.vertices[:len(block.vertices)//2, :2]
    block_edges = np.roll(block_polygon, -1, axis=0)-block_polygon
    block_lengths = np.linalg.norm(block_edges, axis=1)
    longest = block_edges[block_lengths.argmax()]
    block_angle = (np.degrees(np.arctan2(longest[1], longest[0]))+90.) % 180. - 90.
    base = prism(hv[hv[:, 1] == 25.][:, [0, 2]], (0, 2), 1, 25., 33., "hub_base")
    rotation = quaternion_matrix([.67249851, -.67249851, .21850801, .21850801])
    translation = np.array([77., 33., 125.])
    centres_hub = np.c_[centres, np.zeros(5)] @ rotation.T + translation
    caps = hv[hv[:, 1] == 73.][:, [0, 2]]
    pegs = [prism(caps[np.linalg.norm(caps-c[[0,2]], axis=1) < 5.1], (0, 2), 1,
                  33., 73., f"peg_{i}") for i, c in enumerate(centres_hub)]
    expected_wheel = outer.volume - sum(p.volume for p in holes) + block.volume
    expected_hub = base.volume + sum(p.volume for p in pegs)
    validation = {"wheel_stl_signed_volume_mm3": signed_volume(wheel),
                  "wheel_csg_volume_mm3": expected_wheel,
                  "hub_stl_signed_volume_mm3": signed_volume(hub),
                  "hub_csg_volume_mm3": expected_hub,
                  "wheel_outer_sides": len(outer.vertices)//2,
                  "wheel_hole_sides": [len(p.vertices)//2 for p in holes],
                  "block_vertices": block.vertices.tolist(),
                  "block_edge_lengths_mm": block_lengths.tolist(),
                  "block_long_axis_angle_deg_mod180": float(block_angle),
                  "wheel_source_sha256": hashlib.sha256((assets / "wheel_gripper.stl").read_bytes()).hexdigest(),
                  "hub_source_sha256": hashlib.sha256((assets / "wheel_mount_hub.stl").read_bytes()).hexdigest(),
                  "hub_base_sides": len(base.vertices)//2,
                  "hub_peg_sides": [len(p.vertices)//2 for p in pegs]}
    validation["wheel_boundary_validation"] = boundary_check(
        wheel, [outer, *holes, block], lambda points: wheel_membership(outer, holes, block, points))
    validation["hub_boundary_validation"] = boundary_check(
        hub, [base, *pegs], lambda points: union_membership([base, *pegs], points))
    if abs(expected_wheel-signed_volume(wheel)) > .01 or abs(expected_hub-signed_volume(hub)) > .01:
        raise ValueError("CSG volume does not match reference STL")
    for key in ("wheel_boundary_validation", "hub_boundary_validation"):
        boundary = validation[key]
        if boundary["max_centroid_distance_to_csg_boundary_plane_mm"] > 1e-5:
            raise ValueError(f"UNKNOWN: {key} plane discrepancy")
        check = boundary["offset_membership_checks"][1]
        if check["both_correct"] != boundary["triangles"]:
            raise ValueError(f"UNKNOWN: {key} fails oriented boundary membership")
    return outer, holes, block, [base, *pegs], rotation, translation, wheel, hub, validation

def bounds_separated(a, b, tolerance=1e-9):
    overlap = np.minimum(a.vertices.max(0), b.vertices.max(0)) - np.maximum(a.vertices.min(0), b.vertices.min(0))
    return np.any(overlap < -tolerance)

def clipped_edge_points(a, b, tolerance=1e-9):
    starts = a.vertices[a.edges[:, 0]]
    directions = a.vertices[a.edges[:, 1]] - starts
    slope = np.einsum("ij,kj->ik", directions, b.normal)
    room = b.offset - np.einsum("ij,kj->ik", starts, b.normal)
    parallel = np.abs(slope) < 1e-12
    ratios = np.zeros_like(room)
    np.divide(room, slope, out=ratios, where=~parallel)
    lower = np.maximum(0., np.where(slope < -1e-12, ratios, -np.inf).max(1))
    upper = np.minimum(1., np.where(slope > 1e-12, ratios, np.inf).min(1))
    valid = (lower <= upper + tolerance) & np.all(~parallel | (room >= -tolerance), axis=1)
    return np.vstack([starts[valid] + lower[valid, None]*directions[valid],
                      starts[valid] + upper[valid, None]*directions[valid]])

def intersection_clip(a, b):
    if bounds_separated(a, b):
        return 0.
    points = np.vstack([clipped_edge_points(a, b), clipped_edge_points(b, a)])
    if len(points) < 4:
        return 0.
    points = np.unique(np.round(points, 10), axis=0)
    if len(points) < 4 or np.linalg.matrix_rank(points-points.mean(0), tol=1e-8) < 3:
        return 0.
    volume = float(ConvexHull(points).volume)
    if not np.isfinite(volume) or volume > min(a.volume, b.volume) + 1e-4:
        raise RuntimeError("UNKNOWN: invalid edge-clipping volume")
    return volume

def intersection_hsi(a, b):
    if bounds_separated(a, b):
        return 0.
    normal = np.vstack([a.normal, b.normal])
    offset = np.r_[a.offset, b.offset]
    result = linprog([0., 0., 0., -1.], A_ub=np.c_[normal, np.ones(len(normal))],
                     b_ub=offset, bounds=[(None, None)]*3 + [(0., None)], method="highs",
                     options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if result.status == 2:
        return 0.
    if not result.success:
        raise RuntimeError(f"UNKNOWN: Chebyshev LP failed: {result.message}")
    if result.x[3] <= 1e-7:
        # A strict interior point is unavailable. Resolve boundary-only cases by
        # an independent edge-clipping construction, not by silently calling zero.
        return intersection_clip(a, b)
    vertices = HalfspaceIntersection(np.c_[normal, -offset], result.x[:3]).intersections
    volume = float(ConvexHull(vertices).volume)
    if not np.isfinite(volume) or volume > min(a.volume, b.volume) + 1e-4:
        raise RuntimeError("UNKNOWN: invalid halfspace-intersection volume")
    return volume

def overlap_volume(geometry, rotation, translation, method=intersection_hsi, *, return_components=False):
    outer, holes, block, hub_parts = geometry
    if (not np.isfinite(rotation).all() or not np.isfinite(translation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9, rtol=0.)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-9, rtol=0.)):
        raise ValueError("UNKNOWN: invalid rigid transformation")
    transformed = [p.transform(rotation, translation) for p in [outer, *holes, block]]
    positive, negative, disc_outer_volume, block_volume = 0., 0., 0., 0.
    terms = []
    for i, part in enumerate(transformed):
        for hub in hub_parts:
            volume = method(part, hub)
            if volume > 1e-6:
                terms.append([part.name, hub.name, volume])
            if i == 0 or i == len(transformed)-1:
                positive += volume
                if i == 0:
                    disc_outer_volume += volume
                else:
                    block_volume += volume
            else:
                negative += volume
    raw = positive-negative
    if raw < -1e-4:
        raise RuntimeError(f"UNKNOWN: negative CSG overlap {raw}")
    if raw > min(outer.volume-sum(p.volume for p in holes)+block.volume,
                 sum(p.volume for p in hub_parts)) + 1e-4:
        raise RuntimeError("UNKNOWN: overlap larger than input solids")
    if return_components:
        disc_raw = disc_outer_volume-negative
        if disc_raw < -1e-4:
            raise RuntimeError(f"UNKNOWN: negative disc overlap {disc_raw}")
        return {"reference_disc_hub_overlap_mm3": max(disc_raw, 0.),
                "reference_gripblock_hub_overlap_mm3": block_volume,
                "reference_total_wheel_hub_overlap_mm3": max(disc_raw, 0.)+block_volume,
                "raw_disc_hub_overlap_mm3": disc_raw,
                "raw_total_overlap_mm3": raw,
                "method": "reference_prismatic_csg_hsi_v1"}
    return max(raw, 0.), terms, raw

def membership(poly, points, tolerance=1e-9):
    return np.all(np.einsum("ij,kj->ik", points, poly.normal) <= poly.offset + tolerance, axis=1)

def build_reference_model(project):
    """Pin the audited assets and prepare one reusable offline measurement model."""
    loaded = load_assets(Path(project))
    validation = loaded[-1]
    expected = {
        "wheel_source_sha256": "70e2e9a907b584c5b0f7843a09f32e356ef8737a8e0dcc4dfd554796717269d7",
        "hub_source_sha256": "bfde5a5f0bd59b68c261b6cdc6352e8298fcee5d8400b1dcf641dd135c268a86",
    }
    for key, value in expected.items():
        if validation[key] != value:
            raise ValueError(f"UNKNOWN: source geometry fingerprint changed: {key}")
    wheel = np.unique(loaded[6].reshape(-1, 3), axis=0)
    hub = loaded[7].reshape(-1, 3)
    return {"geometry": loaded[:4], "wheel_vertices_mm": wheel,
            "hub_bounds_mm": np.vstack([hub.min(0), hub.max(0)]),
            "validation": validation}

def measure_reference_frame(model, wheel_pose_p_qwxyz, hub_pose_p_qwxyz):
    """Input actor poses are [metres, qw,qx,qy,qz]; output volumes are mm^3.

    One frame failure is UNKNOWN/null, never a fabricated zero-volume result.
    There is no simulator interaction or project mutation.
    """
    keys = ("reference_disc_hub_overlap_mm3", "reference_gripblock_hub_overlap_mm3",
            "reference_total_wheel_hub_overlap_mm3")
    try:
        wheel = np.asarray(wheel_pose_p_qwxyz, float)
        hub = np.asarray(hub_pose_p_qwxyz, float)
        if wheel.shape != (7,) or hub.shape != (7,) or not np.isfinite(wheel).all() or not np.isfinite(hub).all():
            raise ValueError("invalid actor pose")
        rw, rh = quaternion_matrix(wheel[3:]), quaternion_matrix(hub[3:])
        rotation = np.einsum("ji,jk->ik", rh, rw)
        translation = np.einsum("ji,j->i", rh, (wheel[:3]-hub[:3])*1000.)
        vertices = np.einsum("ij,kj->ik", model["wheel_vertices_mm"], rotation) + translation
        bounds = model["hub_bounds_mm"]
        gaps = np.maximum(bounds[0]-vertices.max(0), vertices.min(0)-bounds[1])
        separated = bool(np.any(gaps > 1e-5))
        if separated:
            result = {key: 0. for key in keys}
            result["method"] = "reference_mesh_aabb_separation_v1"
        else:
            result = overlap_volume(model["geometry"], rotation, translation, return_components=True)
        result.update(geometry_valid=True, reference_aabb_separated=separated,
                      reference_aabb_axis_gaps_mm=gaps.tolist())
        return result
    except Exception as error:
        result = {key: None for key in keys}
        result.update(geometry_valid=False, error=f"{type(error).__name__}: {error}",
                      method="reference_prismatic_csg_hsi_v1")
        return result

def union_membership(parts, points):
    result = np.zeros(len(points), bool)
    for poly in parts:
        result |= membership(poly, points)
    return result

def wheel_membership(outer, holes, block, points):
    result = membership(outer, points)
    for poly in holes:
        result &= ~membership(poly, points)
    return result | membership(block, points)

def boundary_check(triangles, parts, classify):
    centre = triangles.mean(axis=1)
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    plane_normal = np.vstack([part.normal for part in parts])
    plane_offset = np.concatenate([part.offset for part in parts])
    plane_error = np.abs(np.einsum("ij,kj->ik", centre, plane_normal)-plane_offset).min(axis=1)
    result = {"triangles": len(triangles), "max_centroid_distance_to_csg_boundary_plane_mm": float(plane_error.max()),
              "offset_membership_checks": []}
    for eps in [1e-3, 1e-4, 1e-5]:
        inside = classify(centre-eps*normal)
        outside = ~classify(centre+eps*normal)
        result["offset_membership_checks"].append({"normal_offset_mm": eps,
                                                   "inside_correct": int(inside.sum()),
                                                   "outside_correct": int(outside.sum()),
                                                   "both_correct": int((inside & outside).sum())})
    return result
