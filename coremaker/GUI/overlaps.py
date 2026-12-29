"""Material-aware 3D overlap detection for coremaker Trees using PyVista."""

from __future__ import annotations

from itertools import combinations
from pathlib import PurePath

import numpy as np
import pyvista as pv

from coremaker.geometries.box import Box
from coremaker.GUI.meshes import _dense_matrix
from coremaker.GUI.node_panel import build_tree_hierarchy
from coremaker.protocols.geometry import Geometry
from coremaker.tree import Tree


# Build a mapping from each node path to the set of all its ancestor paths.
def build_ancestors_map(tree: Tree) -> dict[PurePath, set[PurePath]]:
    """Return a mapping from each node path to the set of all its ancestor paths."""
    roots, children_map = build_tree_hierarchy(tree)
    ancestors: dict[PurePath, set[PurePath]] = {path: set() for path in tree.nodes}

    def _walk(path: PurePath, current_ancestors: set[PurePath]) -> None:
        ancestors[path] |= current_ancestors
        next_ancestors = current_ancestors | {path}
        for child in children_map.get(path, []):
            _walk(child, next_ancestors)

    for root in roots:
        _walk(root, set())
    return ancestors


# Decide whether two nodes should be checked for overlap using the material-aware parent-child rule.
def should_check_pair(
    path_a: PurePath,
    path_b: PurePath,
    tree: Tree,
    ancestors_map: dict[PurePath, set[PurePath]],
) -> bool:
    """Apply the material-aware parent-child rule.

    - If one node is an ancestor of the other and the ancestor has no material
      (`mixture is None`), ignore the overlap.
    - If the ancestor has a material (`mixture is not None`), or the two nodes
      are siblings / unrelated, check for overlap.
    """
    if path_a in ancestors_map.get(path_b, set()):
        return tree.nodes[path_a].mixture is not None
    if path_b in ancestors_map.get(path_a, set()):
        return tree.nodes[path_b].mixture is not None
    return True


# Return the 3D bounding-box intersection if two boxes strictly overlap on all three axes.
def _strict_bounds_overlap(
    bounds_a: tuple[float, ...],
    bounds_b: tuple[float, ...],
    eps: float = 1e-6,
) -> tuple[float, float, float, float, float, float] | None:
    """Return the overlapping bounding box if all 3 axes overlap by strictly more than `eps`."""
    xmin = max(float(bounds_a[0]), float(bounds_b[0]))
    xmax = min(float(bounds_a[1]), float(bounds_b[1]))
    ymin = max(float(bounds_a[2]), float(bounds_b[2]))
    ymax = min(float(bounds_a[3]), float(bounds_b[3]))
    zmin = max(float(bounds_a[4]), float(bounds_b[4]))
    zmax = min(float(bounds_a[5]), float(bounds_b[5]))

    if (xmax - xmin) > eps and (ymax - ymin) > eps and (zmax - zmin) > eps:
        return (xmin, xmax, ymin, ymax, zmin, zmax)
    return None


# Return True if the given geometry is an axis-aligned Box.
def _is_axis_aligned_box(geo: Geometry | None) -> bool:
    if not isinstance(geo, Box):
        return False
    rot = _dense_matrix(geo.transform_)[:3, :3]
    abs_rot = np.abs(rot)
    return bool(
        np.allclose(np.max(abs_rot, axis=1), 1.0, atol=1e-6)
        and np.allclose(np.sum(abs_rot, axis=1), 1.0, atol=1e-6)
    )


# Compute the 3D overlap mesh between two meshes, or return None if they do not strictly overlap.
def compute_pair_overlap(
    mesh_a: pv.PolyData,
    mesh_b: pv.PolyData,
    geo_a: Geometry | None = None,
    geo_b: Geometry | None = None,
    eps: float = 1e-6,
) -> pv.PolyData | None:
    """Compute the 3D overlap mesh between two meshes, or None if they do not strictly overlap."""
    overlap_bounds = _strict_bounds_overlap(mesh_a.bounds, mesh_b.bounds, eps=eps)
    if overlap_bounds is None:
        return None

    # Exact, instant analytical intersection for axis-aligned boxes
    if _is_axis_aligned_box(geo_a) and _is_axis_aligned_box(geo_b):
        return pv.Cube(bounds=overlap_bounds).triangulate()

    # General 3D boolean intersection for curved or rotated shapes
    try:
        inter = mesh_a.boolean_intersection(mesh_b)
        if inter is not None and inter.n_points > 0 and inter.n_cells > 0:
            if _strict_bounds_overlap(inter.bounds, overlap_bounds, eps=eps) is not None:
                return inter.triangulate()
    except Exception:
        pass

    return None


# Find and return all strictly overlapping 3D mesh regions among the currently selected nodes.
def compute_selected_overlaps(
    tree: Tree,
    selected_paths: set[PurePath],
    meshes: dict[PurePath, pv.PolyData | None],
    world_geometries: dict[PurePath, Geometry | None],
    ancestors_map: dict[PurePath, set[PurePath]],
    cache: dict[tuple[PurePath, PurePath], pv.PolyData | None] | None = None,
    eps: float = 1e-6,
) -> list[pv.PolyData]:
    """Find all strictly overlapping 3D regions among currently selected nodes.

    Skips parent-child pairs when the parent has no material (`mixture is None`),
    uses a strict bounding-box pre-filter so touching faces are ignored, and caches
    each pair's result so toggling checkboxes stays fast.
    """
    overlaps: list[pv.PolyData] = []
    ordered = sorted(selected_paths, key=str)

    for path_a, path_b in combinations(ordered, 2):
        mesh_a = meshes.get(path_a)
        mesh_b = meshes.get(path_b)
        if mesh_a is None or mesh_b is None:
            continue
        if not should_check_pair(path_a, path_b, tree, ancestors_map):
            continue

        key = (path_a, path_b)
        if cache is not None and key in cache:
            overlap_mesh = cache[key]
        else:
            overlap_mesh = compute_pair_overlap(
                mesh_a,
                mesh_b,
                geo_a=world_geometries.get(path_a),
                geo_b=world_geometries.get(path_b),
                eps=eps,
            )
            if cache is not None:
                cache[key] = overlap_mesh

        if overlap_mesh is not None:
            overlaps.append(overlap_mesh)

    return overlaps
