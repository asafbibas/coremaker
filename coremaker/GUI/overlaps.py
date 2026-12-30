"""Material-aware 3D overlap detection and warning analysis for coremaker objects using PyVista."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import PurePath
import warnings

import numpy as np
import pyvista as pv
import vtk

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
    # Silence VTK/PyVista warnings emitted when bounding boxes overlap but surfaces do not intersect
    prev_global_warn = vtk.vtkObject.GetGlobalWarningDisplay()
    prev_verbosity = vtk.vtkLogger.GetCurrentVerbosityCutoff()
    try:
        vtk.vtkObject.SetGlobalWarningDisplay(0)
        vtk.vtkLogger.SetStderrVerbosity(vtk.vtkLogger.VERBOSITY_OFF)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inter = mesh_a.boolean_intersection(mesh_b)
        if inter is not None and inter.n_points > 0 and inter.n_cells > 0:
            if _strict_bounds_overlap(inter.bounds, overlap_bounds, eps=eps) is not None:
                return inter.triangulate()
    except Exception:
        pass
    finally:
        vtk.vtkObject.SetGlobalWarningDisplay(prev_global_warn)
        vtk.vtkLogger.SetStderrVerbosity(prev_verbosity)

    return None


# Split an overlap PolyData mesh into its disconnected 3D volumetric bodies.
def _split_overlap_bodies(mesh: pv.PolyData, eps: float = 1e-6) -> list[pv.PolyData]:
    """Split a 3D overlap mesh into connected PolyData components with non-zero 3D extent."""
    if mesh is None or mesh.n_points == 0 or mesh.n_cells == 0:
        return []
    try:
        # Weld coincident seam vertices left by VTK boolean filters before connectivity splitting
        welded = mesh.clean(tolerance=1e-5)
        blocks = welded.split_bodies()
        bodies: list[pv.PolyData] = []
        for blk in blocks:
            surf = blk.extract_surface(algorithm="dataset_surface").triangulate()
            if surf.n_points > 0 and surf.n_cells > 0:
                if _strict_bounds_overlap(surf.bounds, surf.bounds, eps=eps) is not None:
                    bodies.append(surf)
        if bodies:
            return bodies
    except Exception:
        pass
    return [mesh] if _strict_bounds_overlap(mesh.bounds, mesh.bounds, eps=eps) is not None else []


# Intersect an existing group overlap mesh with one additional candidate node mesh.
def _intersect_group_with_node(
    group_mesh: pv.PolyData,
    group_paths: tuple[PurePath, ...],
    cand_path: PurePath,
    meshes: dict[PurePath, pv.PolyData | None],
    world_geometries: dict[PurePath, Geometry | None],
    eps: float = 1e-6,
) -> pv.PolyData | None:
    """Compute the 3D intersection between `group_mesh` and `meshes[cand_path]`."""
    cand_mesh = meshes.get(cand_path)
    if cand_mesh is None:
        return None
    overlap_bounds = _strict_bounds_overlap(group_mesh.bounds, cand_mesh.bounds, eps=eps)
    if overlap_bounds is None:
        return None

    # Exact analytical box intersection when all participating nodes are axis-aligned boxes
    if all(_is_axis_aligned_box(world_geometries.get(p)) for p in (*group_paths, cand_path)):
        return pv.Cube(bounds=overlap_bounds).triangulate()

    # Try boolean intersection first
    inter = compute_pair_overlap(group_mesh, cand_mesh, eps=eps)
    if inter is not None:
        return inter

    # Fallback: signed implicit-distance clipping against `cand_mesh` (handles 3+ curved meshes reliably)
    try:
        dist_mesh = group_mesh.compute_implicit_distance(cand_mesh)
        clipped = dist_mesh.clip_scalar(scalars="implicit_distance", value=-eps, invert=True)
        if clipped is not None and clipped.n_points > 0 and clipped.n_cells > 0:
            surf = clipped.extract_surface(algorithm="dataset_surface").triangulate()
            if surf.n_points > 0 and surf.n_cells > 0:
                if _strict_bounds_overlap(surf.bounds, overlap_bounds, eps=eps) is not None:
                    return surf
    except Exception:
        pass

    return None


# Format a single human-readable overlap warning line for a group of overlapping nodes.
def format_overlap_warning(paths: tuple[PurePath, ...], tree: Tree, name_map: dict[PurePath, str]) -> str:
    """Format an overlap warning string listing the overlapping nodes and tree name."""
    names = [name_map[p] for p in paths]
    if len(names) == 2:
        joined = f"{names[0]} and {names[1]}"
    else:
        joined = ", ".join(names[:-1]) + f", and {names[-1]}"

    if tree.type_key:
        tree_part = f" from tree {tree.type_key}"
    else:
        roots = [p for p in tree.nodes if len(p.parents) == 1]
        tree_part = f" from tree {roots[0].name}" if len(roots) == 1 and roots[0].name else ""

    return f"Warning: {joined}{tree_part} are overlapping."


# Build a human-readable display name map for all nodes in a tree (disambiguating duplicate leaf names).
def _build_node_display_names(tree: Tree) -> dict[PurePath, str]:
    counts = Counter((p.name or str(p)) for p in tree.nodes)
    display: dict[PurePath, str] = {}
    for p in tree.nodes:
        short = p.name or str(p)
        display[p] = short if counts[short] == 1 else str(p).replace("\\", "/")
    return display


# Find all overlapping 3D mesh regions AND formatted pairwise + multi-node overlap warnings.
def analyze_selected_overlaps(
    tree: Tree,
    selected_paths: set[PurePath],
    meshes: dict[PurePath, pv.PolyData | None],
    world_geometries: dict[PurePath, Geometry | None],
    ancestors_map: dict[PurePath, set[PurePath]],
    cache: dict[tuple[PurePath, PurePath], pv.PolyData | None] | None = None,
    group_cache: dict[tuple[PurePath, ...], pv.PolyData | None] | None = None,
    eps: float = 1e-6,
) -> tuple[list[pv.PolyData], list[str]]:
    """Compute both 3D overlap meshes and overlap warnings for all overlapping pairs and 3+ groups.

    - Every overlapping pair produces its own warning (e.g. Sphere1 & Sphere2, Sphere2 & Sphere3, Sphere1 & Sphere3).
    - Every 3+ node mutual overlap produces an additional warning listing all participating nodes together
      (e.g. Sphere1, Sphere2, and Sphere3).
    - Both pairwise (`cache`) and multi-node (`group_cache`) intersections are cached so toggling
      checkboxes in the tree panel stays instantaneous.
    """
    pair_map: dict[tuple[PurePath, PurePath], pv.PolyData] = {}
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
            pair_map[key] = overlap_mesh

    if not pair_map:
        return [], []

    overlap_meshes = list(pair_map.values())
    index_of = {p: idx for idx, p in enumerate(ordered)}

    # Collect all non-empty overlapping groups: pairs first, then 3+, 4+, ...
    overlapping_groups: list[tuple[PurePath, ...]] = list(pair_map.keys())
    current_level: dict[tuple[PurePath, ...], pv.PolyData] = dict(pair_map)

    while current_level:
        next_level: dict[tuple[PurePath, ...], pv.PolyData] = {}
        for group, grp_mesh in current_level.items():
            last_idx = index_of[group[-1]]
            for cand in ordered[last_idx + 1 :]:
                if not all((member, cand) in pair_map for member in group):
                    continue
                new_group = (*group, cand)
                if group_cache is not None and new_group in group_cache:
                    inter_mesh = group_cache[new_group]
                else:
                    inter_mesh = _intersect_group_with_node(
                        group_mesh=grp_mesh,
                        group_paths=group,
                        cand_path=cand,
                        meshes=meshes,
                        world_geometries=world_geometries,
                        eps=eps,
                    )
                    if group_cache is not None:
                        group_cache[new_group] = inter_mesh

                if inter_mesh is not None:
                    overlapping_groups.append(new_group)
                    next_level[new_group] = inter_mesh
        current_level = next_level

    name_map = _build_node_display_names(tree)
    warnings = [format_overlap_warning(group, tree, name_map) for group in overlapping_groups]
    return overlap_meshes, warnings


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
