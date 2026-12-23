"""Convert coremaker 3D geometries into clean PyVista PolyData meshes."""

from __future__ import annotations

from math import cos, pi, sin, sqrt
from pathlib import PurePath

import numpy as np
import pyvista as pv

from coremaker.geometries.annulus import Annulus
from coremaker.geometries.ball import Ball
from coremaker.geometries.box import Box
from coremaker.geometries.cylinder import FiniteCylinder
from coremaker.geometries.hex import HexPrism
from coremaker.geometries.holed import ConcreteHoledGeometry
from coremaker.geometries.infinite import _InfiniteGeometry
from coremaker.geometries.union import ConcreteUnionGeometry
from coremaker.protocols.geometry import Geometry
from coremaker.transform import Transform
from coremaker.tree import Tree


def _dense_matrix(transform: Transform) -> np.ndarray:
    """Return a dense 4x4 float numpy array from a coremaker Transform."""
    if transform.is_sparse():
        return np.asarray(transform.matrix.toarray(), dtype=float)
    return np.asarray(transform.matrix, dtype=float)


def _rotation_from_z_to_axis(axis: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Return a 3x3 rotation matrix mapping (0, 0, 1) onto `axis`."""
    target = np.asarray(axis, dtype=float)
    target = target / np.linalg.norm(target)
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(z, target))
    if np.isclose(c, 1.0):
        return np.eye(3)
    if np.isclose(c, -1.0):
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(z, target)
    s = float(np.linalg.norm(v))
    vx = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _box_to_mesh(geo: Box) -> pv.PolyData:
    dx, dy, dz = (float(v) for v in geo.dimensions)
    mesh = pv.Cube(center=(0.0, 0.0, 0.0), x_length=dx, y_length=dy, z_length=dz)
    mesh.transform(_dense_matrix(geo.transform_), inplace=True)
    return mesh.triangulate()


def _cylinder_to_mesh(geo: FiniteCylinder, resolution: int = 64) -> pv.PolyData:
    axis = np.asarray(geo.axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    mesh = pv.Cylinder(
        center=tuple(float(v) for v in geo.center),
        direction=tuple(float(v) for v in axis),
        radius=float(geo.radius),
        height=float(geo.length),
        resolution=resolution,
        capping=True,
    )
    return mesh.triangulate()


def _annulus_to_mesh(geo: Annulus, resolution: int = 64) -> pv.PolyData:
    """Build a closed, watertight hollow tube mesh (outer wall, inner wall, top & bottom ring caps)."""
    r_in = float(geo.inner_radius)
    r_out = float(geo.outer_radius)
    half_len = float(geo.length) / 2.0
    angles = np.linspace(0.0, 2.0 * pi, resolution, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    z_bot = np.full(resolution, -half_len)
    z_top = np.full(resolution, half_len)

    # 4 rings of `resolution` points along local Z
    outer_bot = np.column_stack([r_out * cos_a, r_out * sin_a, z_bot])
    outer_top = np.column_stack([r_out * cos_a, r_out * sin_a, z_top])
    inner_top = np.column_stack([r_in * cos_a, r_in * sin_a, z_top])
    inner_bot = np.column_stack([r_in * cos_a, r_in * sin_a, z_bot])
    points = np.vstack([outer_bot, outer_top, inner_top, inner_bot])

    rot = _rotation_from_z_to_axis(geo.axis)
    center = np.asarray(geo.center, dtype=float)
    points = (points @ rot.T) + center

    n = resolution
    faces: list[int] = []
    for k in range(n):
        kn = (k + 1) % n
        # Outer wall
        faces.extend([4, k, kn, n + kn, n + k])
        # Top annular cap
        faces.extend([4, n + k, n + kn, 2 * n + kn, 2 * n + k])
        # Inner wall
        faces.extend([4, 2 * n + k, 2 * n + kn, 3 * n + kn, 3 * n + k])
        # Bottom annular cap
        faces.extend([4, 3 * n + k, 3 * n + kn, kn, k])

    return pv.PolyData(points, faces).triangulate()


def _hexprism_to_mesh(geo: HexPrism) -> pv.PolyData:
    cx, cy, cz = (float(v) for v in geo.center)
    radius = float(geo.pitch) / sqrt(3.0)
    half_h = float(geo.height) / 2.0
    angles = [pi / 6.0 + k * pi / 3.0 for k in range(6)]
    bottom = np.array([[cx + radius * cos(a), cy + radius * sin(a), cz - half_h] for a in angles])
    top = np.array([[cx + radius * cos(a), cy + radius * sin(a), cz + half_h] for a in angles])
    points = np.vstack([bottom, top])

    faces: list[int] = []
    # Bottom and top hex caps
    faces.extend([6, 0, 5, 4, 3, 2, 1])
    faces.extend([6, 6, 7, 8, 9, 10, 11])
    # 6 vertical side quads
    for k in range(6):
        kn = (k + 1) % 6
        faces.extend([4, k, kn, 6 + kn, 6 + k])

    return pv.PolyData(points, faces).triangulate()


def _ball_to_mesh(geo: Ball, resolution: int = 36) -> pv.PolyData:
    mesh = pv.Sphere(
        radius=float(geo.radius),
        center=tuple(float(v) for v in geo.center),
        theta_resolution=resolution,
        phi_resolution=resolution,
    )
    return mesh.triangulate()


def extract_clean_edges(mesh: pv.PolyData, feature_angle: float = 25.0) -> pv.PolyData:
    """Extract sharp CAD-like boundary edges (no flat-face triangle diagonals).

    Faces meeting at angles > `feature_angle` (e.g. 90° box corners, cylinder rims)
    are kept as crisp lines, while coplanar triangles on the same flat face are hidden.
    """
    if mesh.n_points == 0 or mesh.n_cells == 0:
        return pv.PolyData()
    return mesh.extract_feature_edges(
        boundary_edges=True,
        non_manifold_edges=True,
        feature_edges=True,
        manifold_edges=False,
        feature_angle=feature_angle,
    )


def geometry_to_mesh(geo: Geometry | None) -> pv.PolyData | None:
    """Convert a world-space 3D coremaker Geometry into a PyVista PolyData mesh."""
    if geo is None or isinstance(geo, _InfiniteGeometry):
        return None
    if isinstance(geo, Box):
        return _box_to_mesh(geo)
    if isinstance(geo, FiniteCylinder):
        return _cylinder_to_mesh(geo)
    if isinstance(geo, Annulus):
        return _annulus_to_mesh(geo)
    if isinstance(geo, HexPrism):
        return _hexprism_to_mesh(geo)
    if isinstance(geo, Ball):
        return _ball_to_mesh(geo)
    if isinstance(geo, ConcreteUnionGeometry):
        parts = [m for sub in geo.geometries if (m := geometry_to_mesh(sub)) is not None]
        return pv.merge(parts).extract_surface().triangulate() if parts else None
    if isinstance(geo, ConcreteHoledGeometry):
        parts = [
            m
            for g in (geo.inclusive, *geo.internal_exclusives, *geo.external_exclusives)
            if (m := geometry_to_mesh(g)) is not None
        ]
        return pv.merge(parts).extract_surface().triangulate() if parts else None
    return None


def tree_to_world_geometries(tree: Tree) -> dict[PurePath, Geometry | None]:
    """Return each node's geometry transformed from local coordinates into world coordinates."""
    memdict: dict[PurePath, Transform] = {}
    world_geos: dict[PurePath, Geometry | None] = {}
    for path, node in tree.nodes.items():
        if isinstance(node.geometry, _InfiniteGeometry):
            world_geos[path] = None
            continue
        world_tf = tree.get_transform(path, memdict)
        world_geos[path] = node.geometry.transform(world_tf)
    return world_geos


def tree_to_meshes(tree: Tree) -> dict[PurePath, pv.PolyData | None]:
    """Build world-space PyVista meshes for every node in a coremaker Tree."""
    world_geos = tree_to_world_geometries(tree)
    return {path: geometry_to_mesh(geo) for path, geo in world_geos.items()}
