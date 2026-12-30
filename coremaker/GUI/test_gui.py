"""Automated tests and runnable 3D GUI demos for coremaker.GUI.

Run automated tests:
    pytest coremaker/GUI/test_gui.py

Launch the 4-boxes-in-a-box interactive 3D demo:
    python -m coremaker.GUI.test_gui

Launch the 4-boxes demo with the parallel XY cut plane pre-enabled at z=0:
    python -m coremaker.GUI.test_gui cut

Launch the mixed-shapes 3D demo (Box, Cylinder, Annulus, HexPrism, Ball):
    python -m coremaker.GUI.test_gui mixed

Launch the overlapping-boxes 3D demo (shows red overlap):
    python -m coremaker.GUI.test_gui overlap
"""

from __future__ import annotations

import os
import sys
from pathlib import Path, PurePath

import isotopes
import numpy as np
from PySide6.QtWidgets import QApplication
from coremaker.grids.cartgrid import CartesianGrid, cartesian_sites
from coremaker.grids.lattice import CartesianLattice
from coremaker.geometries.annulus import Annulus
from coremaker.geometries.ball import Ball
from coremaker.geometries.box import Box
from coremaker.geometries.cylinder import FiniteCylinder
from coremaker.geometries.hex import HexPrism
from coremaker.GUI.app import ViewerWindow, display_interface
from coremaker.GUI.meshes import extract_clean_edges, geometry_to_mesh, tree_to_meshes
from coremaker.geometries.holed import ConcreteHoledGeometry
from coremaker.materials.aluminium import aluminium
from coremaker.materials.mixture import Mixture
from coremaker.transform import Transform
from coremaker.tree import Node, Tree
from coremaker.surfaces.sphere import Sphere


# Build a demo Tree with a 10x10x10 outer Box filled by four 5x5x10 quadrant Boxes.
def make_four_boxes_tree() -> Tree:
    """Create a 10x10x10 Box completely filled by four 5x5x10 quadrant Boxes."""
    tree = Tree(type_key="four_boxes")

    big_path = PurePath("big_box")
    big_node = Node(geometry=Box(center=(0.0, 0.0, 0.0), dimensions=(10.0, 10.0, 10.0)))
    tree.nodes[big_path] = big_node

    quadrants = {
        "bottom_left": (-2.5, -2.5, 0.0),
        "bottom_right": (2.5, -2.5, 0.0),
        "top_left": (-2.5, 2.5, 0.0),
        "top_right": (2.5, 2.5, 0.0),
    }
    children = []
    for name, center in quadrants.items():
        child_path = big_path / name
        child_node = Node(geometry=Box(center=center, dimensions=(5.0, 5.0, 10.0)), mixture=aluminium)
        tree.nodes[child_path] = child_node
        children.append((child_path, child_node))

    tree.inclusive[big_path] = children
    return tree


# Build a demo Tree with an outer Box containing a FiniteCylinder, Annulus, HexPrism, and Ball.
def make_mixed_shapes_tree() -> Tree:
    """Create an outer Box containing a FiniteCylinder, Annulus, HexPrism, and Ball."""
    tree = Tree(type_key="mixed_shapes")

    outer_path = PurePath("outer_box")
    outer_node = Node(geometry=Box(center=(0.0, 0.0, 0.0), dimensions=(24.0, 16.0, 10.0)))
    tree.nodes[outer_path] = outer_node

    items = {
        "cylinder": FiniteCylinder(center=(-7.0, -3.5, 0.0), radius=2.5, length=8.0, axis=(0.0, 0.0, 1.0)),
        "annulus": Annulus(center=(-7.0, 3.5, 0.0), inner_radius=1.2, outer_radius=2.5, length=8.0, axis=(0.0, 0.0, 1.0)),
        "hex_prism": HexPrism(center=(3.0, 0.0, 0.0), pitch=5.0, height=8.0),
        "sphere": Ball(center=(9.0, 0.0, 0.0), radius=2.5),
    }
    children = []
    for name, geo in items.items():
        p = outer_path / name
        n = Node(geometry=geo, mixture=aluminium)
        tree.nodes[p] = n
        children.append((p, n))

    tree.exclusive[outer_path] = children
    return tree


# Build a demo Tree with two overlapping Boxes and one separate Box inside a container.
def make_overlapping_boxes_tree() -> Tree:
    """Create a container with two overlapping boxes and one separate box."""
    tree = Tree(type_key="overlapping_boxes")

    root_path = PurePath("scene")
    root_node = Node(geometry=Box(center=(0.0, 0.0, 0.0), dimensions=(16.0, 12.0, 8.0)))
    tree.nodes[root_path] = root_node

    box_a_path = root_path / "box_a"
    box_a = Node(geometry=Box(center=(-2.0, 0.0, 0.0), dimensions=(6.0, 6.0, 6.0)), mixture=aluminium)
    box_b_path = root_path / "box_b"
    box_b = Node(geometry=Box(center=(1.0, 1.0, 0.0), dimensions=(6.0, 6.0, 6.0)), mixture=aluminium)
    box_c_path = root_path / "box_c"
    box_c = Node(geometry=Box(center=(6.0, -3.0, 0.0), dimensions=(3.0, 3.0, 6.0)), mixture=aluminium)

    for p, n in ((box_a_path, box_a), (box_b_path, box_b), (box_c_path, box_c)):
        tree.nodes[p] = n
    tree.inclusive[root_path] = [(box_a_path, box_a), (box_b_path, box_b), (box_c_path, box_c)]
    return tree



# Build a demo Tree with three concentric hollow spherical shells (ConcreteHoledGeometry).
def createSphere()->Tree:
    tree = Tree(type_key="Spheres")

    U_mixture = Mixture.by_weight_density({isotopes.U: 19.1}, 23)
    shell1 = ConcreteHoledGeometry(
        inclusive=Ball(center=(0.0, 5.0, 0.0), radius=10),
        internal_exclusives=[Ball(center=(0.0, 5.0, 0.0), radius=9)],
    )
    shell2 = ConcreteHoledGeometry(
        inclusive=Ball(center=(5.0, 0.0, 0.0), radius=10),
        internal_exclusives=[Ball(center=(5.0, 0.0, 0.0), radius=9)],
    )
    shell3 = ConcreteHoledGeometry(
        inclusive=Ball(center=(0.0, 0.0, 5.0), radius=10),
        internal_exclusives=[Ball(center=(0.0, 0.0, 5.0), radius=9)],
    )
    box_a_path = PurePath("Sphere1")
    box_a = Node(geometry=shell1, mixture=aluminium)
    box_b_path = PurePath("Sphere2")
    box_b = Node(geometry=shell2, mixture=aluminium)
    box_c_path = PurePath("Sphere3")
    box_c = Node(geometry=shell3, mixture=aluminium)
    
    for p, n in ((box_a_path, box_a), (box_b_path, box_b), (box_c_path, box_c)):
        tree.nodes[p] = n
    return tree


# Build a demo Tree with a Ball that has a FiniteCylinder bore passing through it.
def make_ball_with_cylinder_tree() -> Tree:
    """Create a Ball with a FiniteCylinder passing through it."""
    tree = Tree(type_key="ball_with_cylinder")

    root_path = PurePath("ball_with_bore")
    ball_with_bore = ConcreteHoledGeometry(
        inclusive=Ball(center=(0.0, 0.0, 0.0), radius=10.0),
        internal_exclusives=[],
        external_exclusives=[
            FiniteCylinder(center=(0.0, 0.0, 0.0), radius=3.0, length=24.0, axis=(0.0, 0.0, 1.0))
        ],
    )
    ball_a_path = root_path / "Sphere1"
    ball_a = Node(geometry=Ball(center=(0.0, 0.0, 0.0), radius=2), mixture=aluminium)

    tree.nodes[root_path] = Node(geometry=ball_with_bore, mixture=aluminium)
    tree.nodes[ball_a_path] = ball_a
    tree.exclusive[root_path] = [(ball_a_path, ball_a)]
    return tree


# Build a demo Tree with a big box containing 4 inclusive quadrant boxes, each with:
# - an exclusive main sphere (containing an exclusive inner sphere), plus
# - two additional exclusive spheres that do not intersect the main sphere.
def make_boxes_with_nested_spheres_tree() -> Tree:
    """Create a big box with 4 inclusive boxes, each holding a nested sphere and 2 non-intersecting spheres."""
    tree = Tree(type_key="boxes_with_nested_spheres")

    big_path = PurePath("big_box")
    big_node = Node(geometry=Box(center=(0.0, 0.0, 0.0), dimensions=(20.0, 20.0, 12.0)))
    tree.nodes[big_path] = big_node

    quadrants = {
        "bottom_left": (-5.0, -5.0, 0.0),
        "bottom_right": (5.0, -5.0, 0.0),
        "top_left": (-5.0, 5.0, 0.0),
        "top_right": (5.0, 5.0, 0.0),
    }

    box_children = []
    for name, (cx, cy, cz) in quadrants.items():
        box_path = big_path / name
        box_node = Node(geometry=Box(center=(cx, cy, cz), dimensions=(10.0, 10.0, 12.0)), mixture=aluminium)
        tree.nodes[box_path] = box_node
        box_children.append((box_path, box_node))

        # Main exclusive sphere with an exclusive inner sphere inside it
        main_sphere_path = box_path / "main_sphere"
        main_sphere_node = Node(geometry=Ball(center=(cx, cy, cz), radius=2.0), mixture=aluminium)
        tree.nodes[main_sphere_path] = main_sphere_node

        inner_sphere_path = main_sphere_path / "inner_sphere"
        inner_sphere_node = Node(geometry=Ball(center=(cx, cy, cz), radius=0.9), mixture=aluminium)
        tree.nodes[inner_sphere_path] = inner_sphere_node
        tree.exclusive[main_sphere_path] = [(inner_sphere_path, inner_sphere_node)]

        # Two additional exclusive spheres in the box that do not intersect main_sphere
        extra1_path = box_path / "extra_sphere_1"
        extra1_node = Node(geometry=Ball(center=(cx - 3.0, cy - 3.0, cz), radius=1.0), mixture=aluminium)
        tree.nodes[extra1_path] = extra1_node

        extra2_path = box_path / "extra_sphere_2"
        extra2_node = Node(geometry=Ball(center=(cx + 3.0, cy + 3.0, cz), radius=1.0), mixture=aluminium)
        tree.nodes[extra2_path] = extra2_node

        tree.exclusive[box_path] = [
            (main_sphere_path, main_sphere_node),
            (extra1_path, extra1_node),
            (extra2_path, extra2_node),
        ]

    tree.inclusive[big_path] = box_children
    return tree



def make_core_example():
    """Create a Core combining a fixed ex-grid Tree (pool + reflector + lattice) and a populated Grid."""
    from coremaker.core import Core
    from coremaker.grids.cartgrid import CartesianGrid, cartesian_sites
    from coremaker.grids.lattice import CartesianLattice

    # 1. Define two movable rod Trees: a fuel rod (cladding + fuel meat) and a control rod
    fuel_rod = Tree(type_key="fuel_rod")
    clad_p = PurePath("cladding")
    meat_p = clad_p / "fuel_meat"
    fuel_rod.nodes[clad_p] = Node(
        geometry=FiniteCylinder(center=(0.0, 0.0, 0.0), radius=1.2, length=10.0, axis=(0.0, 0.0, 1.0)),
        mixture=aluminium,
    )
    fuel_rod.nodes[meat_p] = Node(
        geometry=FiniteCylinder(center=(0.0, 0.0, 0.0), radius=0.8, length=9.0, axis=(0.0, 0.0, 1.0)),
        mixture=aluminium,
    )
    fuel_rod.exclusive[clad_p] = [(meat_p, fuel_rod.nodes[meat_p])]

    control_rod = Tree(type_key="control_rod")
    ctrl_p = PurePath("absorber")
    control_rod.nodes[ctrl_p] = Node(
        geometry=FiniteCylinder(center=(0.0, 0.0, 0.0), radius=1.0, length=11.0, axis=(0.0, 0.0, 1.0)),
        mixture=aluminium,
    )

    # 2. Define the 3x3 CartesianLattice and populate its CartesianGrid (control rod at center B2)
    lattice = CartesianLattice(
        center=(0.0, 0.0, 0.0),
        shape=(3, 3),
        dimensions=(4.0, 4.0),
        height=12.0,
        mixture=None,
    )
    contents = {
        site: (control_rod if site == "B2" else fuel_rod)
        for site in cartesian_sites(lattice.shape)
    }
    grid = CartesianGrid.from_lattice(contents=contents, lattice=lattice)

    # 3. Build the fixed ex-grid Core Tree containing a pool, an outer reflector ring, and the lattice leaf
    core_tree = Tree(type_key="demo_core")
    pool_p = PurePath("reactor_pool")
    refl_p = pool_p / "reflector"
    lat_p = pool_p / "core_lattice"

    core_tree.nodes[pool_p] = Node(geometry=Box(center=(0.0, 0.0, 0.0), dimensions=(26.0, 26.0, 18.0)))
    core_tree.nodes[refl_p] = Node(
        geometry=Annulus(center=(0.0, 0.0, 0.0), inner_radius=9.5, outer_radius=12.0, length=14.0, axis=(0.0, 0.0, 1.0)),
        mixture=aluminium,
    )
    core_tree.nodes[lat_p] = lattice
    core_tree.exclusive[pool_p] = [(refl_p, core_tree.nodes[refl_p]), (lat_p, lattice)]

    return Core(grid=grid, aliases={}, tree=core_tree)


def make_grid_example():
    """Create a standalone 3x3 CartesianGrid (no Core wrapper) with fuel rods and a center control rod."""
    

    fuel_rod = Tree(type_key="fuel_rod")
    clad_p = PurePath("cladding")
    meat_p = clad_p / "fuel_meat"
    fuel_rod.nodes[clad_p] = Node(
        geometry=FiniteCylinder(center=(0.0, 0.0, 0.0), radius=1.2, length=10.0, axis=(0.0, 0.0, 1.0)),
        mixture=aluminium,
    )
    fuel_rod.nodes[meat_p] = Node(
        geometry=FiniteCylinder(center=(0.0, 0.0, 0.0), radius=0.8, length=9.0, axis=(0.0, 0.0, 1.0)),
        mixture=aluminium,
    )
    fuel_rod.exclusive[clad_p] = [(meat_p, fuel_rod.nodes[meat_p])]

    control_rod = Tree(type_key="control_rod")
    ctrl_p = PurePath("absorber")
    control_rod.nodes[ctrl_p] = Node(
        geometry=FiniteCylinder(center=(0.0, 0.0, 0.0), radius=1.0, length=11.0, axis=(0.0, 0.0, 1.0)),
        mixture=aluminium,
    )

    lattice = CartesianLattice(
        center=(0.0, 0.0, 0.0),
        shape=(3, 3),
        dimensions=(4.0, 4.0),
        height=12.0,
        mixture=None,
    )
    contents = {
        site: (control_rod if site == "B2" else fuel_rod)
        for site in cartesian_sites(lattice.shape)
    }
    return CartesianGrid.from_lattice(contents=contents, lattice=lattice)


# Entry point when running this file directly (e.g. `py -m coremaker.GUI.test_gui`).
# Builds one of the demo objects above and hands it to `display_interface()` in app.py.
if __name__ == "__main__":
    mode = "grid"
    if mode == "mixed":
        display_interface(make_mixed_shapes_tree(), title="Mixed Shapes — 3D Viewer")
    elif mode == "overlap":
        display_interface(make_overlapping_boxes_tree(), title="Overlapping Boxes (Red Overlap)")
    elif mode == "spheres":
        display_interface(createSphere(), title="Spheres — 3D Viewer")
    elif mode == "ball_cylinder":
        display_interface(make_ball_with_cylinder_tree(), title="Ball with Cylinder — 3D Viewer")
    elif mode == "nested_spheres":
        display_interface(make_boxes_with_nested_spheres_tree(), title="Boxes with Nested Spheres — 3D Viewer")
    elif mode == "grid":
        display_interface(make_grid_example(), title="3x3 CartesianGrid — 3D Viewer")
    elif mode == "core":
        display_interface(make_core_example(), title="Core (Pool + Reflector + 3x3 Lattice) — 3D Viewer")
    else:
        display_interface(make_four_boxes_tree(), title="Four Boxes in a Box — 3D Viewer")
