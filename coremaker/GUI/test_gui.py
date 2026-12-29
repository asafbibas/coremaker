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

from coremaker.geometries.annulus import Annulus
from coremaker.geometries.ball import Ball
from coremaker.geometries.box import Box
from coremaker.geometries.cylinder import FiniteCylinder
from coremaker.geometries.hex import HexPrism
from coremaker.GUI.app import TreeViewerWindow, show_tree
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

    root_path = PurePath("Sphere")
    U_mixture = Mixture.by_weight_density({isotopes.U: 19.1}, 23)
    shell = ConcreteHoledGeometry(
    inclusive=Ball(center=(0.0, 0.0, 0.0), radius=15),
    internal_exclusives=[Ball(center=(0.0, 0.0, 0.0), radius=13)],
    )
    shell1 = ConcreteHoledGeometry(
        inclusive=Ball(center=(0.0, 0.0, 0.0), radius=10),
        internal_exclusives=[Ball(center=(0.0, 0.0, 0.0), radius=9)],
    )
    shell2 = ConcreteHoledGeometry(
        inclusive=Ball(center=(0.0, 0.0, 0.0), radius=6),
        internal_exclusives=[Ball(center=(0.0, 0.0, 0.0), radius=5)],)
    root_node = Node(geometry=shell,mixture=U_mixture)
    tree.nodes[root_path] = root_node
    
    box_a_path = root_path / "Sphere1"
    box_a = Node(geometry=shell1, mixture=aluminium)
    box_b_path = root_path / "Sphere2"
    box_b = Node(geometry=shell2, mixture=aluminium)
    
    
    for p, n in ((box_a_path, box_a), (box_b_path, box_b)):
        tree.nodes[p] = n
        tree.inclusive[root_path] = [(box_a_path, box_a), (box_b_path, box_b)]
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


# Entry point when running this file directly (e.g. `py -m coremaker.GUI.test_gui overlap`).
# Builds one of the demo trees above and hands it to `show_tree()` in app.py.
if __name__ == "__main__":
    mode = "overlap"
    if mode == "mixed":
        show_tree(make_mixed_shapes_tree(), title="Mixed Shapes — 3D Tree Viewer")
    elif mode == "overlap":
        show_tree(make_overlapping_boxes_tree(), title="Overlapping Boxes (Red Overlap)")
    elif mode == "spheres":
        show_tree(createSphere(), title="spheres")
    elif mode == "ball_cylinder":
        show_tree(make_ball_with_cylinder_tree(), title="Ball with Cylinder — 3D Tree Viewer")
    else:
        show_tree(make_four_boxes_tree(), title="Four Boxes in a Box — 3D Tree Viewer")
