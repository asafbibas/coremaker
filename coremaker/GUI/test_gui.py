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

import numpy as np
from PySide6.QtWidgets import QApplication

from coremaker.geometries.annulus import Annulus
from coremaker.geometries.ball import Ball
from coremaker.geometries.box import Box
from coremaker.geometries.cylinder import FiniteCylinder
from coremaker.geometries.hex import HexPrism
from coremaker.GUI.app import TreeViewerWindow, show_tree
from coremaker.GUI.meshes import extract_clean_edges, geometry_to_mesh, tree_to_meshes
from coremaker.materials.aluminium import aluminium
from coremaker.transform import Transform
from coremaker.tree import Node, Tree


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


def test_four_boxes_meshes_and_parallel_plane_borders():
    """Verify the 4 inner boxes fill the big box and produce exact 2D borders on z=0."""
    tree = make_four_boxes_tree()
    meshes = tree_to_meshes(tree)

    assert len(meshes) == 5
    big_mesh = meshes[PurePath("big_box")]
    assert big_mesh is not None
    assert np.allclose(big_mesh.bounds, [-5.0, 5.0, -5.0, 5.0, -5.0, 5.0])

    # Feature edges of a box should have 12 sharp boundary lines (no face diagonals)
    big_edges = extract_clean_edges(big_mesh)
    assert big_edges.n_points == 8
    assert big_edges.n_cells == 12

    expected_quadrants = {
        PurePath("big_box/bottom_left"): (-5.0, 0.0, -5.0, 0.0),
        PurePath("big_box/bottom_right"): (0.0, 5.0, -5.0, 0.0),
        PurePath("big_box/top_left"): (-5.0, 0.0, 0.0, 5.0),
        PurePath("big_box/top_right"): (0.0, 5.0, 0.0, 5.0),
    }
    for path, (xmin, xmax, ymin, ymax) in expected_quadrants.items():
        mesh = meshes[path]
        assert mesh is not None
        assert np.allclose(mesh.bounds, [xmin, xmax, ymin, ymax, -5.0, 5.0])

        # Slice with XY plane parallel to big_box at z = 0
        sliced = mesh.slice(normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.0))
        assert sliced.n_points > 0
        assert np.allclose(sliced.points[:, 2], 0.0)
        assert np.allclose(sliced.bounds[:4], [xmin, xmax, ymin, ymax])


def test_sparse_transform_box_and_mixed_shapes():
    """Verify rotated sparse-transform Box and all non-box shapes build valid closed meshes."""
    tf = Transform.from_rotvec(translation=(1.0, 2.0, 3.0), rotation=(0.0, 0.0, np.pi / 4), sparse=True)
    rotated_box = Box(center=(0.0, 0.0, 0.0), dimensions=(4.0, 2.0, 6.0), transform=tf)
    rot_mesh = geometry_to_mesh(rotated_box)
    assert rot_mesh is not None and rot_mesh.n_points > 0

    mixed_meshes = tree_to_meshes(make_mixed_shapes_tree())
    assert len(mixed_meshes) == 5
    for path, mesh in mixed_meshes.items():
        assert mesh is not None and mesh.n_points > 0, f"Empty mesh for {path}"
        sliced = mesh.slice(normal=(0.0, 0.0, 1.0), origin=(0.0, 0.0, 0.0))
        assert sliced.n_points > 0, f"Empty XY slice for {path}"


def test_gui_selection_cascading_and_cut_plane():
    """Verify startup state, parent->children toggle, expand/collapse, and in-place cut plane."""
    app = QApplication.instance() or QApplication([])
    tree = make_four_boxes_tree()
    win = TreeViewerWindow(tree)
    try:
        big_path = PurePath("big_box")
        bl_path = PurePath("big_box/bottom_left")

        # 1. All 5 nodes are selected at startup; only the 4 material-bearing children have surface fills
        assert len(win.panel.get_selected_paths()) == 5
        assert len(win._surface_actors) == 4
        assert len(win._edge_actors) == 5

        # 2. Unselecting parent recursively unselects and hides all 4 children
        win.panel.set_node_selected(big_path, False)
        assert win.panel.get_selected_paths() == set()
        assert len(win._surface_actors) == 0
        assert len(win._edge_actors) == 0

        # 3. Re-selecting parent recursively selects and shows all 5 nodes
        win.panel.set_node_selected(big_path, True)
        assert len(win.panel.get_selected_paths()) == 5
        assert len(win._surface_actors) == 4
        assert len(win._edge_actors) == 5

        # 4. Unselecting a single child hides only that child
        win.panel.set_node_selected(bl_path, False)
        assert bl_path not in win.panel.get_selected_paths()
        assert bl_path not in win._surface_actors
        assert len(win._surface_actors) == 3

        # 5. Collapse / expand arrow state works on parent node
        assert win.panel.is_node_expanded(big_path) is True
        win.panel.set_node_expanded(big_path, False)
        assert win.panel.is_node_expanded(big_path) is False
        win.panel.set_node_expanded(big_path, True)
        assert win.panel.is_node_expanded(big_path) is True

        # 6. Parallel XY cut plane clips 3D meshes in-place and draws 2D borders on the plane
        win.panel.select_all()
        win.set_cut_plane("xy", origin=(0.0, 0.0, 0.0))
        assert win._cut_enabled is True
        assert len(win._surface_actors) == 4
        assert len(win._slice_actors) == 5
        # Touching quadrant boxes + material-less parent must produce 0 red overlaps
        assert len(win._overlap_actors) == 0
    finally:
        win.close()
        app.processEvents()


def test_material_aware_red_overlaps():
    """Verify red overlap highlighting for overlapping siblings and parent-with-material."""
    app = QApplication.instance() or QApplication([])
    tree = make_overlapping_boxes_tree()
    win = TreeViewerWindow(tree)
    try:
        # box_a and box_b overlap -> 1 red overlap actor
        assert len(win._overlap_actors) == 1

        # Unselecting box_b removes the red overlap immediately
        win.panel.set_node_selected(PurePath("scene/box_b"), False)
        assert len(win._overlap_actors) == 0

        # Re-selecting box_b restores the red overlap
        win.panel.set_node_selected(PurePath("scene/box_b"), True)
        assert len(win._overlap_actors) == 1
    finally:
        win.close()
        app.processEvents()


# Entry point when running this file directly (e.g. `py -m coremaker.GUI.test_gui overlap`).
# Builds one of the demo trees above and hands it to `show_tree()` in app.py.
if __name__ == "__main__":
    mode = "cut"
    if mode == "mixed":
        show_tree(make_mixed_shapes_tree(), title="Mixed Shapes — 3D Tree Viewer")
    elif mode == "overlap":
        show_tree(make_overlapping_boxes_tree(), title="Overlapping Boxes (Red Overlap)")
    elif mode == "cut":
        qapp = QApplication.instance() or QApplication(sys.argv)
        viewer = TreeViewerWindow(make_four_boxes_tree(), title="Four Boxes in a Box (XY Cut Plane)")
        viewer.set_cut_plane("xy", origin=(0.0, 0.0, 0.0))
        viewer.show()
        qapp.exec()
    else:
        show_tree(make_four_boxes_tree(), title="Four Boxes in a Box — 3D Tree Viewer")
