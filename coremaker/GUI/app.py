"""Main Qt + PyVista 3D desktop window with in-place interactive cutting plane."""

from __future__ import annotations

import os
import sys

from pathlib import PurePath

import numpy as np
import pyvista as pv
import vtk
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from coremaker.GUI.meshes import extract_clean_edges, geometry_to_mesh, tree_to_world_geometries
from coremaker.GUI.node_panel import NodeSelectorPanel
from coremaker.GUI.overlaps import build_ancestors_map, compute_selected_overlaps
from coremaker.tree import Tree

# Uniform solid color for all nodes (borders distinguish individual nodes)
_NODE_COLOR = "#a8c6e0"
_BORDER_COLOR = "#111111"
_OVERLAP_COLOR = "#e53935"


class TreeViewerWindow(QMainWindow):
    """Two-pane desktop window: PyVista 3D viewport on the left, white node tree on the right."""
    # Initialize the 3D tree viewer window, build meshes/edges/overlaps, and render the scene.
    def __init__(self, tree: Tree, title: str = "CoreMaker 3D Tree Viewer", opacity: float = 1.0, parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1120, 720)

        self.tree = tree
        self.opacity = opacity
        #Transfom each node's geometry into world coordinates, then convert to PyVista meshes and extract sharp edges.
        self.world_geometries = tree_to_world_geometries(tree)
        #Create a dictionary mapping each node's path to its corresponding PyVista PolyData mesh, or None if the geometry is infinite or absent.
        self.meshes: dict[PurePath, pv.PolyData | None] = {
            path: geometry_to_mesh(geo) for path, geo in self.world_geometries.items()
        }
        #Create a dictionary mapping each node's path to its corresponding sharp edge mesh, or None if the mesh is absent.
        self.feature_edges: dict[PurePath, pv.PolyData | None] = {
            path: (extract_clean_edges(mesh) if mesh is not None else None)
            for path, mesh in self.meshes.items()
        }
        #Create a dictionary mapping each node's path to its assigned color, defaulting to a uniform color for all nodes.
        self.colors: dict[PurePath, str] = {path: _NODE_COLOR for path in tree.nodes}
        #Create a dictionary mapping each node's path to its assigned parrent paths.
        self._ancestors_map = build_ancestors_map(tree)
        #Create a cache for storing computed overlap meshes between pairs of nodes, to avoid redundant calculations.
        self._overlap_cache: dict[tuple[PurePath, PurePath], pv.PolyData | None] = {}

        #Compute the overall bounding box of the scene based on the meshes of all nodes, and store it for later use in setting up the 3D viewport.
        self._scene_bounds = self._compute_scene_bounds()
        # Start with every node selected so the full tree is visible at startup.
        self._selected_paths: set[PurePath] = set(tree.nodes.keys())

        # Cutting-plane state (disabled by default, aligned to XY at scene center).
        self._cut_enabled: bool = False
        self._cut_invert: bool = True
        self._cut_normal: np.ndarray = np.array([0.0, 0.0, 1.0])
        self._cut_origin: np.ndarray = self._compute_scene_center()

        # Track active PyVista actors so we can cleanly clear and redraw on updates.
        self._surface_actors: dict[PurePath, object] = {}
        self._edge_actors: dict[PurePath, object] = {}
        self._slice_actors: dict[PurePath, object] = {}
        self._cap_actors: dict[PurePath, object] = {}
        self._overlap_actors: list[object] = []

        # Build the two-pane Qt layout and render the initial 3D scene.
        self._build_ui()
        self._rebuild_scene(reset_camera=True)

    # Compute the overall 3D bounding box enclosing all valid node meshes.
    def _compute_scene_bounds(self) -> tuple[float, float, float, float, float, float]:
        valid = [m for m in self.meshes.values() if m is not None and m.n_points > 0]
        if not valid:
            return (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        arr = np.array([m.bounds for m in valid], dtype=float)
        return (
            float(arr[:, 0].min()),
            float(arr[:, 1].max()),
            float(arr[:, 2].min()),
            float(arr[:, 3].max()),
            float(arr[:, 4].min()),
            float(arr[:, 5].max()),
        )


    # Compute the 3D center point of the scene from its overall bounding box.
    def _compute_scene_center(self) -> np.ndarray:
        xmin, xmax, ymin, ymax, zmin, zmax = self._scene_bounds
        return np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0, (zmin + zmax) / 2.0], dtype=float)

    #Create the two-pane Qt layout: left side is a PyVista 3D viewport with a compact cutting-plane bar, right side is a collapsible node tree with checkboxes for selection.
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.setCentralWidget(splitter)

        # Left pane: single 3D viewport + compact cutting-plane bar
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        controls = QHBoxLayout()
        controls.setContentsMargins(10, 6, 10, 6)
        controls.setSpacing(8)

        self.cut_checkbox = QCheckBox("Cut Plane")
        self.cut_checkbox.toggled.connect(self._on_cut_toggled)
        controls.addWidget(self.cut_checkbox)

        self.btn_xy = QPushButton("XY")
        self.btn_xz = QPushButton("XZ")
        self.btn_yz = QPushButton("YZ")
        self.btn_flip = QPushButton("Flip Side")
        self.btn_reset = QPushButton("Reset View")

        self.btn_xy.clicked.connect(lambda: self.set_cut_plane("xy"))
        self.btn_xz.clicked.connect(lambda: self.set_cut_plane("xz"))
        self.btn_yz.clicked.connect(lambda: self.set_cut_plane("yz"))
        self.btn_flip.clicked.connect(self.flip_cut_side)
        self.btn_reset.clicked.connect(lambda: self.plotter.reset_camera())

        for widget in (self.btn_xy, self.btn_xz, self.btn_yz, self.btn_flip):
            widget.setEnabled(False)
            controls.addWidget(widget)

        controls.addStretch()
        controls.addWidget(self.btn_reset)
        left_layout.addLayout(controls)

        self.plotter = QtInteractor(left_container)
        self.plotter.set_background("#f7f9fc")
        try:
            self.plotter.enable_depth_peeling(number_of_peels=8)
        except Exception:
            pass
        self.plotter.add_axes()

        # Layer-1 overlay renderer sharing the main camera so red overlap meshes
        # always render on top, even when buried inside a solid opaque parent.
        self._overlap_renderer = vtk.vtkRenderer()
        self._overlap_renderer.SetLayer(1)
        self._overlap_renderer.SetInteractive(False)
        self._overlap_renderer.SetActiveCamera(self.plotter.camera)
        self.plotter.ren_win.SetNumberOfLayers(2)
        self.plotter.ren_win.AddRenderer(self._overlap_renderer)

        left_layout.addWidget(self.plotter.interactor)

        # Right pane: white-background collapsible node tree
        self.panel = NodeSelectorPanel(
            tree=self.tree,
            on_selection_change=self._on_selection_change,
        )

        splitter.addWidget(left_container)
        splitter.addWidget(self.panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([850, 270])

    # Remove all surface, edge, slice, cap, and overlap actors from the viewport.
    def _clear_mesh_actors(self) -> None:
        for actor_dict in (self._surface_actors, self._edge_actors, self._slice_actors, self._cap_actors):
            for actor in actor_dict.values():
                self.plotter.remove_actor(actor, render=False)
            actor_dict.clear()
        for actor in self._overlap_actors:
            self._overlap_renderer.RemoveActor(actor)
        self._overlap_actors.clear()

    # Add a solid red mesh actor to the always-on-top overlay renderer for overlaps.
    def _add_overlap_actor(
        self,
        mesh: pv.PolyData,
        line_width: float | None = None,
    ) -> vtk.vtkActor:
        """Add a solid red actor to the always-on-top Layer-1 overlay renderer."""
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.90, 0.22, 0.21)  # #e53935 solid red
        prop.SetOpacity(1.0)
        prop.SetLighting(False)
        if line_width is not None:
            prop.SetLineWidth(line_width)
        self._overlap_renderer.AddActor(actor)
        return actor

    # Triangulate 2D cut-plane slice contours so only material regions (not holes) are filled.
    @staticmethod
    def _triangulate_slice_cap(sliced: pv.PolyData) -> pv.PolyData:
        """Triangulate 2D cut-plane contours, leaving nested holes (empty interiors) unfilled."""
        triangulator = vtk.vtkContourTriangulator()
        triangulator.SetInputData(sliced)
        triangulator.Update()
        return pv.wrap(triangulator.GetOutput())

    # Slightly inflate an overlap mesh around its center to prevent Z-fighting.
    @staticmethod
    def _inflate_slightly(mesh: pv.PolyData, factor: float = 1.0015) -> pv.PolyData:
        """Inflate an overlap mesh slightly around its center to avoid coplanar Z-fighting."""
        center = np.asarray(mesh.center, dtype=float)
        copy = mesh.copy(deep=True)
        copy.points = center + (copy.points - center) * factor
        return copy

    # Clear and redraw all selected nodes, cutting-plane caps/slices, and red overlap regions.
    def _rebuild_scene(self, reset_camera: bool = False) -> None:
        """Clear and redraw only the currently selected nodes (and any red overlaps).

        - Nodes with a material (`mixture is not None`) get a solid flat color + borders.
        - Nodes without a material (`mixture is None`) render borders only.
        - When the cutting plane is active, each mesh is clipped in-place and its 2D
          cross-section is drawn directly on the plane.
        """
        self._clear_mesh_actors()

        for path in self._selected_paths:
            mesh = self.meshes.get(path)
            if mesh is None or mesh.n_points == 0:
                continue

            color = self.colors[path]
            has_material = self.tree.nodes[path].mixture is not None
            if self._cut_enabled:
                clipped = mesh.clip(
                    normal=self._cut_normal,
                    origin=self._cut_origin,
                    invert=self._cut_invert,
                )
                if clipped.n_points > 0:
                    if has_material:
                        self._surface_actors[path] = self.plotter.add_mesh(
                            clipped,
                            color=color,
                            opacity=self.opacity,
                            lighting=False,
                            show_edges=False,
                            culling="back",
                            render=False,
                        )
                    clipped_edges = extract_clean_edges(clipped)
                    if clipped_edges.n_points > 0:
                        self._edge_actors[path] = self.plotter.add_mesh(
                            clipped_edges,
                            color=_BORDER_COLOR,
                            line_width=2.0,
                            lighting=False,
                            render=False,
                        )

                # Crisp 2D cross-section boundary (and material-only fill) right on the cutting plane
                sliced = mesh.slice(normal=self._cut_normal, origin=self._cut_origin)
                if sliced.n_points > 0:
                    if has_material:
                        cap = self._triangulate_slice_cap(sliced)
                        if cap.n_points > 0 and cap.n_cells > 0:
                            self._cap_actors[path] = self.plotter.add_mesh(
                                cap,
                                color=color,
                                opacity=self.opacity,
                                lighting=False,
                                show_edges=False,
                                render=False,
                            )
                    self._slice_actors[path] = self.plotter.add_mesh(
                        sliced,
                        color=_BORDER_COLOR,
                        line_width=3.0,
                        lighting=False,
                        render=False,
                    )
            else:
                if has_material:
                    self._surface_actors[path] = self.plotter.add_mesh(
                        mesh,
                        color=color,
                        opacity=self.opacity,
                        lighting=False,
                        show_edges=False,
                        render=False,
                    )
                edges = self.feature_edges.get(path)
                if edges is not None and edges.n_points > 0:
                    self._edge_actors[path] = self.plotter.add_mesh(
                        edges,
                        color=_BORDER_COLOR,
                        line_width=2.0,
                        lighting=False,
                        render=False,
                    )

        # Highlight material-aware overlaps among currently selected nodes in solid red
        overlap_meshes = compute_selected_overlaps(
            tree=self.tree,
            selected_paths=self._selected_paths,
            meshes=self.meshes,
            world_geometries=self.world_geometries,
            ancestors_map=self._ancestors_map,
            cache=self._overlap_cache,
        )
        for ov_mesh in overlap_meshes:
            disp_mesh = self._inflate_slightly(ov_mesh)
            if self._cut_enabled:
                # Use clip_closed_surface so the cut cross-section face itself is
                # capped solid red instead of leaving a hollow open shell.
                cap_normal = -self._cut_normal if self._cut_invert else self._cut_normal
                try:
                    clipped_ov = disp_mesh.clip_closed_surface(
                        normal=cap_normal,
                        origin=self._cut_origin,
                    )
                except Exception:
                    clipped_ov = disp_mesh.clip(
                        normal=self._cut_normal,
                        origin=self._cut_origin,
                        invert=self._cut_invert,
                    )
                if clipped_ov.n_points > 0:
                    self._overlap_actors.append(self._add_overlap_actor(clipped_ov))
                sliced_ov = disp_mesh.slice(normal=self._cut_normal, origin=self._cut_origin)
                if sliced_ov.n_points > 0:
                    self._overlap_actors.append(self._add_overlap_actor(sliced_ov, line_width=4.0))
            else:
                self._overlap_actors.append(self._add_overlap_actor(disp_mesh))

        if reset_camera:
            self.plotter.reset_camera()
        self.plotter.render()

    # Update the selected node set and redraw the scene when a tree checkbox changes.
    def _on_selection_change(self, selected_paths: set[PurePath]) -> None:
        """Called by NodeSelectorPanel whenever any node checkbox is toggled."""
        self._selected_paths = selected_paths
        self._rebuild_scene(reset_camera=False)

    # Update the cutting-plane normal/origin and redraw as the user drags the 3D plane widget.
    def _on_plane_moved(self, normal: tuple[float, float, float], origin: tuple[float, float, float]) -> None:
        """Called continuously by PyVista's 3D plane widget as the user drags or tilts it."""
        norm_arr = np.asarray(normal, dtype=float)
        norm_len = np.linalg.norm(norm_arr)
        if norm_len > 0:
            self._cut_normal = norm_arr / norm_len
        self._cut_origin = np.asarray(origin, dtype=float)
        self._rebuild_scene(reset_camera=False)

    
    # Create and attach the interactive 3D cutting-plane widget to the viewport.
    def _install_plane_widget(self) -> None:
        self.plotter.clear_plane_widgets()
        self.plotter.add_plane_widget(
            callback=self._on_plane_moved,
            normal=tuple(float(v) for v in self._cut_normal),
            origin=tuple(float(v) for v in self._cut_origin),
            bounds=self._scene_bounds,
            factor=1.15,
            implicit=True,
            color="#444444",
        )

    # Enable or disable the cutting plane and its axis/flip controls.
    def _on_cut_toggled(self, enabled: bool) -> None:
        self._cut_enabled = enabled
        for widget in (self.btn_xy, self.btn_xz, self.btn_yz, self.btn_flip):
            widget.setEnabled(enabled)
        if enabled:
            self._install_plane_widget()
        else:
            self.plotter.clear_plane_widgets()
        self._rebuild_scene(reset_camera=False)

    # Align the cutting plane to 'xy', 'xz', 'yz', or a custom normal vector and optional origin.
    def set_cut_plane(
        self,
        plane: str | tuple[float, float, float] = "xy",
        origin: tuple[float, float, float] | None = None,
    ) -> None:
        """Align the cutting plane to 'xy', 'xz', 'yz', or a custom normal vector."""
        if isinstance(plane, str):
            normals = {
                "xy": (0.0, 0.0, 1.0),
                "xz": (0.0, 1.0, 0.0),
                "yz": (1.0, 0.0, 0.0),
            }
            normal_vec = normals[plane.lower()]
        else:
            normal_vec = plane

        self._cut_normal = np.asarray(normal_vec, dtype=float)
        self._cut_normal = self._cut_normal / np.linalg.norm(self._cut_normal)
        if origin is not None:
            self._cut_origin = np.asarray(origin, dtype=float)

        if not self._cut_enabled:
            self.cut_checkbox.setChecked(True)
        else:
            self._install_plane_widget()
            self._rebuild_scene(reset_camera=False)

    # Reverse which side of the cutting plane is kept visible.
    def flip_cut_side(self) -> None:
        """Flip which side of the cutting plane is kept."""
        self._cut_invert = not self._cut_invert
        self._rebuild_scene(reset_camera=False)

    # Clean up the PyVista plotter and plane widgets when the window closes.
    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.plotter.clear_plane_widgets()
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)


#Creates a new QApplication, then opens a TreeViewerWindow for the given Tree and runs the application.
def show_tree(tree: Tree, title: str = "CoreMaker 3D Tree Viewer", opacity: float = 1.0,
) -> TreeViewerWindow:
    app = QApplication.instance() or QApplication(sys.argv)
    window = TreeViewerWindow(tree=tree, title=title, opacity=opacity)
    window.show()
    app.exec()
    return window
