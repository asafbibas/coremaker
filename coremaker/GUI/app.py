"""Main Qt + PyVista 3D desktop window with in-place interactive cutting plane."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_API", "pyside6")

from pathlib import PurePath

import numpy as np
import pyvista as pv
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

    def __init__(
        self,
        tree: Tree,
        title: str = "CoreMaker 3D Tree Viewer",
        opacity: float = 1.0,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1120, 720)

        self.tree = tree
        self.opacity = opacity
        self.world_geometries = tree_to_world_geometries(tree)
        self.meshes: dict[PurePath, pv.PolyData | None] = {
            path: geometry_to_mesh(geo) for path, geo in self.world_geometries.items()
        }
        self.feature_edges: dict[PurePath, pv.PolyData | None] = {
            path: (extract_clean_edges(mesh) if mesh is not None else None)
            for path, mesh in self.meshes.items()
        }
        self.colors: dict[PurePath, str] = {path: _NODE_COLOR for path in tree.nodes}
        self._ancestors_map = build_ancestors_map(tree)
        self._overlap_cache: dict[tuple[PurePath, PurePath], pv.PolyData | None] = {}

        self._scene_bounds = self._compute_scene_bounds()
        self._selected_paths: set[PurePath] = set(tree.nodes.keys())

        self._cut_enabled: bool = False
        self._cut_invert: bool = True
        self._slice_only: bool = False
        self._cut_normal: np.ndarray = np.array([0.0, 0.0, 1.0])
        self._cut_origin: np.ndarray = self._compute_scene_center()

        self._surface_actors: dict[PurePath, object] = {}
        self._edge_actors: dict[PurePath, object] = {}
        self._slice_actors: dict[PurePath, object] = {}
        self._overlap_actors: list[object] = []

        self._build_ui()
        self._rebuild_scene(reset_camera=True)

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

    def _compute_scene_center(self) -> np.ndarray:
        xmin, xmax, ymin, ymax, zmin, zmax = self._scene_bounds
        return np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0, (zmin + zmax) / 2.0], dtype=float)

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
        self.slice_only_checkbox = QCheckBox("2D Borders Only")
        self.btn_reset = QPushButton("Reset View")

        self.btn_xy.clicked.connect(lambda: self.set_cut_plane("xy"))
        self.btn_xz.clicked.connect(lambda: self.set_cut_plane("xz"))
        self.btn_yz.clicked.connect(lambda: self.set_cut_plane("yz"))
        self.btn_flip.clicked.connect(self.flip_cut_side)
        self.slice_only_checkbox.toggled.connect(self._on_slice_only_toggled)
        self.btn_reset.clicked.connect(lambda: self.plotter.reset_camera())

        for widget in (self.btn_xy, self.btn_xz, self.btn_yz, self.btn_flip, self.slice_only_checkbox):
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

    def _clear_mesh_actors(self) -> None:
        for actor_dict in (self._surface_actors, self._edge_actors, self._slice_actors):
            for actor in actor_dict.values():
                self.plotter.remove_actor(actor, render=False)
            actor_dict.clear()
        for actor in self._overlap_actors:
            self.plotter.remove_actor(actor, render=False)
        self._overlap_actors.clear()

    @staticmethod
    def _inflate_slightly(mesh: pv.PolyData, factor: float = 1.0015) -> pv.PolyData:
        """Inflate an overlap mesh slightly around its center to avoid coplanar Z-fighting."""
        center = np.asarray(mesh.center, dtype=float)
        copy = mesh.copy(deep=True)
        copy.points = center + (copy.points - center) * factor
        return copy

    def _rebuild_scene(self, reset_camera: bool = False) -> None:
        self._clear_mesh_actors()

        for path in self._selected_paths:
            mesh = self.meshes.get(path)
            if mesh is None or mesh.n_points == 0:
                continue

            color = self.colors[path]
            has_material = self.tree.nodes[path].mixture is not None
            if self._cut_enabled:
                if not self._slice_only:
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

                # Crisp 2D cross-section boundary right on the cutting plane
                sliced = mesh.slice(normal=self._cut_normal, origin=self._cut_origin)
                if sliced.n_points > 0:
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
                if not self._slice_only:
                    clipped_ov = disp_mesh.clip(
                        normal=self._cut_normal,
                        origin=self._cut_origin,
                        invert=self._cut_invert,
                    )
                    if clipped_ov.n_points > 0:
                        self._overlap_actors.append(
                            self.plotter.add_mesh(
                                clipped_ov,
                                color=_OVERLAP_COLOR,
                                opacity=1.0,
                                lighting=False,
                                show_edges=False,
                                render=False,
                            )
                        )
                sliced_ov = disp_mesh.slice(normal=self._cut_normal, origin=self._cut_origin)
                if sliced_ov.n_points > 0:
                    self._overlap_actors.append(
                        self.plotter.add_mesh(
                            sliced_ov,
                            color=_OVERLAP_COLOR,
                            line_width=4.0,
                            lighting=False,
                            render=False,
                        )
                    )
            else:
                self._overlap_actors.append(
                    self.plotter.add_mesh(
                        disp_mesh,
                        color=_OVERLAP_COLOR,
                        opacity=1.0,
                        lighting=False,
                        show_edges=False,
                        render=False,
                    )
                )

        if reset_camera:
            self.plotter.reset_camera()
        self.plotter.render()

    def _on_selection_change(self, selected_paths: set[PurePath]) -> None:
        self._selected_paths = selected_paths
        self._rebuild_scene(reset_camera=False)

    def _on_plane_moved(self, normal: tuple[float, float, float], origin: tuple[float, float, float]) -> None:
        norm_arr = np.asarray(normal, dtype=float)
        norm_len = np.linalg.norm(norm_arr)
        if norm_len > 0:
            self._cut_normal = norm_arr / norm_len
        self._cut_origin = np.asarray(origin, dtype=float)
        self._rebuild_scene(reset_camera=False)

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

    def _on_cut_toggled(self, enabled: bool) -> None:
        self._cut_enabled = enabled
        for widget in (self.btn_xy, self.btn_xz, self.btn_yz, self.btn_flip, self.slice_only_checkbox):
            widget.setEnabled(enabled)

        if enabled:
            self._install_plane_widget()
        else:
            self.plotter.clear_plane_widgets()
        self._rebuild_scene(reset_camera=False)

    def _on_slice_only_toggled(self, slice_only: bool) -> None:
        self._slice_only = slice_only
        self._rebuild_scene(reset_camera=False)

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

    def flip_cut_side(self) -> None:
        """Flip which side of the cutting plane is kept."""
        self._cut_invert = not self._cut_invert
        self._rebuild_scene(reset_camera=False)

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.plotter.clear_plane_widgets()
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)


def show_tree(
    tree: Tree,
    title: str = "CoreMaker 3D Tree Viewer",
    opacity: float = 1.0,
) -> TreeViewerWindow:
    """Open an interactive 3D PyVista + Qt window for a coremaker Tree."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = TreeViewerWindow(tree=tree, title=title, opacity=opacity)
    window.show()
    app.exec()
    return window
