"""Main Qt + PyVista 3D desktop window with axis-locked 2D cutting planes and overlap tools."""

from __future__ import annotations

import re
import sys
from pathlib import PurePath

import numpy as np
import pyvista as pv
import vtk
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from coremaker.geometries.infinite import infiniteGeometry
from coremaker.GUI.meshes import extract_clean_edges, geometry_to_mesh, tree_to_world_geometries
from coremaker.GUI.node_panel import NodeSelectorPanel
from coremaker.GUI.overlaps import analyze_selected_overlaps, build_ancestors_map
from coremaker.protocols.core import Core as CoreProtocol
from coremaker.protocols.grid import Grid
from coremaker.transform import Transform
from coremaker.tree import ChildType, Node, Tree

# Uniform solid color for all nodes (borders distinguish individual nodes)
_NODE_COLOR = "#a8c6e0"
_HIGHLIGHT_COLOR = "#ff9800"
_BORDER_COLOR = "#111111"
_OVERLAP_COLOR = "#e53935"


def _attach_grid_sites_to_tree(
    display_tree: Tree,
    grid: Grid,
    lat_paths: dict[object, PurePath],
    initially_collapsed: set[PurePath],
    hide_relation_paths: set[PurePath],
) -> None:
    """Attach a Grid's populated sites under their corresponding lattice nodes in `display_tree`."""
    grouped: dict[tuple[object, str], list[tuple[str, Tree, tuple[int, ...]]]] = {}
    for site, rod in grid.items():
        lat, indices = grid.site_index(site)
        type_name = getattr(rod, "type_key", None) or "element"
        grouped.setdefault((lat, type_name), []).append((str(site), rod, indices))

    for (lat, type_name), entries in grouped.items():
        lat_path = lat_paths[lat]
        display_tree.exclusive.setdefault(lat_path, [])
        group_label = f"{type_name} ({len(entries)})"
        group_path = lat_path / group_label
        group_node = Node(geometry=infiniteGeometry, mixture=None)
        display_tree.nodes[group_path] = group_node
        display_tree.exclusive[lat_path].append((group_path, group_node))
        display_tree.exclusive[group_path] = []
        initially_collapsed.add(group_path)
        hide_relation_paths.add(group_path)

        for site_name, rod, indices in entries:
            site_tf = Transform(lat.center(indices))
            site_path = group_path / site_name
            site_node = Node(geometry=infiniteGeometry, transform=site_tf, mixture=None)
            display_tree.nodes[site_path] = site_node
            display_tree.exclusive[group_path].append((site_path, site_node))
            initially_collapsed.add(site_path)
            hide_relation_paths.add(site_path)
            if isinstance(rod, Tree):
                for rod_root, _ in rod.roots():
                    hide_relation_paths.add(site_path / rod_root)
                display_tree.graft(rod, site_path, ChildType.exclusive)


def grid_to_display_tree(grid: Grid) -> tuple[Tree, set[PurePath], set[PurePath]]:
    """Convert any coremaker `Grid` (e.g. CartesianGrid, HexagonalGrid) into a display `Tree`.

    Sites are grouped under their lattice by rod `type_key` (falling back to `'element'`),
    and group nodes are returned in `initially_collapsed` so large lattices start compact.
    Returns `(display_tree, initially_collapsed, hide_relation_paths)` where `hide_relation_paths`
    hides relationship labels on lattice/group/site/rod-root nodes so only children inside a
    `Tree` show inclusive/exclusive/externally exclusive labels.
    """
    display_tree = Tree(type_key=type(grid).__name__)
    initially_collapsed: set[PurePath] = set()
    hide_relation_paths: set[PurePath] = set()

    lattices = list(grid.lattices)
    lat_paths: dict[object, PurePath] = {}
    for idx, lat in enumerate(lattices):
        shape_str = "x".join(str(s) for s in getattr(lat, "shape", ()))
        base_name = f"lattice_{shape_str}" if shape_str else f"lattice_{idx}"
        lat_path = PurePath(base_name if len(lattices) == 1 else f"{base_name}_{idx}")
        lat_paths[lat] = lat_path
        hide_relation_paths.add(lat_path)
        display_tree.nodes[lat_path] = Node(geometry=lat.geometry, transform=lat.transform, mixture=None)
        display_tree.exclusive[lat_path] = []

    _attach_grid_sites_to_tree(display_tree, grid, lat_paths, initially_collapsed, hide_relation_paths)
    return display_tree, initially_collapsed, hide_relation_paths


def core_to_display_tree(core: CoreProtocol) -> tuple[Tree, set[PurePath], set[PurePath]]:
    """Convert a coremaker `Core` (fixed ex-grid `Tree` + movable `Grid`) into a display `Tree`."""
    src_tree = core.tree
    display_tree = Tree(type_key=src_tree.type_key or "Core")
    display_tree.nodes = dict(src_tree.nodes)
    display_tree.inclusive = {p: list(v) for p, v in src_tree.inclusive.items()}
    display_tree.exclusive = {p: list(v) for p, v in src_tree.exclusive.items()}
    display_tree.external_exclusive = {p: list(v) for p, v in src_tree.external_exclusive.items()}

    initially_collapsed: set[PurePath] = set()
    hide_relation_paths: set[PurePath] = set()
    lat_paths: dict[object, PurePath] = {}

    for lat in core.grid.lattices:
        lat_path = src_tree.lookup(lat)
        lat_paths[lat] = lat_path
        # Render lattice container as wireframe so rods inside remain clearly visible
        display_tree.nodes[lat_path] = Node(geometry=lat.geometry, transform=lat.transform, mixture=None)

    _attach_grid_sites_to_tree(display_tree, core.grid, lat_paths, initially_collapsed, hide_relation_paths)
    return display_tree, initially_collapsed, hide_relation_paths

# Strict axis-aligned plane definitions:
# plane_key -> (axis_index, intercept_axis_name, default_camera_outward_normal)
# Note: PyVista's `view_xz(negative=False)` places the camera on -Y looking toward +Y,
# whereas `view_xy` is on +Z and `view_yz` is on +X. Using the camera-outward normal
# guarantees that the camera-facing half is clipped away so the 2D slice is directly visible.
_PLANE_SPECS: dict[str, tuple[int, str, tuple[float, float, float]]] = {
    "xy": (2, "z", (0.0, 0.0, 1.0)),
    "yz": (0, "x", (1.0, 0.0, 0.0)),
    "xz": (1, "y", (0.0, -1.0, 0.0)),
}

_INTERCEPT_RE = re.compile(r"^\s*(?:([xyzXYZ])\s*=\s*)?([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$")


class TreeViewerWindow(QMainWindow):
    """Two-pane desktop window: PyVista 3D viewport on the left, white node tree on the right."""

    def __init__(
        self,
        tree: Tree | Grid | CoreProtocol,
        title: str = "CoreMaker 3D Tree Viewer",
        opacity: float = 1.0,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1160, 720)

        if isinstance(tree, CoreProtocol):
            tree, initially_collapsed, hide_relation_paths = core_to_display_tree(tree)
        elif isinstance(tree, Grid):
            tree, initially_collapsed, hide_relation_paths = grid_to_display_tree(tree)
        else:
            initially_collapsed = set()
            hide_relation_paths = set()

        self.tree = tree
        self._initially_collapsed = initially_collapsed
        self._hide_relation_paths = hide_relation_paths
        self.opacity = opacity

        # Transform each node's geometry into world coordinates, then convert to PyVista meshes and sharp edges.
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
        self._overlap_group_cache: dict[tuple[PurePath, ...], pv.PolyData | None] = {}

        # Cached overlap results for the active node selection so scroll slicing stays fast.
        self._cached_selection_key: frozenset[PurePath] | None = None
        self._cached_overlap_meshes: list[pv.PolyData] = []
        self._overlap_warnings: list[str] = []

        self._selected_paths: set[PurePath] = set(tree.nodes.keys())
        self._scene_bounds = self._compute_scene_bounds()

        # Axis-restricted cutting-plane & 2D camera lock state
        self._cut_enabled: bool = False
        self._cut_plane: str = "xy"
        self._cut_view_sign: int = 1
        self._cut_origin: np.ndarray = self._compute_scene_center()
        self._cut_normal: np.ndarray = self._compute_effective_normal()
        self._camera_locked: bool = False

        # Overlap rendering hierarchy state: False = normal depth testing, True = drawn on top (Layer 1)
        self._overlaps_on_top: bool = False

        # Right-click camera panning state and left-click 3D picking state
        self._is_right_panning: bool = False
        self._pan_last_pos: QPointF | None = None
        self._left_press_pos: QPointF | None = None
        self._select_from_view: bool = False
        self._highlighted_path: PurePath | None = None
        self._actor_to_path: dict[object, PurePath] = {}

        # Warning box collapse state
        self._warnings_collapsed: bool = False

        # Track active actors so we can cleanly clear and redraw on updates.
        self._surface_actors: dict[PurePath, object] = {}
        self._edge_actors: dict[PurePath, object] = {}
        self._slice_actors: dict[PurePath, object] = {}
        self._cap_actors: dict[PurePath, object] = {}
        self._overlap_actors_overlay: list[vtk.vtkActor] = []
        self._overlap_actors_main: list[vtk.vtkActor] = []

        self._build_ui()
        self._sync_intercept_ui()
        self._rebuild_scene(reset_camera=True)

    # Compute the 3D bounding box enclosing all currently selected valid node meshes.
    def _compute_scene_bounds(self) -> tuple[float, float, float, float, float, float]:
        valid = [
            m
            for path in self._selected_paths
            if (m := self.meshes.get(path)) is not None and m.n_points > 0
        ]
        if not valid:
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

    # Compute the 3D center point of the currently selected nodes from their bounding box.
    def _compute_scene_center(self) -> np.ndarray:
        xmin, xmax, ymin, ymax, zmin, zmax = self._scene_bounds
        return np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0, (zmin + zmax) / 2.0], dtype=float)

    # Compute the diagonal length of the scene bounding box.
    def _scene_diagonal(self) -> float:
        xmin, xmax, ymin, ymax, zmin, zmax = self._scene_bounds
        diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
        return max(diag, 1e-3)

    # Compute the outward normal vector of the active axis-aligned cutting plane (pointing toward the camera).
    def _compute_effective_normal(self) -> np.ndarray:
        axis_idx, _, _ = _PLANE_SPECS[self._cut_plane]
        vec = np.zeros(3, dtype=float)
        vec[axis_idx] = float(self._cut_view_sign)
        return vec

    # Build the two-pane Qt layout: 3D viewport + toolbar + bottom-right warning box on left, node tree on right.
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.setCentralWidget(splitter)

        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)

        controls = QHBoxLayout()
        controls.setContentsMargins(10, 6, 10, 6)
        controls.setSpacing(8)

        self.btn_xy = QPushButton("XY")
        self.btn_yz = QPushButton("YZ")
        self.btn_xz = QPushButton("XZ")
        self._plane_buttons: dict[str, QPushButton] = {
            "xy": self.btn_xy,
            "yz": self.btn_yz,
            "xz": self.btn_xz,
        }
        for key, btn in self._plane_buttons.items():
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_plane_button_clicked(k))
            controls.addWidget(btn)

        # Dynamic intercept label + text box directly next to the XY / YZ / XZ buttons.
        # Disabled (semi-transparent) with 'n =' until a plane is clicked.
        self.intercept_label = QLabel("n =")
        self.intercept_label.setStyleSheet("font-weight: bold;")
        self.intercept_label.setEnabled(False)
        controls.addWidget(self.intercept_label)

        self.intercept_input = QLineEdit()
        self.intercept_input.setFixedWidth(85)
        self.intercept_input.setPlaceholderText("0.0")
        self.intercept_input.setToolTip("Enter plane intercept (e.g. 5 or z=5) and press Enter")
        self.intercept_input.setEnabled(False)
        self.intercept_input.returnPressed.connect(self._on_intercept_submitted)
        self.intercept_input.editingFinished.connect(self._on_intercept_submitted)
        controls.addWidget(self.intercept_input)

        self.btn_overlaps_on_top = QPushButton("Overlaps on Top")
        self.btn_overlaps_on_top.setCheckable(True)
        self.btn_overlaps_on_top.setChecked(False)
        self.btn_overlaps_on_top.toggled.connect(self.set_overlaps_on_top)
        controls.addWidget(self.btn_overlaps_on_top)

        controls.addStretch()

        self.btn_reset = QPushButton("Reset View")
        self.btn_reset.clicked.connect(self.reset_view)
        controls.addWidget(self.btn_reset)

        left_layout.addLayout(controls)

        # 3D viewport container with bottom-right anchored overlap warning box
        viewport_container = QWidget(left_container)
        viewport_grid = QGridLayout(viewport_container)
        viewport_grid.setContentsMargins(0, 0, 0, 0)
        viewport_grid.setSpacing(0)

        self.plotter = QtInteractor(viewport_container)
        self.plotter.set_background("#f7f9fc")
        try:
            self.plotter.enable_depth_peeling(number_of_peels=8)
        except Exception:
            pass
        self.plotter.add_axes()

        # Install event filter on the viewport widget for 2D lock, scroll-slicing, and right-click panning
        self.plotter.interactor.installEventFilter(self)

        # Layer-1 overlay renderer sharing the main camera for "Overlaps on Top" mode
        self._overlap_renderer = vtk.vtkRenderer()
        self._overlap_renderer.SetLayer(1)
        self._overlap_renderer.SetInteractive(False)
        self._overlap_renderer.SetActiveCamera(self.plotter.camera)
        self.plotter.ren_win.SetNumberOfLayers(2)
        self.plotter.ren_win.AddRenderer(self._overlap_renderer)

        viewport_grid.addWidget(self.plotter.interactor, 0, 0)

        # Bottom-right overlap warning box (inside 3D viewport pane, immediately left of node tree)
        self.warning_box = self._build_warning_box(viewport_container)
        overlay_margin = QWidget(viewport_container)
        overlay_margin.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        margin_layout = QVBoxLayout(overlay_margin)
        margin_layout.setContentsMargins(10, 10, 10, 10)
        margin_layout.setSpacing(0)
        margin_layout.addWidget(self.warning_box)
        self._warning_wrapper = overlay_margin
        viewport_grid.addWidget(
            self._warning_wrapper,
            0,
            0,
            Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
        )
        self._warning_wrapper.setVisible(False)

        left_layout.addWidget(viewport_container, stretch=1)

        # Right pane: white-background collapsible node tree with relationship labels & filter
        self.panel = NodeSelectorPanel(
            tree=self.tree,
            on_selection_change=self._on_selection_change,
            initially_collapsed=self._initially_collapsed,
            hide_relation_paths=self._hide_relation_paths,
        )
        self.btn_select_from_view = self.panel.btn_select_from_view
        self.btn_select_from_view.toggled.connect(self.set_select_from_view)

        splitter.addWidget(left_container)
        splitter.addWidget(self.panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([860, 300])

        self._update_toolbar_styles()

    # Build the compact collapsible warning card anchored at the bottom-right of the 3D viewport pane.
    def _build_warning_box(self, parent: QWidget) -> QFrame:
        card = QFrame(parent)
        card.setObjectName("overlapWarningBox")
        card.setFixedWidth(360)
        card.setStyleSheet(
            "QFrame#overlapWarningBox {"
            "  background-color: #fff8f6;"
            "  border: 1px solid #e57373;"
            "  border-radius: 6px;"
            "}"
        )

        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(8, 6, 8, 6)
        vbox.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self.warning_title_label = QLabel("Overlap Warnings (0)")
        self.warning_title_label.setStyleSheet(
            "font-weight: bold; font-size: 12px; color: #b71c1c; background: transparent; border: none;"
        )
        header.addWidget(self.warning_title_label)
        header.addStretch()

        self.btn_toggle_warnings = QPushButton("▾")
        self.btn_toggle_warnings.setFixedSize(22, 20)
        self.btn_toggle_warnings.setToolTip("Collapse / expand overlap warnings")
        self.btn_toggle_warnings.setStyleSheet(
            "QPushButton { background: #ffebee; color: #b71c1c; border: 1px solid #ef9a9a; "
            "border-radius: 3px; font-weight: bold; padding: 0px; }"
            "QPushButton:hover { background: #ffcdd2; }"
        )
        self.btn_toggle_warnings.clicked.connect(self._toggle_warnings_collapsed)
        header.addWidget(self.btn_toggle_warnings)
        vbox.addLayout(header)

        self.warning_list_widget = QListWidget(card)
        self.warning_list_widget.setWordWrap(True)
        self.warning_list_widget.setMaximumHeight(125)
        self.warning_list_widget.setStyleSheet(
            "QListWidget {"
            "  background: #ffffff;"
            "  color: #7f1d1d;"
            "  border: 1px solid #f5c2c7;"
            "  border-radius: 4px;"
            "  font-size: 11px;"
            "  padding: 2px;"
            "}"
            "QListWidget::item { padding: 3px 4px; }"
        )
        vbox.addWidget(self.warning_list_widget)
        return card

    # Collapse or expand the list area of the bottom-right overlap warning box.
    def _toggle_warnings_collapsed(self) -> None:
        self._warnings_collapsed = not self._warnings_collapsed
        self.warning_list_widget.setVisible(not self._warnings_collapsed)
        self.btn_toggle_warnings.setText("▸" if self._warnings_collapsed else "▾")

    # Refresh the bottom-right overlap warning widget from `self._overlap_warnings`.
    def _update_warning_box(self) -> None:
        self.warning_list_widget.clear()
        count = len(self._overlap_warnings)
        if count == 0:
            self._warning_wrapper.setVisible(False)
            return

        self.warning_title_label.setText(f"⚠ Overlap Warnings ({count})")
        for msg in self._overlap_warnings:
            self.warning_list_widget.addItem(msg)
        self.warning_list_widget.setVisible(not self._warnings_collapsed)
        self._warning_wrapper.setVisible(True)
        self._warning_wrapper.raise_()

    # Return the list of active overlap warning messages currently shown in the GUI.
    def get_overlap_warnings(self) -> list[str]:
        """Return the current overlap warning strings displayed in the bottom-right warning box."""
        return list(self._overlap_warnings)

    # Update button checked states and visual highlights for active plane and Overlaps on Top.
    def _update_toolbar_styles(self) -> None:
        active_style = (
            "QPushButton { background-color: #1976d2; color: white; font-weight: bold; "
            "border: 1px solid #1565c0; border-radius: 3px; padding: 3px 8px; }"
        )
        inactive_style = ""
        for key, btn in self._plane_buttons.items():
            is_active = self._cut_enabled and (self._cut_plane == key)
            btn.blockSignals(True)
            btn.setChecked(is_active)
            btn.blockSignals(False)
            btn.setStyleSheet(active_style if is_active else inactive_style)

        overlap_active_style = (
            "QPushButton { background-color: #ff6b6b; color: white; font-weight: bold; "
            "border: 1px solid #ef5350; border-radius: 3px; padding: 3px 8px; }"
        )
        self.btn_overlaps_on_top.setStyleSheet(
            overlap_active_style if self._overlaps_on_top else inactive_style
        )

    # Synchronize the dynamic intercept axis label ('n =' when inactive, or 'z =', 'x =', 'y =') and text box.
    def _sync_intercept_ui(self) -> None:
        self.intercept_label.setEnabled(self._cut_enabled)
        self.intercept_input.setEnabled(self._cut_enabled)
        if not self._cut_enabled:
            self.intercept_label.setText("n =")
            self.intercept_input.blockSignals(True)
            self.intercept_input.clear()
            self.intercept_input.blockSignals(False)
            return

        axis_idx, axis_name, _ = _PLANE_SPECS[self._cut_plane]
        self.intercept_label.setText(f"{axis_name} =")
        val = float(self._cut_origin[axis_idx])
        if abs(val) < 1e-12:
            val = 0.0
        self.intercept_input.blockSignals(True)
        self.intercept_input.setText(f"{val:.4g}")
        self.intercept_input.blockSignals(False)

    # Parse user input from the intercept text box (accepting '5' or 'z = 5') and jump the plane.
    def _on_intercept_submitted(self) -> None:
        raw = self.intercept_input.text()
        match = _INTERCEPT_RE.match(raw)
        if not match:
            self._sync_intercept_ui()
            return

        axis_prefix, num_str = match.group(1), match.group(2)
        try:
            value = float(num_str)
        except ValueError:
            self._sync_intercept_ui()
            return

        # If the user explicitly typed an axis prefix (e.g. 'z=5'), honor the matching plane if needed
        if axis_prefix is not None:
            axis_to_plane = {"z": "xy", "x": "yz", "y": "xz"}
            target_plane = axis_to_plane[axis_prefix.lower()]
            if target_plane != self._cut_plane or not self._cut_enabled:
                self.set_cut_plane(target_plane, intercept=value)
                return

        self.set_cut_intercept(value)

    # Explicitly move the active cutting plane to a specific coordinate intercept along its normal axis.
    def set_cut_intercept(self, value: float) -> None:
        """Move the active cutting plane to `value` along its normal axis."""
        if not self._cut_enabled:
            self.set_cut_plane(self._cut_plane, intercept=value)
            return

        axis_idx, _, _ = _PLANE_SPECS[self._cut_plane]
        current = float(self._cut_origin[axis_idx])
        self._cut_origin[axis_idx] = float(value)
        self._sync_intercept_ui()

        if not np.isclose(current, float(value), atol=1e-12):
            self._rebuild_scene(reset_camera=False)

    # Align the camera straight along the active plane normal and lock into 2D parallel projection.
    def _align_and_lock_camera(self) -> None:
        self._camera_locked = True
        view_fn = getattr(self.plotter, f"view_{self._cut_plane}")
        # PyVista's view_xz(negative=False) looks from -Y, whereas view_xy/view_yz look from +Z/+X
        negative = (self._cut_view_sign > 0) if self._cut_plane == "xz" else (self._cut_view_sign < 0)
        view_fn(negative=negative)
        self.plotter.enable_parallel_projection()
        self.plotter.reset_camera(bounds=self._scene_bounds)
        self.plotter.camera_set = True
        self.plotter.render()

    # Unlock the camera, exit cut-plane mode, and restore normal 3D perspective centered on selected nodes.
    def reset_view(self) -> None:
        """Unlock the camera, exit cut-plane mode, and snap to the default 3D view of selected nodes."""
        was_cut = self._cut_enabled
        self._cut_enabled = False
        self._camera_locked = False
        self._is_right_panning = False
        self._pan_last_pos = None
        self._scene_bounds = self._compute_scene_bounds()
        self._cut_origin = self._compute_scene_center()
        self._update_toolbar_styles()
        self._sync_intercept_ui()
        if was_cut:
            self._rebuild_scene(reset_camera=False)
        self.plotter.disable_parallel_projection()
        self.plotter.view_isometric()
        self.plotter.reset_camera(bounds=self._scene_bounds)
        self.plotter.camera_set = True
        self.plotter.render()

    # Toggle whether clicking a mesh in the 3D viewport selects/highlights it in the Nodes tree.
    def set_select_from_view(self, enabled: bool) -> None:
        """Enable or disable 3D click-to-select highlighting."""
        self._select_from_view = bool(enabled)
        if self.btn_select_from_view.isChecked() != self._select_from_view:
            self.btn_select_from_view.blockSignals(True)
            self.btn_select_from_view.setChecked(self._select_from_view)
            self.btn_select_from_view.blockSignals(False)
        self._update_toolbar_styles()
        if not self._select_from_view and self._highlighted_path is not None:
            self.set_highlighted_node(None)

    # Toggle whether red overlap meshes render on top of everything (Layer 1) or with normal depth testing (Layer 0).
    def set_overlaps_on_top(self, enabled: bool) -> None:
        """Set whether overlap meshes render on top of all geometry or obey normal depth occlusion."""
        self._overlaps_on_top = bool(enabled)
        if self.btn_overlaps_on_top.isChecked() != self._overlaps_on_top:
            self.btn_overlaps_on_top.blockSignals(True)
            self.btn_overlaps_on_top.setChecked(self._overlaps_on_top)
            self.btn_overlaps_on_top.blockSignals(False)
        self._update_toolbar_styles()
        self._rebuild_scene(reset_camera=False)

    # Pan the camera in the screen plane by pixel deltas (dx, dy) during right-click dragging.
    def _pan_camera_by_pixels(self, dx: float, dy: float) -> None:
        if dx == 0.0 and dy == 0.0:
            return
        height = max(1, self.plotter.interactor.height())
        cam = self.plotter.camera
        pos = np.asarray(cam.position, dtype=float)
        focal = np.asarray(cam.focal_point, dtype=float)
        view_vec = focal - pos
        dist = float(np.linalg.norm(view_vec))
        if dist <= 1e-12:
            return

        forward = view_vec / dist
        up = np.asarray(cam.up, dtype=float)
        up_norm = float(np.linalg.norm(up))
        if up_norm <= 1e-12:
            return
        up = up / up_norm

        right = np.cross(forward, up)
        right_norm = float(np.linalg.norm(right))
        if right_norm <= 1e-12:
            return
        right = right / right_norm
        true_up = np.cross(right, forward)

        if cam.GetParallelProjection():
            world_height = 2.0 * float(cam.GetParallelScale())
        else:
            half_angle_rad = np.deg2rad(float(cam.GetViewAngle()) / 2.0)
            world_height = 2.0 * dist * float(np.tan(half_angle_rad))

        units_per_pixel = world_height / float(height)
        shift = (-dx * right + dy * true_up) * units_per_pixel

        cam.position = tuple(float(v) for v in (pos + shift))
        cam.focal_point = tuple(float(v) for v in (focal + shift))
        self.plotter.camera_set = True
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # Translate the active cutting plane along its axis when scrolling in 2D locked mode.
    def _scroll_cut_plane(self, steps: float) -> None:
        if steps == 0.0:
            return
        axis_idx, _, _ = _PLANE_SPECS[self._cut_plane]
        axis_min = self._scene_bounds[2 * axis_idx]
        axis_max = self._scene_bounds[2 * axis_idx + 1]
        span = max(axis_max - axis_min, 1e-3)

        step_size = 0.02 * span
        margin = 0.05 * span
        new_val = float(
            np.clip(
                self._cut_origin[axis_idx] + steps * step_size,
                axis_min - margin,
                axis_max + margin,
            )
        )
        if not np.isclose(new_val, float(self._cut_origin[axis_idx]), atol=1e-12):
            self._cut_origin[axis_idx] = new_val
            self._sync_intercept_ui()
            self._rebuild_scene(reset_camera=False)

    # Intercept Qt mouse and wheel events on the 3D viewport for right-click pan, 2D lock, and scroll slicing.
    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if hasattr(self, "plotter") and obj is self.plotter.interactor:
            etype = event.type()

            # Right-click press + drag pans the camera in both 3D and 2D locked modes
            if etype == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.RightButton:
                    self._is_right_panning = True
                    self._pan_last_pos = event.position()
                    return True
                if event.button() == Qt.MouseButton.LeftButton:
                    self._left_press_pos = event.position()
                    # In 2D locked mode, block left-click camera rotation
                    if self._camera_locked:
                        return True

            elif etype == QEvent.Type.MouseMove:
                if self._is_right_panning and self._pan_last_pos is not None:
                    cur = event.position()
                    dx = float(cur.x() - self._pan_last_pos.x())
                    dy = float(cur.y() - self._pan_last_pos.y())
                    self._pan_last_pos = cur
                    self._pan_camera_by_pixels(dx, dy)
                    return True
                if self._camera_locked and (event.buttons() & Qt.MouseButton.LeftButton):
                    return True

            elif etype == QEvent.Type.MouseButtonRelease:
                if event.button() == Qt.MouseButton.RightButton and self._is_right_panning:
                    self._is_right_panning = False
                    self._pan_last_pos = None
                    return True
                if event.button() == Qt.MouseButton.LeftButton:
                    press_pos = self._left_press_pos
                    self._left_press_pos = None
                    if self._select_from_view and press_pos is not None:
                        rel_pos = event.position()
                        moved = float(np.hypot(rel_pos.x() - press_pos.x(), rel_pos.y() - press_pos.y()))
                        if moved <= 5.0:
                            self._pick_node_at_widget_pos(rel_pos)
                    if self._camera_locked:
                        return True

            elif etype == QEvent.Type.Wheel and self._camera_locked and self._cut_enabled:
                delta_y = event.angleDelta().y()
                if delta_y != 0:
                    steps = float(delta_y) / 120.0
                else:
                    steps = float(event.pixelDelta().y()) / 40.0
                self._scroll_cut_plane(steps)
                return True

        return super().eventFilter(obj, event)

    # Return the node PurePath under a Qt widget position (or None if empty background).
    def _get_node_at_widget_pos(self, pos: QPointF) -> PurePath | None:
        dpr = float(self.plotter.interactor.devicePixelRatioF())
        x = pos.x() * dpr
        y = (self.plotter.interactor.height() - pos.y()) * dpr
        picker = vtk.vtkPropPicker()
        picker.Pick(x, y, 0.0, self.plotter.renderer)
        actor = picker.GetActor()
        return self._actor_to_path.get(actor) if actor is not None else None

    # Pick the 3D node under a Qt widget click position, highlight it, and focus it in the tree panel.
    def _pick_node_at_widget_pos(self, pos: QPointF) -> None:
        self.set_highlighted_node(self._get_node_at_widget_pos(pos))

    # Programmatically highlight a node in 3D (orange) and auto-expand/select it in the tree panel.
    def set_highlighted_node(self, path: PurePath | None) -> None:
        """Highlight `path` in the 3D viewport and focus it in the right-hand node tree."""
        if path == self._highlighted_path:
            if path is not None:
                self.panel.highlight_and_focus_node(path)
            return
        self._highlighted_path = path
        if path is not None:
            self.panel.highlight_and_focus_node(path)
        self._rebuild_scene(reset_camera=False)

    # Remove all surface, edge, slice, cap, and overlap actors from both renderers.
    def _clear_mesh_actors(self) -> None:
        for actor_dict in (self._surface_actors, self._edge_actors, self._slice_actors, self._cap_actors):
            for actor in actor_dict.values():
                self.plotter.remove_actor(actor, render=False)
            actor_dict.clear()
        self._actor_to_path.clear()
        for actor in self._overlap_actors_overlay:
            self._overlap_renderer.RemoveActor(actor)
        self._overlap_actors_overlay.clear()
        for actor in self._overlap_actors_main:
            self.plotter.renderer.RemoveActor(actor)
        self._overlap_actors_main.clear()

    # Build a solid red VTK actor for an overlap mesh and attach it to either Layer 1 (on top) or Layer 0 (normal).
    def _add_overlap_actor(
        self,
        mesh: pv.PolyData,
        on_top: bool,
        line_width: float | None = None,
    ) -> vtk.vtkActor:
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

        if on_top:
            self._overlap_renderer.AddActor(actor)
            self._overlap_actors_overlay.append(actor)
        else:
            self.plotter.renderer.AddActor(actor)
            self._overlap_actors_main.append(actor)
        return actor

    # Triangulate 2D cut-plane slice contours so only material regions (not holes) are filled.
    @staticmethod
    def _triangulate_slice_cap(sliced: pv.PolyData) -> pv.PolyData:
        """Triangulate 2D cut-plane contours, leaving nested holes (empty interiors) unfilled."""
        triangulator = vtk.vtkContourTriangulator()
        triangulator.SetInputData(sliced)
        triangulator.Update()
        return pv.wrap(triangulator.GetOutput())

    # Slightly inflate an overlap mesh around its center to prevent coplanar Z-fighting.
    @staticmethod
    def _inflate_slightly(mesh: pv.PolyData, factor: float = 1.0015) -> pv.PolyData:
        """Inflate an overlap mesh slightly around its center to avoid coplanar Z-fighting."""
        center = np.asarray(mesh.center, dtype=float)
        copy = mesh.copy(deep=True)
        copy.points = center + (copy.points - center) * factor
        return copy

    # Return cached overlap meshes and update warning messages only when node selection changes.
    def _get_active_overlaps(self) -> list[pv.PolyData]:
        sel_key = frozenset(self._selected_paths)
        if sel_key != self._cached_selection_key:
            ov_meshes, warnings = analyze_selected_overlaps(
                tree=self.tree,
                selected_paths=self._selected_paths,
                meshes=self.meshes,
                world_geometries=self.world_geometries,
                ancestors_map=self._ancestors_map,
                cache=self._overlap_cache,
                group_cache=self._overlap_group_cache,
            )
            self._cached_selection_key = sel_key
            self._cached_overlap_meshes = ov_meshes
            self._overlap_warnings = warnings
            self._update_warning_box()
        return self._cached_overlap_meshes

    # Clear and redraw all selected nodes, cutting-plane caps/slices, and red overlap regions.
    def _rebuild_scene(self, reset_camera: bool = False) -> None:
        """Clear and redraw only the currently selected nodes (and any red overlaps)."""
        self._clear_mesh_actors()
        self._cut_normal = self._compute_effective_normal()

        for path in self._selected_paths:
            mesh = self.meshes.get(path)
            if mesh is None or mesh.n_points == 0:
                continue

            color = _HIGHLIGHT_COLOR if path == self._highlighted_path else self.colors[path]
            has_material = self.tree.nodes[path].mixture is not None
            if self._cut_enabled:
                clipped = mesh.clip(
                    normal=self._cut_normal,
                    origin=self._cut_origin,
                    invert=True,
                )
                if clipped.n_points > 0:
                    if has_material:
                        surf_actor = self.plotter.add_mesh(
                            clipped,
                            color=color,
                            opacity=self.opacity,
                            lighting=False,
                            show_edges=False,
                            culling="back",
                            render=False,
                        )
                        self._surface_actors[path] = surf_actor
                        self._actor_to_path[surf_actor] = path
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
                            cap_actor = self.plotter.add_mesh(
                                cap,
                                color=color,
                                opacity=self.opacity,
                                lighting=False,
                                show_edges=False,
                                render=False,
                            )
                            self._cap_actors[path] = cap_actor
                            self._actor_to_path[cap_actor] = path
                    self._slice_actors[path] = self.plotter.add_mesh(
                        sliced,
                        color=_BORDER_COLOR,
                        line_width=3.0,
                        lighting=False,
                        render=False,
                    )
            else:
                if has_material:
                    surf_actor = self.plotter.add_mesh(
                        mesh,
                        color=color,
                        opacity=self.opacity,
                        lighting=False,
                        show_edges=False,
                        render=False,
                    )
                    self._surface_actors[path] = surf_actor
                    self._actor_to_path[surf_actor] = path
                edges = self.feature_edges.get(path)
                if edges is not None and edges.n_points > 0:
                    self._edge_actors[path] = self.plotter.add_mesh(
                        edges,
                        color=_BORDER_COLOR,
                        line_width=2.0,
                        lighting=False,
                        render=False,
                    )

        # Render material-aware overlaps either on Layer 1 (Overlaps on Top = ON) or Layer 0 (OFF)
        overlap_meshes = self._get_active_overlaps()
        slice_nudge = self._cut_normal * (1e-3 * self._scene_diagonal())
        for ov_mesh in overlap_meshes:
            disp_mesh = self._inflate_slightly(ov_mesh)
            if self._overlaps_on_top:
                # Always show the full unclipped overlap mesh on top (both in 3D and 2D cut mode)
                self._add_overlap_actor(disp_mesh, on_top=True)
            elif self._cut_enabled:
                try:
                    clipped_ov = disp_mesh.clip_closed_surface(
                        normal=-self._cut_normal,
                        origin=self._cut_origin,
                    )
                except Exception:
                    clipped_ov = disp_mesh.clip(
                        normal=self._cut_normal,
                        origin=self._cut_origin,
                        invert=True,
                    )
                if clipped_ov.n_points > 0:
                    self._add_overlap_actor(clipped_ov, on_top=False)

                sliced_ov = disp_mesh.slice(normal=self._cut_normal, origin=self._cut_origin)
                if sliced_ov.n_points > 0:
                    # Nudge the Layer-0 cut-plane slice/cap infinitesimally toward the camera so an
                    # exposed overlap on the cut plane does not Z-fight with coplanar mesh caps while
                    # deeper overlaps stay occluded.
                    cap_ov = self._triangulate_slice_cap(sliced_ov)
                    sliced_disp = sliced_ov.copy(deep=True)
                    sliced_disp.points = sliced_disp.points + slice_nudge
                    if cap_ov.n_points > 0 and cap_ov.n_cells > 0:
                        cap_disp = cap_ov.copy(deep=True)
                        cap_disp.points = cap_disp.points + slice_nudge
                        self._add_overlap_actor(cap_disp, on_top=False)
                    self._add_overlap_actor(sliced_disp, on_top=False, line_width=4.0)
            else:
                self._add_overlap_actor(disp_mesh, on_top=False)

        if reset_camera:
            self.plotter.reset_camera()
        else:
            self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    # Update the selected node set, recompute bounds/center, and redraw the scene when a tree checkbox changes.
    def _on_selection_change(self, selected_paths: set[PurePath]) -> None:
        self._selected_paths = selected_paths
        self._scene_bounds = self._compute_scene_bounds()
        if not self._cut_enabled:
            self._cut_origin = self._compute_scene_center()
        self._rebuild_scene(reset_camera=False)

    # Toggle a plane button: clicking an active plane exits cut mode; clicking another activates/locks it.
    def _on_plane_button_clicked(self, plane: str) -> None:
        if self._cut_enabled and self._cut_plane == plane:
            self.reset_view()
        else:
            self.set_cut_plane(plane)

    # Restrict the cutting plane strictly to 'xy', 'yz', or 'xz' and lock the 2D orthographic camera.
    def set_cut_plane(
        self,
        plane: str = "xy",
        intercept: float | None = None,
    ) -> None:
        """Align the cutting plane to 'xy', 'yz', or 'xz' and lock the camera onto the nearest side."""
        if not isinstance(plane, str) or plane.lower() not in _PLANE_SPECS:
            raise ValueError(f"Cut plane must be one of 'xy', 'yz', or 'xz', got {plane!r}.")

        plane_key = plane.lower()
        axis_idx, _, _ = _PLANE_SPECS[plane_key]

        # Detect which side along `axis_idx` the camera is currently looking from
        cam_delta = float(self.plotter.camera.position[axis_idx] - self.plotter.camera.focal_point[axis_idx])
        self._cut_view_sign = 1 if cam_delta >= 0.0 else -1

        self._cut_enabled = True
        self._cut_plane = plane_key
        self._cut_normal = self._compute_effective_normal()
        self._scene_bounds = self._compute_scene_bounds()

        if intercept is not None:
            self._cut_origin[axis_idx] = float(intercept)
        else:
            # Start from the nearest available boundary (max if looking from +, min if looking from -)
            bound_idx = 2 * axis_idx + (1 if self._cut_view_sign > 0 else 0)
            self._cut_origin[axis_idx] = float(self._scene_bounds[bound_idx])

        self._update_toolbar_styles()
        self._sync_intercept_ui()
        self._rebuild_scene(reset_camera=False)
        self._align_and_lock_camera()

    # Clean up the PyVista plotter when the window closes.
    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)


def show_tree(
    tree: Tree | Grid | CoreProtocol,
    title: str = "CoreMaker 3D Tree Viewer",
    opacity: float = 1.0,
) -> TreeViewerWindow:
    """Create or reuse a QApplication, open a TreeViewerWindow for `Tree`, `Grid`, or `Core`."""
    app = QApplication.instance() or QApplication(sys.argv)
    window = TreeViewerWindow(tree=tree, title=title, opacity=opacity)
    window.show()
    app.exec()
    return window


show_grid = show_tree
show_core = show_tree
