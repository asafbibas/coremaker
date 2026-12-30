"""White-background collapsible Qt node selector panel for a coremaker Tree."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import PurePath

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPalette, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from coremaker.tree import Tree


# Extract root paths and a parent-to-children mapping from a coremaker Tree.
def build_tree_hierarchy(tree: Tree) -> tuple[list[PurePath], dict[PurePath, list[PurePath]]]:
    """Extract (roots, children_map) from a coremaker Tree."""
    children_map: dict[PurePath, list[PurePath]] = {path: [] for path in tree.nodes}
    has_parent: set[PurePath] = set()

    for edge_dict in (tree.inclusive, tree.exclusive, tree.external_exclusive):
        for parent, child_entries in edge_dict.items():
            if parent not in children_map:
                continue
            for child_path, _ in child_entries:
                if child_path in children_map and child_path not in children_map[parent]:
                    children_map[parent].append(child_path)
                    has_parent.add(child_path)

    roots = [path for path in tree.nodes if path not in has_parent]
    return roots, children_map


# Build a mapping from each child node path to its relationship label relative to its parent.
def build_relation_map(tree: Tree) -> dict[PurePath, str]:
    """Return a mapping from child node paths to 'inclusive', 'exclusive', or 'externally exclusive'.

    Root nodes (nodes without a parent in the tree) are omitted from the mapping.
    """
    relations: dict[PurePath, str] = {}
    relation_sources: tuple[tuple[str, dict[PurePath, list]], ...] = (
        ("inclusive", tree.inclusive),
        ("exclusive", tree.exclusive),
        ("externally exclusive", tree.external_exclusive),
    )
    for rel_label, edge_dict in relation_sources:
        for parent, child_entries in edge_dict.items():
            if parent not in tree.nodes:
                continue
            for child_path, _ in child_entries:
                if child_path in tree.nodes:
                    relations[child_path] = rel_label
    return relations


# Create a small solid-color square QIcon from a hex color string.
def _color_icon(hex_color: str) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(hex_color))
    return QIcon(pixmap)


# Apply a white background and dark text palette to a Qt widget.
def _apply_white_palette(widget: QWidget) -> None:
    """Apply a crisp white background + dark text palette without breaking native Qt tree arrows."""
    palette = widget.palette()
    white = QColor("#ffffff")
    dark = QColor("#111111")
    palette.setColor(QPalette.ColorRole.Window, white)
    palette.setColor(QPalette.ColorRole.Base, white)
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f8f8f8"))
    palette.setColor(QPalette.ColorRole.Text, dark)
    palette.setColor(QPalette.ColorRole.WindowText, dark)
    palette.setColor(QPalette.ColorRole.Button, white)
    palette.setColor(QPalette.ColorRole.ButtonText, dark)
    widget.setPalette(palette)
    widget.setAutoFillBackground(True)


class NodeSelectorPanel(QWidget):
    """Right-hand white-background panel with collapsible nodes and checkboxes.

    - Native expand/collapse arrow to the left of each parent node hides/shows its children.
    - Selecting or unselecting a parent node recursively toggles all of its children.
    """

    # Initialize the node selector panel with All/None buttons and a collapsible checkbox tree.
    def __init__(
        self,
        tree: Tree,
        on_selection_change: Callable[[set[PurePath]], None],
        colors: dict[PurePath, str] | None = None,
        initially_selected: Iterable[PurePath] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.tree = tree
        self.on_selection_change = on_selection_change
        self.colors = colors or {}
        self._updating = False

        self.roots, self.children_map = build_tree_hierarchy(tree)
        self.relation_map = build_relation_map(tree)
        initial_set = set(tree.nodes.keys()) if initially_selected is None else set(initially_selected)
        self._items: dict[PurePath, QTreeWidgetItem] = {}

        _apply_white_palette(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Header with All / None buttons
        header = QHBoxLayout()
        title = QLabel("Nodes")
        title.setStyleSheet("font-weight: bold; font-size: 13px; color: #111111; background: white;")
        header.addWidget(title)
        header.addStretch()

        btn_all = QPushButton("All")
        btn_none = QPushButton("None")
        for btn in (btn_all, btn_none):
            btn.setFixedWidth(50)
            btn.setStyleSheet(
                "QPushButton { background: white; color: #111111; border: 1px solid #cccccc; "
                "border-radius: 3px; padding: 2px 6px; }"
                "QPushButton:hover { background: #f0f0f0; }"
            )
        btn_all.clicked.connect(self.select_all)
        btn_none.clicked.connect(self.clear_all)
        header.addWidget(btn_all)
        header.addWidget(btn_none)
        layout.addLayout(header)

        # Collapsible white QTreeWidget keeping native expand/collapse arrows
        self.tree_widget = QTreeWidget()
        self.tree_widget.setColumnCount(2)
        self.tree_widget.setHeaderHidden(True)
        self.tree_widget.setRootIsDecorated(True)
        self.tree_widget.setIndentation(18)
        tree_header = self.tree_widget.header()
        tree_header.setStretchLastSection(False)
        tree_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tree_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        _apply_white_palette(self.tree_widget)
        _apply_white_palette(self.tree_widget.viewport())
        layout.addWidget(self.tree_widget)

        self._populate(initial_set)
        self.tree_widget.expandAll()
        self.tree_widget.itemChanged.connect(self._on_item_changed)

    # Populate the QTreeWidget recursively from the coremaker Tree hierarchy.
    def _populate(self, initial_set: set[PurePath]) -> None:
        rel_color = QColor("#666666")

        def _add(path: PurePath, parent_item: QTreeWidgetItem | None) -> None:
            label = path.name or str(path)
            rel_label = "" if parent_item is None else self.relation_map.get(path, "")
            item = QTreeWidgetItem([label, rel_label])
            item.setData(0, Qt.ItemDataRole.UserRole, path)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                0,
                Qt.CheckState.Checked if path in initial_set else Qt.CheckState.Unchecked,
            )
            if rel_label:
                item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                item.setForeground(1, rel_color)
                item.setToolTip(0, f"{label} ({rel_label})")
                item.setToolTip(1, rel_label)
            else:
                item.setToolTip(0, label)

            if path in self.colors:
                item.setIcon(0, _color_icon(self.colors[path]))

            if parent_item is None:
                self.tree_widget.addTopLevelItem(item)
            else:
                parent_item.addChild(item)

            self._items[path] = item
            for child_path in self.children_map.get(path, []):
                _add(child_path, item)

        for root in self.roots:
            _add(root, None)

    # Return the displayed relationship label ('inclusive', 'exclusive', 'externally exclusive', or '').
    def get_node_relation_label(self, path: PurePath) -> str:
        """Return the relationship text shown to the right of `path` (empty string for roots)."""
        return self._items[path].text(1)

    # Recursively set the checkbox state of a tree item and all its descendants.
    def _set_subtree_checked(self, item: QTreeWidgetItem, state: Qt.CheckState) -> None:
        item.setCheckState(0, state)
        for i in range(item.childCount()):
            self._set_subtree_checked(item.child(i), state)

    # Handle checkbox toggles: propagate to children only when the parent is collapsed.
    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._updating or column != 0:
            return
        if not item.isExpanded():
            self._updating = True
            try:
                state = item.checkState(0)
                for i in range(item.childCount()):
                    self._set_subtree_checked(item.child(i), state)
            finally:
                self._updating = False
        self.on_selection_change(self.get_selected_paths())

    # Programmatically select or unselect a node (propagating to children only if collapsed), then notify the viewer.
    def set_node_selected(self, path: PurePath, selected: bool) -> None:
        """Programmatically select or unselect a node (recursively only when the node is collapsed)."""
        item = self._items[path]
        state = Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked
        self._updating = True
        try:
            if not item.isExpanded():
                self._set_subtree_checked(item, state)
            else:
                item.setCheckState(0, state)
        finally:
            self._updating = False
        self.on_selection_change(self.get_selected_paths())

    # Programmatically expand or collapse a node's subtree in the tree widget.
    def set_node_expanded(self, path: PurePath, expanded: bool) -> None:
        """Programmatically expand or collapse a node's children in the tree list."""
        self._items[path].setExpanded(expanded)

    # Return True if the given node is currently expanded in the tree widget.
    def is_node_expanded(self, path: PurePath) -> bool:
        """Return whether a node is currently expanded in the tree list."""
        return self._items[path].isExpanded()

    # Return the set of all node paths whose checkboxes are currently checked.
    def get_selected_paths(self) -> set[PurePath]:
        """Return the set of currently selected node paths."""
        return {
            path
            for path, item in self._items.items()
            if item.checkState(0) == Qt.CheckState.Checked
        }

    # Check all node checkboxes and notify the viewer.
    def select_all(self) -> None:
        self._updating = True
        try:
            for item in self._items.values():
                item.setCheckState(0, Qt.CheckState.Checked)
        finally:
            self._updating = False
        self.on_selection_change(self.get_selected_paths())

    # Uncheck all node checkboxes and notify the viewer.
    def clear_all(self) -> None:
        self._updating = True
        try:
            for item in self._items.values():
                item.setCheckState(0, Qt.CheckState.Unchecked)
        finally:
            self._updating = False
        self.on_selection_change(self.get_selected_paths())
