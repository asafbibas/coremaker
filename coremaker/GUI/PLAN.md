# CoreMaker Tree 3D GUI with Interactive Plane Clipping — Design & Implementation Plan

## 1. Goal
Build a standalone desktop GUI inside `coremaker/GUI/` (without modifying any existing `coremaker` code) that takes a `coremaker.tree.Tree` and opens a native desktop window (not a browser) with **two panes only**:
- **Left pane (Single 3D GPU Viewport)**:
  - Interactive **3D view** of the currently selected tree nodes (all nodes selected at startup):
    - Each node has a distinct, pleasant semi-transparent fill color and crisp boundary edges.
    - **Rotate** with mouse drag, **zoom in/out** with the mouse scroll wheel, **pan** with middle-drag / shift-drag (built into PyVista/VTK).
  - **In-place Interactive 3D Cutting Plane (no split screen)**:
    - Toggle a mouse-draggable 3D cutting plane (`add_plane_widget`) on/off directly inside the 3D scene.
    - Quick-align buttons (`XY`, `XZ`, `YZ`) and a **Flip Side** toggle.
    - As you drag or rotate the plane with the mouse, all selected 3D meshes are **clipped in real time** and the crisp **2D cross-section boundaries** are rendered right on the cut plane.
- **Right pane (Collapsible Node Panel)**:
  - White-background (`QTreeWidget`) hierarchical list of all nodes in the tree.
  - Native expand/collapse arrow to the left of each parent node name to hide or show its children.
  - A checkbox per node to dynamically show/hide its geometry.
  - **Parent-to-children cascading**: selecting or unselecting a parent node recursively toggles all of its children.

---

## 2. Libraries Required
```
pip install pyvista pyvistaqt PySide6
```

| Library | Purpose |
| :--- | :--- |
| `pyvista` | GPU-accelerated 3D meshes, real-time plane clipping (`clip`), cross-section slicing (`slice`), and interactive mouse-draggable plane widget (`add_plane_widget`) |
| `pyvistaqt` | Embeds the PyVista 3D viewport (`QtInteractor`) natively inside a Qt window |
| `PySide6` | Native desktop window (`QMainWindow`), split layout (`QSplitter`), toolbar controls, and white-background collapsible `QTreeWidget` |

---

## 3. File Structure (All inside `coremaker/GUI/`)
```
coremaker/GUI/
├── __init__.py          # Exports show_tree(tree, ...) and TreeViewerWindow
├── PLAN.md              # This design & instruction document
├── meshes.py            # Converts coremaker 3D geometries into PyVista PolyData meshes
├── node_panel.py        # White-background Qt QTreeWidget with arrows + cascading checkboxes
├── app.py               # Main Qt window wiring node_panel <-> PyVista 3D viewport + plane widget
└── test_gui.py          # Automated tests and runnable demo examples
```

---

## 4. Future Enhancements (Planned for Later)
- **Material-aware red overlap highlighting**: Highlight strictly overlapping regions (`volume > 1e-6`) among currently selected nodes in red, ignoring parent–child containment when the parent has `node.mixture is None` (and flagging it when `node.mixture is not None`).
