"""Экспорт трёхмерной оболочки в ASCII-форматы PLY, OBJ и STL."""
from pathlib import Path

import numpy as np

from geometry import DepthSurface


def write_ply_ascii(path: Path, mesh: DepthSurface) -> None:
    """Записывает оболочку в текстовый PLY 1.0 с координатами и нормалями."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write("ply\nformat ascii 1.0\n")
        fh.write("comment Lab 4, variant 18 (Lisicin); X=col Y=H-1-row Z=depth\n")
        fh.write(f"element vertex {len(mesh.vertices)}\n")
        fh.write("property double x\nproperty double y\nproperty double z\n")
        fh.write("property double nx\nproperty double ny\nproperty double nz\n")
        fh.write(f"element face {len(mesh.faces)}\n")
        fh.write("property list uchar int vertex_indices\nend_header\n")
        for v, n in zip(mesh.vertices, mesh.normals):
            fh.write(
                f"{v[0]:.17g} {v[1]:.17g} {v[2]:.17g} "
                f"{n[0]:.9g} {n[1]:.9g} {n[2]:.9g}\n"
            )
        for a, b, c in mesh.faces:
            fh.write(f"3 {a} {b} {c}\n")


def write_obj_ascii(path: Path, mesh: DepthSurface) -> None:
    """Записывает оболочку в текстовый Wavefront OBJ (v, vn, f)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write("# Lab 4, variant 18 (Lisicin); ASCII Wavefront OBJ\n")
        fh.write("o depth_surface\n")
        for v in mesh.vertices:
            fh.write(f"v {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n")
        for n in mesh.normals:
            fh.write(f"vn {n[0]:.9g} {n[1]:.9g} {n[2]:.9g}\n")
        for a, b, c in mesh.faces:
            i, j, k = int(a) + 1, int(b) + 1, int(c) + 1
            fh.write(f"f {i}//{i} {j}//{j} {k}//{k}\n")


def write_stl_ascii(path: Path, mesh: DepthSurface) -> None:
    """Записывает оболочку в текстовый STL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tris = mesh.vertices[mesh.faces]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(fn, axis=1)
    safe = np.where(lengths > 1e-12, lengths, 1.0)
    fn /= safe[:, None]
    fn[lengths <= 1e-12] = (0.0, 0.0, 1.0)
    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write("solid depth_surface\n")
        for normal, tri in zip(fn, tris):
            fh.write(f"  facet normal {normal[0]:.9g} {normal[1]:.9g} {normal[2]:.9g}\n")
            fh.write("    outer loop\n")
            for p in tri:
                fh.write(f"      vertex {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n")
            fh.write("    endloop\n  endfacet\n")
        fh.write("endsolid depth_surface\n")


EXPORTERS = {
    "ply": write_ply_ascii,
    "obj": write_obj_ascii,
    "stl": write_stl_ascii,
}


def export_mesh(path: Path, fmt: str, mesh: DepthSurface) -> Path:
    """Выбирает экспортёр по имени формата и сохраняет файл."""
    key = fmt.lower().lstrip(".")
    if key not in EXPORTERS:
        supported = ", ".join(sorted(EXPORTERS))
        raise ValueError(f"Неподдерживаемый формат '{fmt}'. Доступны: {supported}")
    out_path = Path(path)
    EXPORTERS[key](out_path, mesh)
    return out_path
