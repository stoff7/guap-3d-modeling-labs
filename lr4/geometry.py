"""Чтение бинарной карты глубины и построение полигональной оболочки."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class DepthSurface:
    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray     # (M, 3) uint32
    normals: np.ndarray   # (N, 3) float64
    width: int
    height: int


def load_depth_map(path: Path) -> np.ndarray:
    """Читает Height, Width и массив глубин little-endian float64."""
    path = Path(path)
    file_size = path.stat().st_size
    if file_size < 16:
        raise ValueError("Файл короче заголовка карты глубины (16 байт)")
    with path.open("rb") as fh:
        dims = np.fromfile(fh, dtype="<f8", count=2)
        if not np.all(np.isfinite(dims)) or np.any(dims < 2):
            raise ValueError("Некорректные размеры карты глубины")
        if np.any(dims != np.floor(dims)):
            raise ValueError("Размеры карты должны быть целыми числами")
        height, width = int(dims[0]), int(dims[1])
        expected_size = 16 + height * width * 8
        if file_size != expected_size:
            raise ValueError(
                f"Размер файла ({file_size}) не соответствует "
                f"Height×Width ({height}×{width}, ожидалось {expected_size})"
            )
        return np.fromfile(fh, dtype="<f8").reshape(height, width)


def compute_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Вычисляет усреднённые нормали в вершинах с весом по площади граней."""
    tris = vertices[faces]
    face_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals = np.zeros_like(vertices, dtype=np.float64)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    norms = np.linalg.norm(normals, axis=1)
    safe = np.where(norms > 1e-12, norms, 1.0)
    normals /= safe[:, None]
    normals[norms <= 1e-12] = (0.0, 0.0, 1.0)
    return normals


def build_surface_mesh(depth: np.ndarray, skip_zero: bool = True) -> DepthSurface:
    """Триангулирует регулярную сетку, исключая фон и неконечные значения."""
    height, width = depth.shape
    valid = np.isfinite(depth)
    if skip_zero:
        valid &= depth != 0.0
    rows, cols = np.nonzero(valid)
    if len(rows) < 3:
        raise ValueError("Недостаточно допустимых точек для построения оболочки")

    vertices = np.column_stack((
        cols.astype(np.float64),
        (height - 1 - rows).astype(np.float64),
        depth[valid].astype(np.float64),
    ))

    idx_map = np.full((height, width), -1, dtype=np.int32)
    idx_map[valid] = np.arange(len(vertices), dtype=np.int32)

    # Обход углов ячейки против часовой стрелки в координатах (X, Y).
    c00 = idx_map[:-1, :-1].ravel()
    c10 = idx_map[1:, :-1].ravel()
    c11 = idx_map[1:, 1:].ravel()
    c01 = idx_map[:-1, 1:].ravel()
    quads = np.column_stack((c00, c10, c11, c01))
    counts = (quads >= 0).sum(axis=1)

    faces_list = []
    full_mask = counts == 4
    if np.any(full_mask):
        fq = quads[full_mask]
        faces_list.append(fq[:, [0, 1, 2]])
        faces_list.append(fq[:, [0, 2, 3]])

    tri_mask = counts == 3
    if np.any(tri_mask):
        for row in quads[tri_mask]:
            present = row[row >= 0]
            faces_list.append(present[None, :])

    if not faces_list:
        raise ValueError("Из допустимых точек не образуется ни одного треугольника")

    faces = np.vstack(faces_list).astype(np.uint32)
    normals = compute_normals(vertices, faces)
    return DepthSurface(vertices=vertices, faces=faces, normals=normals,
                        width=width, height=height)
