"""Проекция, растеризация с Z-буфером и нативная запись 24-bit BMP."""
from pathlib import Path
import struct

import numpy as np

from geometry import DepthSurface
from reflectance import evaluate_reflection


def _rotation_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    return rx @ ry


def _project_vertices(vertices: np.ndarray, normals: np.ndarray,
                      camera_cfg: dict, img_w: int, img_h: int):
    center = 0.5 * (vertices.min(axis=0) + vertices.max(axis=0))
    span = vertices - center
    radius = float(np.linalg.norm(span, axis=1).max())
    if radius < 1e-12:
        radius = 1.0
    local = span / radius

    rot = _rotation_matrix(
        float(camera_cfg.get("yaw_deg", 0.0)),
        float(camera_cfg.get("pitch_deg", 0.0)),
    )
    cam_v = local @ rot.T
    cam_n = normals @ rot.T
    lengths = np.linalg.norm(cam_n, axis=1)
    cam_n /= np.where(lengths > 1e-12, lengths, 1.0)[:, None]

    # Вектор взгляда направлен к наблюдателю (+Z в системе камеры).
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Если обратная сторона поверхности повёрнута к камере, согласуем нормаль.
    flip = np.mean(cam_n[:, 2]) < 0.0
    if flip:
        cam_n = -cam_n

    projection = str(camera_cfg.get("projection", "orthographic")).lower()
    scale = float(camera_cfg.get("zoom", 0.88))
    half_min = 0.5 * min(img_w, img_h) * scale

    if projection == "perspective":
        dist = float(camera_cfg.get("distance", 3.2))
        z_cam = np.maximum(dist - cam_v[:, 2], 0.25)
        sx = (img_w * 0.5) + (cam_v[:, 0] / z_cam) * (dist * half_min)
        sy = (img_h * 0.5) - (cam_v[:, 1] / z_cam) * (dist * half_min)
    else:
        sx = (img_w * 0.5) + cam_v[:, 0] * half_min
        sy = (img_h * 0.5) - cam_v[:, 1] * half_min

    return sx, sy, cam_v[:, 2], cam_n, view_dir


def render_surface(mesh: DepthSurface, model_cfg: dict, light_cfg: dict,
                   camera_cfg: dict) -> np.ndarray:
    """Формирует RGB-изображение (H, W, 3) uint8 методом z-буфера."""
    img_w = int(camera_cfg.get("image_width", 800))
    img_h = int(camera_cfg.get("image_height", 600))
    bg = np.asarray(camera_cfg.get("background", [20, 24, 32]), dtype=np.uint8)

    sx, sy, sz, cam_n, view_dir = _project_vertices(
        mesh.vertices, mesh.normals, camera_cfg, img_w, img_h
    )
    vertex_rgb = evaluate_reflection(model_cfg, light_cfg, cam_n, view_dir)

    image = np.empty((img_h, img_w, 3), dtype=np.uint8)
    image[:, :] = bg
    zbuf = np.full((img_h, img_w), -np.inf, dtype=np.float64)

    # Для плотной карты глубины 640×480 интерполяция центроида и 2×2 покрытия
    # работает быстро и без дыр. Сначала заливаем центры граней, затем вершины
    # в порядке z-буфера.
    faces = mesh.faces
    fx = sx[faces]
    fy = sy[faces]
    fz = sz[faces]
    fc = vertex_rgb[faces].mean(axis=1)

    # Для каждой грани берём центроид и три вершины, чтобы исключить щели.
    sample_x = np.concatenate([fx.mean(axis=1), sx])
    sample_y = np.concatenate([fy.mean(axis=1), sy])
    sample_z = np.concatenate([fz.mean(axis=1), sz])
    sample_c = np.vstack([fc, vertex_rgb])

    # Дополнительно добавляем середины рёбер, чтобы на увеличении не было разрывов.
    m01_x = 0.5 * (fx[:, 0] + fx[:, 1])
    m01_y = 0.5 * (fy[:, 0] + fy[:, 1])
    m01_z = 0.5 * (fz[:, 0] + fz[:, 1])
    m01_c = 0.5 * (vertex_rgb[faces[:, 0]] + vertex_rgb[faces[:, 1]])
    m12_x = 0.5 * (fx[:, 1] + fx[:, 2])
    m12_y = 0.5 * (fy[:, 1] + fy[:, 2])
    m12_z = 0.5 * (fz[:, 1] + fz[:, 2])
    m12_c = 0.5 * (vertex_rgb[faces[:, 1]] + vertex_rgb[faces[:, 2]])

    all_x = np.concatenate([sample_x, m01_x, m12_x])
    all_y = np.concatenate([sample_y, m01_y, m12_y])
    all_z = np.concatenate([sample_z, m01_z, m12_z])
    all_c = np.vstack([sample_c, m01_c, m12_c])

    # Сортировка от дальних точек к ближним реализует алгоритм художника/Z-буфер.
    order = np.argsort(all_z)
    px = np.rint(all_x[order]).astype(np.int32)
    py = np.rint(all_y[order]).astype(np.int32)
    pz = all_z[order]
    pc = np.rint(np.clip(all_c[order], 0.0, 1.0) * 255.0).astype(np.uint8)

    in_bounds = (px >= 0) & (px < img_w) & (py >= 0) & (py < img_h)
    px, py, pz, pc = px[in_bounds], py[in_bounds], pz[in_bounds], pc[in_bounds]

    # Небольшое расширение 2×2 гарантирует сплошную поверхность при любой камере.
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        tx = px + dx
        ty = py + dy
        m = (tx < img_w) & (ty < img_h)
        tx, ty, tz, tc = tx[m], ty[m], pz[m], pc[m]
        if dx == 0 and dy == 0:
            zbuf[ty, tx] = tz
            image[ty, tx] = tc
        else:
            front = tz >= zbuf[ty, tx] - 1e-4
            zbuf[ty[front], tx[front]] = tz[front]
            image[ty[front], tx[front]] = tc[front]

    return image


def write_bmp(path: Path, rgb: np.ndarray) -> Path:
    """Сохраняет массив (H, W, 3) uint8 в несжатый 24-битный файл BMP."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Ожидается RGB-массив формы (H, W, 3) типа uint8")
    height, width, _ = rgb.shape
    row_stride = width * 3
    padding = (4 - (row_stride % 4)) % 4
    padded_stride = row_stride + padding
    pixel_bytes = padded_stride * height
    file_size = 54 + pixel_bytes

    # BITMAPFILEHEADER (14 байт) + BITMAPINFOHEADER (40 байт).
    file_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
    info_header = struct.pack(
        "<IiiHHIIiiII",
        40, width, height, 1, 24, 0, pixel_bytes, 2835, 2835, 0, 0
    )

    bgr = rgb[::-1, :, ::-1]  # BMP хранит строки снизу вверх в порядке BGR.
    if padding:
        pad = np.zeros((height, padding), dtype=np.uint8)
        rows = np.hstack([bgr.reshape(height, row_stride), pad])
    else:
        rows = bgr.reshape(height, row_stride)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(file_header)
        fh.write(info_header)
        fh.write(rows.tobytes())
    return out_path
