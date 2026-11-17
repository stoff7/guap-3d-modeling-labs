"""Проверка формата, сетки и точности экспорта без графического окна."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from main import build_mesh, read_depth_map, write_ply

ROOT = Path(__file__).resolve().parent


def read_export(path):
    """Независимо читает ASCII PLY, созданный программой."""
    with path.open(encoding="ascii") as stream:
        assert stream.readline().strip() == "ply"
        assert stream.readline().strip() == "format ascii 1.0"
        vertex_count = face_count = None
        for line in stream:
            if line.startswith("element vertex "):
                vertex_count = int(line.split()[-1])
            elif line.startswith("element face "):
                face_count = int(line.split()[-1])
            elif line.strip() == "end_header":
                break
        assert vertex_count is not None and face_count is not None
        records = np.array([list(map(float, stream.readline().split()))
                            for _ in range(vertex_count)])
        polygons = np.array([list(map(int, stream.readline().split()))
                             for _ in range(face_count)])
        assert not stream.read().strip(), "Лишние данные после граней"
    assert records.shape == (vertex_count, 6)
    assert polygons.shape == (face_count, 4)
    assert np.all(polygons[:, 0] == 3)
    assert polygons[:, 1:].min() >= 0
    assert polygons[:, 1:].max() < vertex_count
    return records[:, :3], records[:, 3:].astype(np.uint8), polygons[:, 1:]


class GeometryTests(unittest.TestCase):
    def test_all_cell_masks(self):
        # Каждый из 16 вариантов наличия/отсутствия углов ячейки.
        for mask in range(16):
            depth = np.zeros((2, 2))
            for bit in range(4):
                if mask & (1 << bit):
                    depth.flat[bit] = 5
            count = mask.bit_count()
            if count < 3:
                with self.assertRaises(ValueError):
                    build_mesh(depth)
            else:
                mesh = build_mesh(depth)
                self.assertEqual(len(mesh.faces), 2 if count == 4 else 1)
                self.assertEqual(len(mesh.vertices), count)
                self.assertTrue(np.allclose(mesh.normals, (0, 0, 1)))

    def test_nonfinite_background(self):
        depth = np.array([[2, np.nan, 3], [4, 5, 6], [np.inf, 0, 7]])
        mesh = build_mesh(depth)
        self.assertTrue(np.isfinite(mesh.vertices).all())
        self.assertEqual(len(mesh.vertices), 6)
        self.assertTrue(np.all(mesh.vertices[:, 2] != 0))
        self.assertEqual(len(mesh.faces), 3)

    def test_invalid_files(self):
        cases = [b"", np.array([2., 2., 1.], dtype="<f8").tobytes(),
                 np.array([2.5, 2., 1., 2., 3., 4.], dtype="<f8").tobytes(),
                 np.array([np.nan, 2.], dtype="<f8").tobytes(),
                 np.array([-2., 2.], dtype="<f8").tobytes()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.dat"
            for content in cases:
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    read_depth_map(path)

    def test_reference_maps_and_ply(self):
        statistics = {}
        for name, expected in [("DepthMap_Test", (480, 640, 80492, 159874)),
                               ("DepthMap_3", (68, 68, 4624, 8978))]:
            depth = read_depth_map(ROOT / "data" / (name + ".dat"))
            mesh = build_mesh(depth)
            self.assertEqual((*depth.shape, len(mesh.vertices), len(mesh.faces)),
                             expected)
            output = ROOT / "output" / (name + ".ply")
            write_ply(output, mesh)
            vertices, colors, faces = read_export(output)
            # 17 значащих цифр сохраняют исходные double без потерь.
            self.assertTrue(np.array_equal(vertices, mesh.vertices))
            self.assertTrue(np.array_equal(colors, mesh.colors))
            self.assertTrue(np.array_equal(faces, mesh.faces))
            triangles = vertices[faces]
            normals = np.cross(triangles[:, 1] - triangles[:, 0],
                               triangles[:, 2] - triangles[:, 0])
            self.assertTrue(np.all(normals[:, 2] > 0))
            self.assertTrue(np.allclose(np.linalg.norm(mesh.normals, axis=1), 1))
            statistics[name] = dict(width=depth.shape[1], height=depth.shape[0],
                                    vertices=len(vertices), faces=len(faces),
                                    minimum=vertices.min(axis=0).tolist(),
                                    maximum=vertices.max(axis=0).tolist(),
                                    bytes=output.stat().st_size,
                                    exact_roundtrip=True)
        (ROOT / "output" / "verification.json").write_text(
            json.dumps(statistics, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
