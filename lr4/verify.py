"""Автоматические проверки ЛР №4 (вариант 18): геометрия, 3 формата, 3 модели, BMP."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from exporters import export_mesh
from geometry import build_surface_mesh, load_depth_map
from reflectance import evaluate_reflection
from renderer import render_surface, write_bmp

ROOT = Path(__file__).resolve().parent


class Lab4Tests(unittest.TestCase):
    def test_invalid_depth_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.dat"
            for payload in [b"", np.array([2., 2., 1.], dtype="<f8").tobytes(),
                            np.array([2.5, 2., 1., 2., 3., 4.], dtype="<f8").tobytes()]:
                bad.write_bytes(payload)
                with self.assertRaises(ValueError):
                    load_depth_map(bad)

    def test_three_export_formats_roundtrip(self):
        depth = np.array([[10., 11., 12.], [11., 13., 12.], [0., 10., 11.]], dtype=np.float64)
        mesh = build_surface_mesh(depth)
        self.assertEqual(len(mesh.vertices), 8)
        self.assertEqual(len(mesh.faces), 7)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            ply_p = export_mesh(tdir / "m.ply", "ply", mesh)
            obj_p = export_mesh(tdir / "m.obj", "obj", mesh)
            stl_p = export_mesh(tdir / "m.stl", "stl", mesh)

            ply_txt = ply_p.read_text(encoding="ascii")
            self.assertIn("element vertex 8", ply_txt)
            self.assertIn("element face 7", ply_txt)

            obj_lines = obj_p.read_text(encoding="ascii").splitlines()
            self.assertEqual(sum(1 for ln in obj_lines if ln.startswith("v ")), 8)
            self.assertEqual(sum(1 for ln in obj_lines if ln.startswith("vn ")), 8)
            self.assertEqual(sum(1 for ln in obj_lines if ln.startswith("f ")), 7)

            stl_txt = stl_p.read_text(encoding="ascii")
            self.assertEqual(stl_txt.count("facet normal"), 7)
            self.assertEqual(stl_txt.count("endfacet"), 7)

    def test_all_three_models_and_bmp(self):
        depth = load_depth_map(ROOT / "data/DepthMap_18.dat")
        mesh = build_surface_mesh(depth)
        view_dir = np.array([0.0, 0.0, 1.0])
        light = {"direction": [0.45, 0.55, 0.85], "color": [1.0, 1.0, 1.0], "intensity": 1.0}
        shades = {}
        for mtype in ("lambert", "blinn_phong", "torrance_sparrow"):
            rgb = evaluate_reflection({"type": mtype}, light, mesh.normals, view_dir)
            self.assertEqual(rgb.shape, (len(mesh.vertices), 3))
            self.assertTrue(np.isfinite(rgb).all())
            self.assertGreaterEqual(float(rgb.min()), 0.0)
            self.assertLessEqual(float(rgb.max()), 1.0)
            shades[mtype] = rgb
        self.assertFalse(np.allclose(shades["lambert"], shades["blinn_phong"]))
        self.assertFalse(np.allclose(shades["blinn_phong"], shades["torrance_sparrow"]))

        img = render_surface(
            mesh, {"type": "blinn_phong"}, light,
            {"projection": "orthographic", "yaw_deg": 20, "pitch_deg": -15,
             "image_width": 321, "image_height": 240}
        )
        with tempfile.TemporaryDirectory() as tmp:
            bmp = write_bmp(Path(tmp) / "test.bmp", img)
            raw = bmp.read_bytes()
            sig, fsize, _, _, offset = struct.unpack("<2sIHHI", raw[:14])
            _, w, h, planes, bpp, comp, _, _, _, _, _ = struct.unpack("<IiiHHIIiiII", raw[14:54])
            self.assertEqual(sig, b"BM")
            self.assertEqual(offset, 54)
            self.assertEqual((w, h, planes, bpp, comp), (321, 240, 1, 24, 0))
            self.assertEqual(fsize, len(raw))

    def test_generate_verification_stats(self):
        depth_18 = load_depth_map(ROOT / "data/DepthMap_18.dat")
        mesh_18 = build_surface_mesh(depth_18)
        depth_test = load_depth_map(ROOT / "data/DepthMap_Test.dat")
        mesh_test = build_surface_mesh(depth_test)
        out_dir = ROOT / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        stats = {
            "DepthMap_18": {
                "width": mesh_18.width,
                "height": mesh_18.height,
                "vertices": len(mesh_18.vertices),
                "faces": len(mesh_18.faces),
                "z_min": float(mesh_18.vertices[:, 2].min()),
                "z_max": float(mesh_18.vertices[:, 2].max()),
                "minimum": mesh_18.vertices.min(axis=0).tolist(),
                "maximum": mesh_18.vertices.max(axis=0).tolist(),
            },
            "DepthMap_Test": {
                "width": mesh_test.width,
                "height": mesh_test.height,
                "vertices": len(mesh_test.vertices),
                "faces": len(mesh_test.faces),
                "z_min": float(mesh_test.vertices[:, 2].min()),
                "z_max": float(mesh_test.vertices[:, 2].max()),
            },
        }
        (out_dir / "verification.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
