"""Независимая проверка импорта PLY/OBJ/STL в Blender и Workbench-кадр."""
import json
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
bpy.context.preferences.filepaths.save_version = 0
stats = json.loads((ROOT / "output/verification.json").read_text(encoding="utf-8"))
expected = stats["DepthMap_18"]

results = {}
for fmt, op in [
    ("ply", lambda p: bpy.ops.wm.ply_import(filepath=str(p))),
    ("obj", lambda p: bpy.ops.wm.obj_import(filepath=str(p))),
    ("stl", lambda p: bpy.ops.wm.stl_import(filepath=str(p))),
]:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    path = ROOT / "output" / f"DepthMap_18.{fmt}"
    op(path)
    obj = bpy.context.object
    mesh = obj.data
    results[fmt] = {
        "vertices": len(mesh.vertices),
        "faces": len(mesh.polygons),
        "bytes": path.stat().st_size,
    }
    assert len(mesh.polygons) == expected["faces"], (fmt, len(mesh.polygons), expected["faces"])
    if fmt == "obj":
        for poly in mesh.polygons:
            poly.use_smooth = True
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        low = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
        high = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
        center = (low + high) / 2.0
        radius = (high - low).length / 2.0
        bpy.ops.object.camera_add(location=center + Vector((0.8, -1.8, 1.4)) * radius)
        cam = bpy.context.object
        cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = radius * 2.4
        cam.data.clip_start = 0.1
        cam.data.clip_end = 10000.0
        scene = bpy.context.scene
        scene.camera = cam
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.resolution_x = 960
        scene.render.resolution_y = 720
        scene.render.resolution_percentage = 100
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_cavity = True
        scene.display.shading.background_type = "WORLD"
        scene.world.color = (0.08, 0.09, 0.12)
        scene.view_settings.view_transform = "Standard"
        scene.render.image_settings.file_format = "PNG"
        out_png = ROOT / "screens/05_blender_import.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)

(ROOT / "output/blender_verification.json").write_text(
    json.dumps({"blender": bpy.app.version_string, "results": results},
               ensure_ascii=False, indent=2) + "\n",
    encoding="utf-8",
)
print("BLENDER CHECK PASSED", results)
