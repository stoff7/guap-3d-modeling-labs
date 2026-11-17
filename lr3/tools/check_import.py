"""Запуск: blender -b --factory-startup --python tools/check_import.py.

Независимый импорт PLY штатным импортёром Blender и лёгкий Workbench-кадр.
Blender не является зависимостью основной программы.
"""
import json
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
bpy.context.preferences.filepaths.save_version = 0
stats = json.loads((ROOT / "output/verification.json").read_text())
results = {}
for name in ("DepthMap_Test", "DepthMap_3"):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.wm.ply_import(filepath=str(ROOT / "output" / (name + ".ply")))
    obj = bpy.context.object
    mesh = obj.data
    expected = stats[name]
    assert len(mesh.vertices) == expected["vertices"]
    assert len(mesh.polygons) == expected["faces"]
    assert all(len(p.vertices) == 3 for p in mesh.polygons)
    # Проверяем все координаты и индексы, а не только число элементов.
    with (ROOT / "output" / (name + ".ply")).open() as stream:
        for line in stream:
            if line.strip() == "end_header":
                break
        error = 0.0
        for v in mesh.vertices:
            xyz = list(map(float, stream.readline().split()[:3]))
            error = max(error, *(abs(v.co[i] - xyz[i]) for i in range(3)))
        for face in mesh.polygons:
            indices = list(map(int, stream.readline().split()))[1:]
            assert tuple(face.vertices) == tuple(indices)
    assert error < 2e-5, error  # Blender использует float32 в сетке.
    results[name] = dict(vertices=len(mesh.vertices), faces=len(mesh.polygons),
                         max_coordinate_error=error, faces_equal=True)
    if name == "DepthMap_Test":
        # Тестовая карта также импортирована; кадр нужен для основной карты.
        continue
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    obj.name = "DepthMap_3 — импорт ASCII PLY"
    low = Vector(expected["minimum"])
    high = Vector(expected["maximum"])
    center = (low + high) / 2
    radius = (high - low).length / 2
    bpy.ops.object.camera_add(location=center + Vector((1.0, -1.25, 2.6)) * radius)
    camera = bpy.context.object
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = radius * 3.2
    scene = bpy.context.scene
    scene.camera = camera
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 850
    scene.render.resolution_percentage = 100
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.display.shading.show_shadows = False
    scene.display.shading.show_cavity = True
    scene.display.shading.background_type = "WORLD"
    scene.world.color = (.075, .09, .12)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = .7
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(ROOT / "screens/04_импорт_PLY.png")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "VERTEX"
                space.region_3d.view_location = center
                space.region_3d.view_distance = radius * 3.2
                space.region_3d.view_rotation = camera.rotation_euler.to_quaternion()
                space.clip_end = 10000
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "output/Проверка_импорта.blend"))
    bpy.ops.render.render(write_still=True)
(ROOT / "output/import_verification.json").write_text(
    json.dumps(dict(blender=bpy.app.version_string, results=results),
               ensure_ascii=False, indent=2) + "\n")
print("IMPORT CHECK PASSED", results)
