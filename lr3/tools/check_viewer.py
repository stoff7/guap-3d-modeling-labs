"""Проверка управления OpenGL и сохранение кадра сетки."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import Viewer, build_mesh, read_depth_map

mesh = build_mesh(read_depth_map(ROOT / "data/DepthMap_3.dat"))
viewer = Viewer(mesh, "Lab 3 | control verification")
g = viewer.glfw
viewer.on_key(viewer.window, g.KEY_W, 0, g.PRESS, 0)
assert viewer.wireframe
viewer.on_key(viewer.window, g.KEY_L, 0, g.PRESS, 0)
assert not viewer.lighting
viewer.on_scroll(viewer.window, 0, 1000)
assert viewer.zoom == .35
viewer.on_scroll(viewer.window, 0, -1000)
assert viewer.zoom == 4
viewer.on_key(viewer.window, g.KEY_R, 0, g.PRESS, 0)
assert (viewer.yaw, viewer.pitch, viewer.zoom) == (25, -30, 1)
viewer.draw()
assert viewer.gl.glGetError() == viewer.gl.GL_NO_ERROR
viewer.on_key(viewer.window, g.KEY_ESCAPE, 0, g.PRESS, 0)
assert g.window_should_close(viewer.window)
g.set_window_should_close(viewer.window, False)
viewer.wireframe = True
viewer.yaw, viewer.pitch = -20, -20
viewer.run(ROOT / "screens/03_сетка.png")
(ROOT / "output/viewer_verification.json").write_text(
    json.dumps(dict(wireframe=True, lighting=True, zoom_bounds=True,
                    reset=True, escape=True, gl_error=0), indent=2) + "\n")
print("VIEWER CHECK PASSED")
