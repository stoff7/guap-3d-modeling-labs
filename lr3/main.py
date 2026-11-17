"""ЛР №3, вариант 3: карта глубины → OpenGL → ASCII PLY."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    colors: np.ndarray


def read_depth_map(path):
    """Читает Height, Width и глубины как little-endian double."""
    size = path.stat().st_size
    if size < 16:
        raise ValueError("Файл короче заголовка (16 байт)")
    with path.open("rb") as stream:
        header = np.fromfile(stream, dtype="<f8", count=2)
        if not np.all(np.isfinite(header)) or np.any(header < 2):
            raise ValueError("Некорректные размеры карты")
        if np.any(header != np.floor(header)):
            raise ValueError("Размеры карты должны быть целыми")
        height, width = map(int, header)
        if size != 16 + height * width * 8:
            raise ValueError("Размер файла не соответствует Height × Width")
        return np.fromfile(stream, dtype="<f8").reshape(height, width)


def build_mesh(depth):
    """Строит ориентированную сетку без вершин фона и NaN/Inf."""
    valid = np.isfinite(depth) & (depth != 0)
    rows, cols = np.nonzero(valid)
    if len(rows) < 3:
        raise ValueError("Недостаточно точек объекта")
    vertices = np.column_stack((cols, depth.shape[0] - 1 - rows,
                                depth[valid])).astype(np.float64)
    index = np.full(depth.shape, -1, dtype=np.int32)
    index[valid] = np.arange(len(vertices))
    # Контур ячейки против часовой стрелки в координатах X, Y.
    cells = np.column_stack((index[:-1, :-1].ravel(),
                             index[1:, :-1].ravel(),
                             index[1:, 1:].ravel(),
                             index[:-1, 1:].ravel()))
    faces = []
    for cell in cells:
        present = cell[cell >= 0]
        if len(present) == 4:
            faces.extend((present[[0, 1, 2]], present[[0, 2, 3]]))
        elif len(present) == 3:
            faces.append(present)
    if not faces:
        raise ValueError("Точки не образуют ни одного треугольника")
    faces = np.asarray(faces, dtype=np.uint32)
    normals = calculate_normals(vertices, faces)
    colors = depth_colors(vertices[:, 2])
    return Mesh(vertices, faces, normals, colors)


def calculate_normals(vertices, faces):
    """Усредняет нормали граней с весом по площади."""
    triangles = vertices[faces]
    vectors = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], vectors)
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.where(lengths > 0, lengths, 1)[:, None]
    normals[lengths == 0] = (0, 0, 1)
    return normals


def depth_colors(values):
    """Кодирует относительную глубину цветом: синий → оранжевый."""
    span = np.ptp(values)
    t = (values - values.min()) / span if span else np.full_like(values, .5)
    rgb = np.column_stack((.15 + .8 * t, .45 + .25 * (1 - abs(2 * t - 1)),
                            .9 - .75 * t))
    return np.rint(rgb * 255).astype(np.uint8)


def write_ply(path, mesh):
    """Сохраняет геометрию и цвета в ASCII PLY 1.0."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write("comment Lab 3, variant 3; "
                     "X=column Y=height-1-row Z=depth\n")
        stream.write(f"element vertex {len(mesh.vertices)}\n")
        stream.write("property double x\nproperty double y\nproperty double z\n")
        stream.write("property uchar red\nproperty uchar green\n"
                     "property uchar blue\n")
        stream.write(f"element face {len(mesh.faces)}\n")
        stream.write("property list uchar int vertex_indices\nend_header\n")
        for v, c in zip(mesh.vertices, mesh.colors):
            stream.write(f"{v[0]:.17g} {v[1]:.17g} {v[2]:.17g} "
                         f"{c[0]} {c[1]} {c[2]}\n")
        for a, b, c in mesh.faces:
            stream.write(f"3 {a} {b} {c}\n")


class Viewer:
    """Окно GLFW и визуализация средствами OpenGL 2.1."""

    def __init__(self, mesh, title, yaw=25, pitch=-30, wireframe=False):
        import glfw
        from OpenGL import GL
        self.glfw, self.gl = glfw, GL
        self.yaw, self.pitch, self.zoom = yaw, pitch, 1.0
        self.wireframe, self.lighting = wireframe, True
        self.last_cursor = None
        # Центрирование и равномерное масштабирование только для отображения.
        center = (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0)) / 2
        radius = np.linalg.norm(mesh.vertices - center, axis=1).max()
        self.vertices = np.ascontiguousarray((mesh.vertices - center) / radius,
                                             dtype=np.float32)
        self.normals = np.ascontiguousarray(mesh.normals, dtype=np.float32)
        self.colors = np.ascontiguousarray(mesh.colors / 255, dtype=np.float32)
        self.faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
        if not glfw.init():
            raise RuntimeError("Не удалось инициализировать GLFW")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(1100, 760, title, None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Не удалось создать окно OpenGL 2.1")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_scroll_callback(self.window, self.on_scroll)
        glfw.set_cursor_pos_callback(self.window, self.on_cursor)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (.3, .3, .3, 1))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (.8, .8, .8, 1))
        GL.glEnable(GL.GL_LIGHT0)
        GL.glClearColor(.075, .09, .12, 1)

    def on_key(self, window, key, scancode, action, mods):
        g = self.glfw
        if action != g.PRESS:
            return
        if key == g.KEY_ESCAPE:
            g.set_window_should_close(window, True)
        elif key == g.KEY_W:
            self.wireframe = not self.wireframe
        elif key == g.KEY_L:
            self.lighting = not self.lighting
        elif key == g.KEY_R:
            self.yaw, self.pitch, self.zoom = 25, -30, 1.0

    def on_scroll(self, window, dx, dy):
        self.zoom = float(np.clip(self.zoom * .9 ** dy, .35, 4))

    def on_cursor(self, window, x, y):
        g = self.glfw
        if g.get_mouse_button(window, g.MOUSE_BUTTON_LEFT) == g.PRESS:
            if self.last_cursor:
                self.yaw += (x - self.last_cursor[0]) * .4
                self.pitch += (y - self.last_cursor[1]) * .4
        self.last_cursor = (x, y)

    def draw(self):
        gl = self.gl
        width, height = self.glfw.get_framebuffer_size(self.window)
        if width == 0 or height == 0:
            return
        gl.glViewport(0, 0, width, height)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadIdentity()
        near, far = .1, 30
        top = near * np.tan(np.radians(40) / 2)
        right = top * width / height
        gl.glFrustum(-right, right, -top, top, near, far)
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, (.3, .6, 1, 0))
        gl.glTranslatef(0, 0, -3.3 * self.zoom)
        gl.glRotatef(self.pitch, 1, 0, 0)
        gl.glRotatef(self.yaw, 0, 1, 0)
        if self.lighting:
            gl.glEnable(gl.GL_LIGHTING)
        else:
            gl.glDisable(gl.GL_LIGHTING)
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK,
                         gl.GL_LINE if self.wireframe else gl.GL_FILL)
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
        gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
        gl.glEnableClientState(gl.GL_COLOR_ARRAY)
        gl.glVertexPointer(3, gl.GL_FLOAT, 0, self.vertices)
        gl.glNormalPointer(gl.GL_FLOAT, 0, self.normals)
        gl.glColorPointer(3, gl.GL_FLOAT, 0, self.colors)
        gl.glDrawElements(gl.GL_TRIANGLES, self.faces.size,
                          gl.GL_UNSIGNED_INT, self.faces)
        gl.glDisableClientState(gl.GL_COLOR_ARRAY)
        gl.glDisableClientState(gl.GL_NORMAL_ARRAY)
        gl.glDisableClientState(gl.GL_VERTEX_ARRAY)

    def run(self, screenshot=None):
        g, gl = self.glfw, self.gl
        try:
            while not g.window_should_close(self.window):
                g.poll_events()
                self.draw()
                if screenshot:
                    from PIL import Image
                    gl.glFinish()
                    width, height = g.get_framebuffer_size(self.window)
                    gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
                    gl.glReadBuffer(gl.GL_BACK)
                    pixels = gl.glReadPixels(0, 0, width, height,
                                             gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
                    picture = Image.frombytes("RGB", (width, height), pixels)
                    screenshot.parent.mkdir(parents=True, exist_ok=True)
                    picture = picture.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                    picture.save(screenshot)
                    print(f"OpenGL: {gl.glGetString(gl.GL_VERSION).decode()}")
                    print(f"Renderer: {gl.glGetString(gl.GL_RENDERER).decode()}")
                    print(f"Снимок OpenGL: {screenshot}")
                    break
                g.swap_buffers(self.window)
                g.wait_events_timeout(.02)
        finally:
            g.destroy_window(self.window)
            g.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Исходная карта .dat")
    parser.add_argument("-o", "--output", type=Path, help="Выходной файл .ply")
    parser.add_argument("--no-view", action="store_true", help="Только экспорт")
    parser.add_argument("--screenshot", type=Path,
                        help="Сохранить кадр OpenGL и выйти")
    parser.add_argument("--yaw", type=float, default=25, help="Поворот вокруг Y")
    parser.add_argument("--pitch", type=float, default=-30,
                        help="Поворот вокруг X")
    parser.add_argument("--wireframe", action="store_true", help="Показ сетки")
    args = parser.parse_args()
    if args.no_view and args.screenshot:
        parser.error("--no-view несовместим с --screenshot")
    try:
        depth = read_depth_map(args.input)
        mesh = build_mesh(depth)
        output = args.output or args.input.with_suffix(".ply")
        if output.suffix.lower() != ".ply":
            raise ValueError("Выходной файл должен иметь расширение .ply")
        if output.resolve() == args.input.resolve():
            raise ValueError("Входной и выходной файлы должны различаться")
        write_ply(output, mesh)
        height, width = depth.shape
        print(f"Карта: {width} × {height}")
        print(f"Вершины: {len(mesh.vertices)}; треугольники: {len(mesh.faces)}")
        print(f"Глубина: {mesh.vertices[:, 2].min():.9f} … "
              f"{mesh.vertices[:, 2].max():.9f}")
        print(f"PLY: {output} ({output.stat().st_size} байт)")
        if not args.no_view:
            title = (f"Lab 3 | {args.input.name} | {width}x{height} | "
                     f"V={len(mesh.vertices)} F={len(mesh.faces)} | W L R Esc")
            viewer = Viewer(mesh, title, args.yaw, args.pitch, args.wireframe)
            viewer.run(args.screenshot)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
