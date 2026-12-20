"""ЛР №4, вариант 18 (Лисицин С. Т.): карта глубины -> JSON -> BMP + PLY/OBJ/STL."""
import argparse
import json
from pathlib import Path
import sys

from exporters import export_mesh
from geometry import build_surface_mesh, load_depth_map
from renderer import render_surface, write_bmp


def load_config(config_path: Path) -> dict:
    """Загружает и проверяет минимальный состав JSON-конфигурации."""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    for section in ("input", "output", "reflection_model", "light", "camera"):
        if section not in data:
            raise ValueError(f"В JSON отсутствует обязательная секция '{section}'")
    return data


def resolve_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p).resolve()


def run_pipeline(config_path: Path) -> dict:
    cfg = load_config(config_path)
    base_dir = Path.cwd()

    input_cfg = cfg["input"]
    output_cfg = cfg["output"]
    in_path = resolve_path(base_dir, input_cfg["file_name"])
    depth = load_depth_map(in_path)
    mesh = build_surface_mesh(depth, skip_zero=bool(input_cfg.get("skip_zero", True)))

    mesh_out = resolve_path(base_dir, output_cfg["file_name"])
    mesh_fmt = str(output_cfg.get("format", mesh_out.suffix.lstrip(".")))
    export_mesh(mesh_out, mesh_fmt, mesh)

    image = render_surface(mesh, cfg["reflection_model"], cfg["light"], cfg["camera"])
    bmp_name = output_cfg.get("image_file", "output/render.bmp")
    bmp_out = resolve_path(base_dir, bmp_name)
    write_bmp(bmp_out, image)

    return {
        "input": str(in_path),
        "width": mesh.width,
        "height": mesh.height,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.faces),
        "mesh_file": str(mesh_out),
        "mesh_format": mesh_fmt,
        "mesh_bytes": mesh_out.stat().st_size,
        "bmp_file": str(bmp_out),
        "bmp_bytes": bmp_out.stat().st_size,
        "image_size": [int(image.shape[1]), int(image.shape[0])],
        "model": cfg["reflection_model"].get("type"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Путь к JSON-файлу конфигурации")
    args = parser.parse_args()
    try:
        info = run_pipeline(args.config)
        print(
            f"Карта: {info['width']}x{info['height']} | "
            f"V={info['vertices']} F={info['faces']}"
        )
        print(f"Модель: {info['model']}")
        print(f"Экспорт ({info['mesh_format'].upper()}): "
              f"{info['mesh_file']} ({info['mesh_bytes']} байт)")
        print(f"BMP: {info['bmp_file']} "
              f"({info['image_size'][0]}x{info['image_size'][1]}, "
              f"{info['bmp_bytes']} байт)")
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
