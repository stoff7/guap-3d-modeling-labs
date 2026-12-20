"""Модели отражения света для варианта 18: Ламберт, Фонг-Блинн, Торренс-Сперроу."""
import numpy as np


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        raise ValueError("Нулевой вектор направления недопустим")
    return vec / norm


def _color_vec(value, default=(1.0, 1.0, 1.0)) -> np.ndarray:
    arr = np.asarray(value if value is not None else default, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError("Цвет должен задаваться массивом из 3 чисел RGB")
    return np.clip(arr, 0.0, 1.0)


def lambert_shade(normals: np.ndarray, light_dir: np.ndarray, params: dict,
                  light_color: np.ndarray, light_intensity: float) -> np.ndarray:
    """Диффузная модель Ламберта: I = I_a + k_d * I_L * max(0, N·L)."""
    ka = float(params.get("ka", 0.12))
    kd = float(params.get("kd", 0.85))
    albedo = _color_vec(params.get("albedo", (0.72, 0.78, 0.88)))
    ndotl = np.clip(normals @ light_dir, 0.0, 1.0)[:, None]
    ambient = ka * albedo
    diffuse = kd * light_intensity * light_color[None, :] * albedo[None, :] * ndotl
    return np.clip(ambient[None, :] + diffuse, 0.0, 1.0)


def blinn_phong_shade(normals: np.ndarray, light_dir: np.ndarray,
                      view_dir: np.ndarray, params: dict,
                      light_color: np.ndarray, light_intensity: float) -> np.ndarray:
    """Модель Фонга-Блинна с половинным вектором H = normalize(L + V)."""
    ka = float(params.get("ka", 0.10))
    kd = float(params.get("kd", 0.65))
    ks = float(params.get("ks", 0.55))
    shininess = float(params.get("shininess", 48.0))
    albedo = _color_vec(params.get("albedo", (0.68, 0.76, 0.88)))
    spec_color = _color_vec(params.get("specular_color", (1.0, 1.0, 1.0)))

    ndotl = np.clip(normals @ light_dir, 0.0, 1.0)
    half_vec = _normalize(light_dir + view_dir)
    ndoth = np.clip(normals @ half_vec, 0.0, 1.0)
    spec = np.where(ndotl > 0.0, ks * np.power(ndoth, shininess), 0.0)

    ambient = ka * albedo
    diffuse = kd * albedo[None, :] * ndotl[:, None]
    specular = spec_color[None, :] * spec[:, None]
    return np.clip(
        ambient[None, :] + light_intensity * light_color[None, :] * (diffuse + specular),
        0.0,
        1.0,
    )


def torrance_sparrow_shade(normals: np.ndarray, light_dir: np.ndarray,
                           view_dir: np.ndarray, params: dict,
                           light_color: np.ndarray,
                           light_intensity: float) -> np.ndarray:
    """Микрогранная модель Торренса-Сперроу (Beckmann D, Schlick F, G)."""
    ka = float(params.get("ka", 0.08))
    kd = float(params.get("kd", 0.52))
    ks = float(params.get("ks", 0.75))
    roughness = float(np.clip(params.get("roughness", 0.28), 0.04, 1.0))
    f0 = float(np.clip(params.get("f0", 0.55), 0.02, 1.0))
    albedo = _color_vec(params.get("albedo", (0.76, 0.74, 0.70)))
    spec_color = _color_vec(params.get("specular_color", (1.0, 0.96, 0.90)))

    eps = 1e-6
    half_vec = _normalize(light_dir + view_dir)
    ndotl = np.clip(normals @ light_dir, 0.0, 1.0)
    ndotv = np.clip(normals @ view_dir, eps, 1.0)
    ndoth = np.clip(normals @ half_vec, eps, 1.0)
    vdoth = np.clip(float(np.dot(view_dir, half_vec)), eps, 1.0)

    # Распределение микрограней Бекмана (D).
    m2 = roughness * roughness
    ndoth2 = ndoth * ndoth
    ndoth4 = ndoth2 * ndoth2
    tan2 = (1.0 - ndoth2) / np.maximum(ndoth2, eps)
    d_term = np.exp(-tan2 / m2) / np.maximum(np.pi * m2 * ndoth4, eps)

    # Аппроксимация Френеля по Шлику (F).
    f_term = f0 + (1.0 - f0) * np.power(1.0 - vdoth, 5.0)

    # Геометрическое затенение Торренса-Сперроу (G).
    g1 = (2.0 * ndoth * ndotv) / vdoth
    g2 = (2.0 * ndoth * ndotl) / vdoth
    g_term = np.minimum(1.0, np.minimum(g1, g2))

    specular_brdf = (d_term * f_term * g_term) / np.maximum(4.0 * ndotl * ndotv, eps)
    specular_term = np.where(ndotl > 0.0, ks * specular_brdf * ndotl, 0.0)

    ambient = ka * albedo
    diffuse = kd * albedo[None, :] * ndotl[:, None] / np.pi
    specular = spec_color[None, :] * specular_term[:, None]
    # Нормировка диффузной составляющей сохраняет сопоставимую яркость кадров.
    diffuse_scaled = diffuse * np.pi
    return np.clip(
        ambient[None, :] + light_intensity * light_color[None, :] * (diffuse_scaled + specular),
        0.0,
        1.0,
    )


def evaluate_reflection(model_cfg: dict, light_cfg: dict,
                        normals: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
    """Выбирает модель отражения из JSON и вычисляет RGB-цвет каждой вершины."""
    model_type = str(model_cfg.get("type", "lambert")).lower().replace("-", "_")
    light_dir = _normalize(np.asarray(light_cfg.get("direction", [0.4, 0.5, 1.0]),
                                      dtype=np.float64))
    light_color = _color_vec(light_cfg.get("color", [1.0, 1.0, 1.0]))
    light_intensity = float(light_cfg.get("intensity", 1.0))

    if model_type == "lambert":
        return lambert_shade(normals, light_dir, model_cfg, light_color, light_intensity)
    if model_type in ("blinn_phong", "phong_blinn"):
        return blinn_phong_shade(normals, light_dir, view_dir, model_cfg,
                                 light_color, light_intensity)
    if model_type in ("torrance_sparrow", "cook_torrance"):
        return torrance_sparrow_shade(normals, light_dir, view_dir, model_cfg,
                                      light_color, light_intensity)
    raise ValueError(
        f"Неизвестная модель отражения '{model_cfg.get('type')}'. "
        "Доступны: lambert, blinn_phong, torrance_sparrow"
    )
