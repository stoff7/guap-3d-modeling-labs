# Лабораторные работы №3 и №4 — Моделирование трёхмерных сцен и ВР

Студент: **С. Т. Лисицин**, группа **4328**, ГУАП, кафедра № 42.

## Структура репозитория

- `lr3/` — лабораторная работа №3 (вариант 3: Python, OpenGL, экспорт в ASCII PLY, карта `DepthMap_3.dat`).
- `lr4/` — лабораторная работа №4 (вариант 18: Python, JSON-конфигурация, модели отражения **Ламберта**, **Фонга-Блинна**, **Торренса-Сперроу**, вывод в **24-bit BMP**, экспорт оболочки в **PLY**, **OBJ**, **STL**, карта `DepthMap_18.dat` и тестовая сфера `DepthMap_Test.dat`).

## Быстрый запуск ЛР №4

```sh
cd lr4
python3 -m pip install -r requirements.txt
python3 main.py configs/lambert.json
python3 main.py configs/blinn_phong.json
python3 main.py configs/torrance_sparrow.json
python3 main.py configs/test_sphere_ts.json
```

Автоматическая проверка чтения карты, экспорта трёх форматов, моделей отражения и заголовков BMP:

```sh
python3 verify.py
```

Независимая проверка импорта в Blender:

```sh
blender -b --factory-startup --python tools/check_blender.py
```
