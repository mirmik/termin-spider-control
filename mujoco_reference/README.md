# Эталон MuJoCo для физики Termin

Снимок восьмиконечного паука из `Scenes/Main.scene` на ревизии `b2ccb29`. В [отчёте](baseline/report.md) сохранены условия эксперимента, графики и команды для всей серии. Рядом лежат исходные трассы обоих движков для сравнения с будущими сборками Termin.

## Быстрая проверка сборки Termin

Из корня проекта запустите посадку, стойку и движение бедра с шагом 1 мс. Нужен собранный SDK в соседнем checkout Termin.

```bash
../termin/sdk/bin/termin_python mujoco_reference/run.py termin /tmp/spider-termin.npz --dt .001
```

Для сравнения новой трассы с сохранёнными эталонами тот же интерпретатор может вывести конечную высоту корпуса и максимальное горизонтальное смещение центра стопы после первой секунды.

```bash
../termin/sdk/bin/termin_python - <<'PY'
import numpy as np

for path in (
    "/tmp/spider-termin.npz",
    "mujoco_reference/baseline/termin-1ms.npz",
    "mujoco_reference/baseline/mujoco-1ms.npz",
    "mujoco_reference/baseline/mujoco-1ms-noslip.npz",
):
    with np.load(path) as run:
        feet = run["feet"][run["t"] >= 1, :, :2]
        drift_mm = 1000 * np.linalg.norm(feet - feet[0], axis=-1).max()
        print(f'{path}    z={run["body"][-1, 2]:.5f} м    смещение={drift_mm:.3f} мм')
PY
```

## Запуск MuJoCo

Для MuJoCo используйте отдельное окружение CPython 3.11. Команды выполняются из корня проекта.

```bash
python3.11 -m venv /tmp/spider-mujoco-venv
source /tmp/spider-mujoco-venv/bin/activate
python -m pip install -r mujoco_reference/requirements.txt
python mujoco_reference/run.py mujoco /tmp/spider-mujoco.npz --dt .001 --noslip-iterations 10
python -m mujoco.viewer --mjcf=mujoco_reference/spider.xml
```

Для основной серии с обычным трением опустите параметр `--noslip-iterations 10`. Чтобы сверить текущую морфологию со снимком, экспортируйте сцену во временный файл.

```bash
python mujoco_reference/export_model.py --output /tmp/spider-current.xml
diff -u mujoco_reference/spider.xml /tmp/spider-current.xml
```
