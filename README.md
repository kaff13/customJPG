# Hadamard QCodec

Кодек RGB8-изображений без потерь. Сохраняет приближённую WHT-базу и точный
остаток; CNN/QNN выбирает вероятности для арифметического кодирования остатка.
Восстанавливаются RGB-пиксели, байты исходного PNG и метаданные не сохраняются.

## Установка

Python **3.11 или 3.12**, команды из корня репозитория:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

В Windows PowerShell активация: `.venv\Scripts\Activate.ps1`.
Готовые модели включены в пакет; для использования кодека PyTorch не нужен.

## Использование

Вход — однокадровый RGB PNG, 8 бит на канал.

```sh
qcodec compress input.png image.qhn
qcodec decompress image.qhn restored.png
qcodec inspect image.qhn
qcodec verify image.qhn --original input.png
```

`inspect` показывает состав архива, `verify` проверяет точность восстановления.
Для замены выходного файла добавьте `--force`.

| Метод сжатия | Формат | Остаток |
|---|---|---|
| `--method qnn32` (по умолчанию) | `.qhn` | QNN-32 + арифметический кодер |
| `--method cnn32` или `cnn16` | `.qhn` | CNN + арифметический кодер |
| `--method table` | `.qhp` | Таблицы + арифметический кодер |
| `--method hybrid` | `.qhy` | zstd |

База: WHT 8×8, quality=100, RLE+Huffman. Команда распаковки общая.
Модель по умолчанию встроена в архив. С `--external-model` она хранится отдельно;
готовые веса декодер находит в пакете. Список: `qcodec models`.
Другую модель выбирают через `--model qnn32_s20261203` или `--model PATH`.
Для внешней собственной модели при распаковке нужен тот же файл модели.

## Что где лежит

| Путь | Содержимое |
|---|---|
| `src/qcodec/` | Кодек, форматы, арифметика, CNN/QNN и CLI |
| `src/qcodec/models/` | 9 готовых сетей, 3 таблицы и каталог моделей |
| `src/qcodec/training/` | Подготовка данных, обучение, экспорт и оценка |
| `models/checkpoints/` | 9 выбранных Float32-checkpoint для повторного экспорта |
| `configs/training.json` | Настройки обучения |
| `scripts/benchmark.py` | Сравнение размеров архивов и проверка восстановления |
| `pyproject.toml` | Зависимости и установка |

## Обучение

Три архитектуры × три seed; исходный рецепт: DIV2K 700 train / 100 validation,
фиксированные кропы 256×256, 20 эпох, batch 8, AdamW. Для нового обучения укажите
папку `DIV2K_train_HR` с 800 исходными PNG:

```sh
python -m pip install '.[train]'
python -m qcodec.training.prepare --images /path/to/DIV2K_train_HR
python -m qcodec.training.train
```

Подготовка воспроизводит разбиение и кропы по seed 20261202. Данные и новые
результаты создаются в `runs/`. Trainer сохраняет best/last, историю и готовую
модель `.qnc`/`.qqn`; продолжение запуска — `--resume`.

Оценка экспортированной модели и новый benchmark:

```sh
python -m qcodec.training.evaluate --model runs/training/qnn32_s20261202/model.qqn --output runs/validation.json
python scripts/benchmark.py --images /path/to/kodak --output runs/kodak.jsonl
```
