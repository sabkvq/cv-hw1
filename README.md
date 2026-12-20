# Компьютерное зрение

| Работа | Эксперимент | Результат |
|---|---|---|
| [ДЗ 1 · Классификация](hw1/classification.ipynb) | Каналы, глубина и активации в ResNet на 10 классах Tiny ImageNet | Accuracy на тесте 52,27% |
| [ДЗ 2 · Сегментация](hw2/segmentation.ipynb) | U-Net с нуля и с переносом энкодера | На валидации лучшая IoU — 0,502 у модели с нуля |
| [ДЗ 3 · Детекция](hw3/detection.ipynb) | Поиск кратеров: CNN и ResNet18 | AP50 на тесте — 4,46% и 13,84% соответственно |
| [Проект · Свой / чужой](owner-presence/) | Распознавание владельца по веб-камере | [Веб-демо по коду](https://sabkvq.space/face/) |

[Семинар по сегментации](hw2/seminar.ipynb) и ДЗ 2 используют общий модуль [moon.py](hw2/moon.py). ДЗ 3 выполнено по [семинару 4](https://github.com/physicorym/designing_neural_network_architectures_2026_01/tree/main/sem_04). Графики и выводы сохранены в ноутбуках.

## Запуск ДЗ

Python 3.12, PyTorch с CUDA. Для сегментации нужна поддержка BF16.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Распакуйте данные в корне репозитория. Запускайте каждый ноутбук из его папки в созданном окружении.

- [Tiny ImageNet](http://cs231n.stanford.edu/tiny-imagenet-200.zip) → `data/tiny-imagenet-200/`
- [Луна](https://disk.yandex.ru/d/bJ6-fjDlVZBNfQ) → `data/MOON_SEGMENTATION_BINARY/`
- [Кратеры](https://disk.yandex.ru/d/5zFukD3VU4qeaQ) → `data/craters/`

[Проект запускается отдельно](owner-presence/README.md) и не требует GPU.
