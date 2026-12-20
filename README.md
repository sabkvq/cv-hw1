# Компьютерное зрение · три домашние работы и проект

[Материалы курса](https://github.com/physicorym/designing_neural_network_architectures_2026_01). Ноутбуки содержат код, журналы обучения, графики и интерпретацию. Для просмотра не нужно запускать обучение.

| Работа | Задача | Результат |
|---|---|---|
| [ДЗ 1](homework_resnet18_clean.ipynb) | Влияние каналов, глубины и активации на классификацию 10 классов Tiny ImageNet | Accuracy на test 52,27%, 750 примеров |
| [Семинар 3](seminar_03_moon.ipynb) | Сравнение компактной U-Net и U-Net с ResNet18 | IoU на validation 0,4732 и 0,4839 |
| [ДЗ 2](homework_02_segmentation.ipynb) | Классификатор 128×128 и перенос энкодера в U-Net | Лучшая U-Net обучена с нуля: IoU 0,5019, Dice 0,6683 |
| [ДЗ 3](homework_03_detection.ipynb) | Детекция кратеров по материалам sem_04, две модели с общей якорной головой | AP50 на test 0,0446 (CNN) и 0,1384 (ResNet18) |

В ДЗ 1 пройдено 9 запусков по 20 эпох и 30 эпох финального обучения. Базовая модель и 3.1-B — один запуск. В ДЗ 2 точность классификатора на validation составила 51,1%; разбиение и разрешение отличаются от ДЗ 1. В ДЗ 3 на validation победила CNN, а на test — ResNet18. Оба результата детекции низкие; разбор ограничений приведён в ноутбуке.

## Повторный запуск

Проверено на Python 3.12, GeForce RTX 3070 Laptop 8 ГБ. Для ДЗ 2 и семинара нужен GPU с BF16. Запускать по одному ноутбуку из корня проекта. Веса ImageNet для ResNet18 при первом запуске скачиваются через torchvision.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cv.txt --extra-index-url https://download.pytorch.org/whl/cu124
jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=-1 --output repeated.ipynb homework_02_segmentation.ipynb
```

Распаковать [Tiny ImageNet](http://cs231n.stanford.edu/tiny-imagenet-200.zip), [Луну](https://disk.yandex.ru/d/bJ6-fjDlVZBNfQ) и [кратеры](https://disk.yandex.ru/d/5zFukD3VU4qeaQ) так:

```text
data/tiny-imagenet-200/{train,val,words.txt,wnids.txt}
data/MOON_SEGMENTATION_BINARY/images/{render,ground}
craters/{train,valid,test}/{images,labels}
```

Для Tiny ImageNet достаточно первых десяти классов по сортировке wnid. Размеченные данные из train делятся стратифицированно. ДЗ 1 использует 70/15/15, ДЗ 2 — 80/20 с официальной val в резерве. Для Луны 800/200 пар, для кратеров 98/26/19 изображений. Метрики разных разбиений напрямую не сравниваются.

Архив весов поставляется отдельно: Final.pth — state_dict финальной модели ДЗ 1; runs/*/*/best.pt — словари с ключами model, epoch, config и val для ДЗ 2. Наборы данных не включены.

## Отдельный проект · [Распознавание владельца](owner-presence/README.md)

[Веб-демо](https://sabkvq.space/face/) по коду доступа. YuNet находит лица, SFace сравнивает их с образцами владельца. Проект запускается отдельно от учебных ноутбуков. Личные фотографии и биометрические шаблоны не включены.
