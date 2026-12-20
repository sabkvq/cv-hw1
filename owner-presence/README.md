# Свой / чужой

Программа определяет, находится ли владелец перед камерой. [Веб-демо](https://sabkvq.space/face/) открывается по коду доступа.

[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) находит лица. [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) сравнивает каждое лицо с образцами владельца. Порог косинусного сходства по умолчанию — 0,5. Если хотя бы одно лицо совпадает 2 секунды подряд, программа сообщает о присутствии. Через 5 секунд без совпадений — об отсутствии.

## В браузере

Из папки `owner-presence`:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python presence.py download-models
python web.py
```

Откройте [localhost:8765](http://localhost:8765), введите код из терминала и включите камеру. Сделайте 5–15 снимков с разным освещением. В кадре должен быть один человек. Нажмите «Зарегистрировать владельца», затем «Начать тест».

Кадры обрабатываются на сервере. Снимки регистрации и признаки лица хранятся в `photos/` и `owner.npy`. Тестовые кадры не сохраняются. Регистрация общая для всех, у кого есть код. Не публикуйте его.

## В терминале

Положите фотографии в `photos/`. Если уже зарегистрировались через браузер на этой машине, пропустите первую команду.

```bash
python presence.py enroll photos
python presence.py run --preview
```

События `present` и `absent` выводятся в JSON. Для автоматизации скопируйте `config.example.json` в `config.json`, задайте команды и добавьте к запуску `--config config.json --execute`. Веб-версия команды не выполняет.

Проверка: `python -m unittest discover -s tests`. Это датчик присутствия, а не средство входа: фотография может обмануть модель.
