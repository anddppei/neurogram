# Архитектура НЕЙРОГРАМ

## Поток данных

OKX public GRAM-USDT-SWAP candles → validation/deduplication → causal features → chronological dataset → GRU classifier → validation → untouched test → paper simulation → experiment registry → Telegram Mini App.

## Разделение компонентов

- Python research core отвечает за историю, признаки, обучение и воспроизводимую оценку.
- TGCloud handlers предоставляют интерфейс Telegram и HTTP API.
- TGCloud scheduled tasks запускают сбор/обновление данных и исследовательские задачи.
- Mini App показывает только серверное состояние; торговых ключей в клиенте нет.

## Контракт безопасности

- Везде фиксирован символ GRAMUSDT; запросы с иным символом должны завершаться ошибкой.
- Никаких приватных Binance endpoints.
- В первой версии нет функции создания/отмены ордеров.
- Telegram initData нужно валидировать на сервере до добавления пользовательских действий.
- Секреты хранятся только в TGCloud environment variables, не в Git.
- Перед включением scheduled tasks проверить защиту от параллельных запусков и идемпотентность.

## TGCloud deployment

После подключения репозитория в TGCloud сопоставить:
- `miniapp/` с размещением Telegram Mini App;
- `tgcloud/handlers/status.js` с HTTP endpoint статуса;
- `tgcloud/handlers/telegram.js` с Telegram webhook;
- `tgcloud/tasks/gramResearch.js` с расписанием исследовательской задачи.

Это стартовые адаптеры. Точный формат экспорта, маршрутизации, хранилища и расписаний должен соответствовать активной версии TGCloud в аккаунте.
