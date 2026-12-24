# НЕЙРОГРАМ · NEUROGRAM

Адаптивная исследовательская система машинного обучения для **GRAMUSDT** с Telegram-ботом и Telegram Mini App. Исходный код хранится в GitHub; серверные обработчики, фоновые задачи и Mini App рассчитаны на размещение в TGCloud.

> Режим первой версии — research + paper trading. Реальные ордера не реализованы. Приватные торговые ключи не нужны.

## Компоненты

- **Data pipeline (Python):** загрузка публичных Binance USDⓈ-M Futures klines, проверка и сохранение свечей.
- **Feature engine:** только каузальные признаки OHLCV, доходности, EMA, RSI, ATR и волатильность.
- **Neural model:** базовая GRU-модель вероятности движения на заданном горизонте.
- **Evaluation:** хронологические train/validation/test, комиссии, проскальзывание, метрики и paper simulation.
- **Telegram bot + Mini App:** интерфейс состояния, ручного запуска сканирования, сигналов и отчётов.
- **TGCloud:** HTTP handlers и scheduled tasks. Деплой подключается к этому репозиторию в TGCloud.

## Жёсткие ограничения

1. Разрешён только символ `GRAMUSDT`; проверка выполняется в конфигурации и data-клиенте.
2. Таймфрейм MVP — 15m.
3. Только публичные рыночные данные; никаких API-ключей для торговли.
4. Реальные ордера отсутствуют.
5. Никаких случайных shuffle-разбиений временных рядов.
6. Holdout не используется для подбора гиперпараметров.
7. Новый чемпион не активируется без прохождения независимой проверки и paper-forward.

## Локальный запуск исследовательского ядра

Требуется Python 3.11+.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\\Scripts\\activate
pip install -e ".[dev]"
neurogram data download --days 180
neurogram train
neurogram report
```

## Структура

```text
src/neurogram/       ML-ядро и CLI
configs/             конфигурация только GRAMUSDT
tests/               тесты ограничений и признаков
tgcloud/handlers/    HTTP API и Telegram webhook
tgcloud/tasks/       фоновые задачи
miniapp/             Telegram Mini App
docs/                архитектура и методология
.github/workflows/   CI
```

## Переменные окружения

Скопируйте `.env.example` в локальный `.env`. Не коммитьте токены и секреты. В TGCloud задавайте переменные через настройки проекта.

## Текущий статус

Bootstrap / MVP foundation. Перед реальным развёртыванием нужно подключить проект к TGCloud, задать Telegram bot token и Mini App URL, проверить формат HTTP request/response, расписание задач и persistent storage TGCloud. Никаких торговых действий система не выполняет.
