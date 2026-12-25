# НЕЙРОГРАМ · NEUROGRAM

Адаптивная исследовательская система машинного обучения для **GRAMUSDT** с Telegram-ботом и Telegram Mini App. Исходный код хранится в GitHub; серверные обработчики, фоновые задачи и Mini App рассчитаны на размещение в TGCloud.

> Первая версия — research + paper trading. Реальные ордера не реализованы. Приватные торговые ключи не нужны.

## ML pipeline

1. Получение публичных OKX swap-свечей GRAM-USDT-SWAP для GRAMUSDT, интервал 15m. Базовое окно исследования — 190 дней; фактическое покрытие фиксируется в манифесте каждого запуска и зависит от доступной истории OKX.
2. Расчёт только каузальных OHLCV-признаков.
3. Формирование меток движения на горизонте четырёх свечей.
4. Хронологическое разбиение 70/15/15 с purge-зазором по горизонту метки.
5. Нормализация обучается только на train; validation выбирает эпоху early stopping.
6. Test используется только для финальной независимой оценки.
7. Сохранение модели, параметров нормализации и отчёта эксперимента.

## Жёсткие ограничения

- Только GRAMUSDT и 15m.
- Только публичные данные; никаких торговых ключей.
- Paper-only: код не отправляет ордера.
- Нет случайного перемешивания временных рядов.
- Holdout/test не участвует в подборе.
- Новый чемпион не активируется автоматически: кандидат требует отдельной проверки и paper-forward.

## Команды исследовательского ядра

Требуется Python 3.11+:

```bash
pip install -e ".[dev]"
neurogram data download --days 190 --source okx
neurogram train
neurogram report
```

Артефакты эксперимента создаются в `artifacts/current/`: `model.pt` и `experiment.json`.

## Компоненты

- `src/neurogram/` — ML-ядро, загрузка данных и CLI.
- `tests/` — проверки ограничений, признаков, разбиения и paper-метрик.
- `tgcloud/schema.js` — постоянная SQLite-схема журнала свечей, прогнозов, событий и циклов.
- `tgcloud/lib/` — получение закрытых OKX-свечей и идемпотентный журнал.
- `tgcloud/tasks/gramResearch.js` — цикл сбора данных и расчёта уже записанных paper-прогнозов каждые 15 минут.
- `tgcloud/endpoints/` — Mini App endpoints статуса и paper-метрик.
- `tgcloud/handlers/message.js` — команды Telegram-бота.
- `miniapp/` — Telegram Mini App.
- `docs/` — архитектура и политика обучения.

## Experimental PPO research (isolated, optional)

An experimental Gymnasium/PPO module is available separately from the production GRU observation path. It is restricted to GRAMUSDT 15m and uses a 1x-exposure long/flat/short simulator with explicit per-side fees and slippage. It has no exchange client, wallet, API keys, order routing, or TGCloud deployment path.

Install the optional dependencies and prepare a closed-candle CSV from the existing OKX data command:

```bash
pip install -e ".[rl]"
neurogram data download --days 190 --source okx
neurogram ppo-research --data data/gramusdt_15m.csv --timesteps 50000 --seed 42
```

The PPO experiment trains on the first chronological 70%, validates on the following 15%, and excludes the final 15% before feature engineering because the historical holdout is retired. The scaler is fit on training rows only. Validation is an exploratory paper metric, not a promotion gate. Use multiple seeds and prospective paper-forward evidence before drawing conclusions. PPO is not enabled by default and is never loaded by TGCloud.

## Развёртывание

Для автоматического деплоя откройте @BotFather → бот → Serverless → CLI Access, получите CLI access token и сохраните его в GitHub repository secret с именем `TGCLOUD_TOKEN`. Workflow `.github/workflows/deploy-tgcloud.yml` затем публикует Mini App, модули и расписание, применяет только безопасные аддитивные миграции и запускает smoke-test. До добавления секрета деплой пропускается. Наличие файлов в GitHub само по себе не означает, что приложение уже развёрнуто.
