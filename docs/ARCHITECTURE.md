# Архитектура НЕЙРОГРАМ

## Исследовательский и paper-поток

OKX public `GRAM-USDT-SWAP` candles → проверка подтверждённого закрытия → SHA-256 и неизменяемый журнал свечей → (после отдельного parity-tested model export) прогноз GRAMUSDT 15m → append-only shadow events → расчёт метрик → Telegram Mini App.

## Разделение компонентов

- Python research core отвечает за исторические данные, признаки, обучение и воспроизводимую оценку.
- `tgcloud/schema.js` объявляет SQLite-таблицы свечей, прогнозов, событий и запусков.
- `tgcloud/lib/okx.js` получает только закрытые OKX 15m свечи и сохраняет исходный payload с SHA-256.
- `tgcloud/lib/shadowStore.js` обеспечивает идемпотентную запись свечей и append-only settlement events.
- `tgcloud/tasks/gramResearch.js` запускается по расписанию каждые 15 минут UTC, записывает новые свечи и проверяет созревшие shadow-прогнозы.
- `tgcloud/endpoints/` отдаёт состояние и агрегированные метрики Mini App через встроенную проверку Telegram init data.
- `tgcloud/handlers/message.js` обрабатывает команды бота.
- `miniapp/` показывает только данные серверных endpoints; клиент не принимает торговые решения.

## Текущая граница готовности

Сбор и постоянное хранение закрытых свечей реализованы в TGCloud runtime. Settlement уже записанных прогнозов реализован, но новые прогнозы пока не создаются: PyTorch `model.pt` нельзя загрузить напрямую в JavaScript isolate. До экспорта модели и parity-тестов поле `forecastGeneration` остаётся disabled. В текущем этапе нет заявлений о paper-forward результатах или работающем Champion.

## Контракт безопасности

- Везде фиксирован символ GRAMUSDT и интервал 15m.
- Только публичные OKX endpoints; никаких приватных торговых endpoints и ключей.
- Paper-only: код не отправляет ордера.
- Mini App endpoints вызываются только через Telegram Serverless API с проверенным init data.
- Свечи хранятся по детерминированному ID; изменение ранее записанного source hash останавливает цикл.
- Settlement event имеет детерминированный ID и записывается до обновления projection-статуса прогноза.
- Никакой автоматической активации Champion; новый кандидат требует независимой проспективной оценки.

## TGCloud deployment

`tgcloud.jsonc` задаёт static source `miniapp/` и расписание `gramResearch` каждые 15 минут UTC. Код и расписание публикуются через `npx tgcloud push`; схема базы применяется отдельной командой `npx tgcloud migrate --safe`.

GitHub Actions workflow `.github/workflows/deploy-tgcloud.yml` подготовлен для автоматического деплоя после добавления repository secret `TGCLOUD_TOKEN`. До настройки секрета workflow безопасно пропускает деплой. Само наличие файлов в GitHub не означает, что код уже развёрнут в Telegram Serverless.
