import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { runInNewContext } from 'node:vm';
import test from 'node:test';

const appSource = await readFile(new URL('../miniapp/app.js', import.meta.url), 'utf8');

test('Mini App keeps status diagnostics visible when paper-forward metrics are unavailable', async () => {
  const elements = new Map();
  const element = (id) => {
    if (!elements.has(id)) elements.set(id, { textContent: '', addEventListener() {} });
    return elements.get(id);
  };
  const status = {
    modelStatus: 'observation_active',
    lastCycleAt: '2026-12-26T15:00:00.000Z',
    latestClosedCandle: '2026-12-26T15:00:00.000Z',
    observationAgeMinutes: 1,
    observationFresh: true,
    lastCycle: { status: 'completed', inferenceObservationInserted: true },
    inferenceObservationCount: 12,
    lastInference: { probabilityUp: 0.62, modelSha256: 'a'.repeat(64) },
    status: 'observation_active',
    collectionStatus: 'data_collection_active',
    candleCount: 18239,
    marketDataCollections: { openInterest: { status: 'fresh', sampleCount: 10, openInterestUsd: 987654, ageMinutes: 15, recovery: { status: 'stalled' } } },
    message: 'Статус получен',
  };
  const window = {
    Telegram: {
      WebApp: {
        ready() {},
        expand() {},
        Serverless: {
          call(name, _args, callback) {
            if (name === 'getStatus') callback(null, status);
            else callback({ message: 'metrics endpoint unavailable' });
          },
        },
      },
    },
  };
  const document = { getElementById: element };

  runInNewContext(appSource, { window, document, Date, Promise, String, Number, Error });
  await delay(0);

  assert.equal(element('model').textContent, 'Подключена');
  assert.equal(element('health').textContent, 'Активен');
  assert.equal(element('candles').textContent, '18239');
  assert.equal(element('observations').textContent, '12');
  assert.match(element('open-interest-usd').textContent, /987\s?654 USD/);
  assert.match(element('open-interest-age').textContent, /15 мин · свежее/);
  assert.equal(element('open-interest-recovery').textContent, 'Остановлено · требуется проверка');
  assert.equal(element('settled-observations').textContent, '—');
  assert.match(element('message').textContent, /Paper-forward временно недоступен/);
  assert.match(element('message').textContent, /metrics endpoint unavailable/);
});
