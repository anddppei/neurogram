(() => {
  const tg = window.Telegram?.WebApp;
  tg?.ready();
  tg?.expand();
  const $ = (id) => document.getElementById(id);

  function callEndpoint(name) {
    return new Promise((resolve, reject) => {
      if (typeof tg?.Serverless?.call !== 'function') {
        reject(new Error('Telegram Serverless API недоступен'));
        return;
      }
      tg.Serverless.call(name, {}, (error, result) => {
        if (error) reject(new Error(error.message || 'Ошибка TGCloud endpoint'));
        else resolve(result);
      });
    });
  }

  const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(2)}%`;
  const ratio = (value) => value == null ? '—' : Number(value).toFixed(3);

  async function refresh() {
    $('message').textContent = 'Получаем состояние NEUROGRAM…';
    try {
      const [status, metrics] = await Promise.all([
        callEndpoint('getStatus'),
        callEndpoint('getShadowMetrics'),
      ]);
      $('model').textContent = status.modelStatus === 'observation_active'
        ? 'Подключена'
        : status.modelStatus === 'observation_stale'
          ? 'Подключена · наблюдение устарело'
          : status.modelStatus === 'deployed_waiting_for_first_inference'
            ? 'Подключена · запуск ожидается'
            : 'Не подключена';
      $('trained').textContent = status.lastCycleAt
        ? new Date(status.lastCycleAt).toLocaleString()
        : '—';
      $('last-candle').textContent = status.latestClosedCandle
        ? new Date(status.latestClosedCandle).toLocaleString()
        : '—';
      $('observation-age').textContent = status.observationAgeMinutes == null
        ? '—'
        : `${status.observationAgeMinutes} мин · ${status.observationFresh ? 'свежее' : 'устарело'}`;
      const cycle = status.lastCycle;
      $('cycle-write').textContent = !cycle ? 'Нет данных'
        : cycle.status === 'failed' ? `Ошибка: ${cycle.error || 'без описания'}`
          : cycle.inferenceObservationInserted === true ? 'Новое наблюдение записано'
            : cycle.inferenceObservationInserted === false ? 'Наблюдение уже существовало'
              : 'Цикл завершён';
      $('signal').textContent = 'Отключены · режим наблюдения';
      $('observations').textContent = String(status.inferenceObservationCount ?? 0);
      $('probability').textContent = status.lastInference
        ? percent(status.lastInference.probabilityUp)
        : '—';
      const inferenceLabels = {
        observation_active: 'Активен',
        observation_stale: 'Устарело · требуется проверка цикла',
        data_collection_active: 'Ожидает первого наблюдения',
        cycle_failed: 'Нет нового результата · ошибка цикла',
        awaiting_first_successful_cycle: 'Ожидание запуска',
      };
      const collectionLabels = {
        data_collection_active: 'Активен',
        collection_cycle_failed: 'Ошибка цикла',
        awaiting_first_successful_cycle: 'Ожидание',
      };
      $('health').textContent = inferenceLabels[status.status] || 'Неизвестно';
      $('collection').textContent = collectionLabels[status.collectionStatus] || 'Неизвестно';
      $('candles').textContent = String(status.candleCount ?? 0);
      $('forecasts').textContent = String(metrics.settledForecasts ?? 0);
      $('profit-factor').textContent = ratio(metrics.netProfitFactor);
      $('net-return').textContent = percent(metrics.compoundedNetReturn);
      $('message').textContent = status.message || 'Состояние обновлено.';
    } catch (error) {
      $('model').textContent = 'Нет данных';
      $('health').textContent = 'API недоступен';
      $('collection').textContent = 'Нет данных';
      $('message').textContent = `Не удалось получить состояние: ${error.message}`;
    }
  }

  $('refresh').addEventListener('click', refresh);
  refresh();
})();
