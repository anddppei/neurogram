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
  const number = (value) => value == null ? '—' : Number(value).toLocaleString('ru-RU');

  function renderPaperForward(result) {
    const models = Array.isArray(result?.models) ? result.models : [];
    const latest = models.reduce((best, item) =>
      !best || Date.parse(item.lastEntryTime || 0) > Date.parse(best.lastEntryTime || 0) ? item : best, null);
    $('pf-observations').textContent = number(latest?.observations);
    $('pf-settled').textContent = number(latest?.settledObservations);
    $('pf-trades').textContent = number(latest?.directionalTrades);
    $('pf-factor').textContent = ratio(latest?.netProfitFactor);
    $('pf-mean').textContent = percent(latest?.meanNetReturn);
    $('pf-sum').textContent = percent(latest?.netReturnSum);
    $('pf-meta').textContent = latest
      ? `Модель ${latest.modelSha256.slice(0, 12)}… · ${latest.firstEntryTime} — ${latest.lastEntryTime} · pending: ${latest.pendingObservations} · abstain: ${latest.abstainedObservations}`
      : 'Пока нет наблюдений для оценки. Метрики появятся после закрытия 60-минутного горизонта.';
  }

  async function refresh() {
    $('message').textContent = 'Получаем состояние NEUROGRAM…';
    try {
      const [status, legacy] = await Promise.all([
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
      $('forecasts').textContent = String(legacy.settledForecasts ?? 0);
      $('profit-factor').textContent = ratio(legacy.netProfitFactor);
      $('net-return').textContent = percent(legacy.compoundedNetReturn);
      try {
        const paperForward = await callEndpoint('getPaperForwardMetrics');
        renderPaperForward(paperForward);
      } catch (error) {
        $('pf-meta').textContent = `Paper-forward endpoint пока недоступен: ${error.message}`;
      }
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
