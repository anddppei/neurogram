(() => {
  const tg = window.Telegram?.WebApp;
  tg?.ready();
  tg?.expand();
  const $ = (id) => document.getElementById(id);

  function callEndpoint(name) {
    return new Promise((resolve, reject) => {
      const call = tg?.Serverless?.call;
      if (typeof call !== 'function') {
        reject(new Error('Telegram Serverless API недоступен'));
        return;
      }
      call(name, {}, (error, result) => {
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
      $('model').textContent = status.modelStatus === 'ready' ? 'Готова' : 'Не подключена';
      $('trained').textContent = status.lastCycleAt
        ? new Date(status.lastCycleAt).toLocaleString()
        : '—';
      $('signal').textContent = status.lastSignal
        ? (status.lastSignal.direction === 1 ? 'LONG' : status.lastSignal.direction === -1 ? 'SHORT' : 'NEUTRAL')
        : 'Нет прогноза';
      $('health').textContent = status.status || 'Неизвестно';
      $('candles').textContent = String(status.candleCount ?? 0);
      $('forecasts').textContent = String(metrics.settledForecasts ?? 0);
      $('profit-factor').textContent = ratio(metrics.netProfitFactor);
      $('net-return').textContent = percent(metrics.compoundedNetReturn);
      $('message').textContent = status.message || 'Состояние обновлено.';
    } catch (error) {
      $('health').textContent = 'API недоступен';
      $('message').textContent = `Не удалось получить состояние: ${error.message}`;
    }
  }

  $('refresh').addEventListener('click', refresh);
  refresh();
})();
