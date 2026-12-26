(() => {
  const tg = window.Telegram?.WebApp;
  tg?.ready();
  tg?.expand();
  const $ = (id) => document.getElementById(id);

  function callEndpoint(name, args = {}) {
    return new Promise((resolve, reject) => {
      if (typeof tg?.Serverless?.call !== 'function') {
        const error = new Error('Для загрузки данных откройте Mini App через Telegram. Прямая ссылка показывает только оболочку приложения.');
        error.code = 'TELEGRAM_CONTEXT_REQUIRED';
        reject(error);
        return;
      }
      tg.Serverless.call(name, args, (error, result) => {
        if (error) {
          const failure = new Error(error.message || 'Ошибка TGCloud endpoint');
          failure.code = error.code || error.status || null;
          reject(failure);
        } else resolve(result);
      });
    });
  }

  function showTelegramRequired() {
    $('model').textContent = 'Требуется Telegram';
    $('trained').textContent = '—';
    $('last-candle').textContent = '—';
    $('observation-age').textContent = '—';
    $('cycle-write').textContent = 'Данные защищены';
    $('export-oi').disabled = true;
    $('signal').textContent = 'Отключены · режим наблюдения';
    $('health').textContent = 'Нет Telegram initData';
    $('collection').textContent = 'Доступно в Telegram';
    $('candles').textContent = '—';
    $('observations').textContent = '—';
    $('open-interest-usd').textContent = '—';
    $('open-interest-age').textContent = '—';
    $('open-interest-recovery').textContent = '—';
    $('probability').textContent = '—';
    for (const id of [
      'settled-observations', 'pending-observations', 'directional-trades',
      'abstained-observations', 'net-win-rate', 'profit-factor',
      'mean-net-return', 'net-return-sum',
    ]) $(id).textContent = '—';
    $('message').textContent = 'Прямая ссылка открывает интерфейс, но Telegram Serverless не передаёт браузеру данные авторизации. Чтобы увидеть реальные показатели NEUROGRAM, откройте Mini App из меню бота в Telegram. Публичный доступ к базе не включён.';
  }

  const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(2)}%`;
  const ratio = (value) => value == null ? '—' : Number(value).toFixed(3);

  async function refresh() {
    $('message').textContent = 'Получаем состояние NEUROGRAM и paper-forward оценку…';
    try {
      const status = await callEndpoint('getStatus');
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
      const openInterest = status.marketDataCollections?.openInterest;
      $('open-interest-usd').textContent = openInterest?.openInterestUsd == null
        ? 'Нет данных'
        : `${Number(openInterest.openInterestUsd).toLocaleString('ru-RU', { maximumFractionDigits: 0 })} USD`;
      $('open-interest-age').textContent = openInterest?.ageMinutes == null
        ? (openInterest?.status === 'unavailable' ? 'Пока недоступно' : '—')
        : `${openInterest.ageMinutes} мин · ${openInterest.status === 'fresh' ? 'свежее' : 'устарело'}`;
      const recoveryStatus = openInterest?.recovery?.status || 'not_needed';
      const recoveryLabels = {
        not_needed: 'Не требуется',
        pending: 'Ожидает восстановления',
        completed: 'Восстановлено',
        stalled: 'Остановлено · требуется проверка',
      };
      $('open-interest-recovery').textContent = recoveryLabels[recoveryStatus] || 'Неизвестно';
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
      try {
        const paperMetrics = await callEndpoint('getPaperForwardMetrics');
        if (paperMetrics.status !== 'observational_only' || paperMetrics.realOrdersEnabled !== false) {
          throw new Error('Paper-forward metrics safety contract mismatch');
        }
        const paperModel = (paperMetrics.models || []).find(
          (item) => item.modelSha256 === status.lastInference?.modelSha256,
        );
        $('settled-observations').textContent = String(paperModel?.settledObservations ?? 0);
        $('pending-observations').textContent = String(paperModel?.pendingObservations ?? 0);
        $('directional-trades').textContent = String(paperModel?.directionalTrades ?? 0);
        $('abstained-observations').textContent = String(paperModel?.abstainedObservations ?? 0);
        $('net-win-rate').textContent = percent(paperModel?.netWinRate);
        $('profit-factor').textContent = ratio(paperModel?.netProfitFactor);
        $('mean-net-return').textContent = percent(paperModel?.meanNetReturn);
        $('net-return-sum').textContent = percent(paperModel?.netReturnSum);
        $('message').textContent = status.message || 'Состояние обновлено.';
      } catch (paperError) {
        for (const id of [
          'settled-observations', 'pending-observations', 'directional-trades',
          'abstained-observations', 'net-win-rate', 'profit-factor',
          'mean-net-return', 'net-return-sum',
        ]) $(id).textContent = '—';
        $('message').textContent = `${status.message || 'Состояние обновлено.'} Paper-forward временно недоступен: ${paperError.message}`;
      }
    } catch (error) {
      const message = String(error.message || '');
      if (error.code === 'TELEGRAM_CONTEXT_REQUIRED'
        || error.code === 401
        || error.code === '401'
        || /init.?data|unauthorized|401/i.test(message)) {
        showTelegramRequired();
        return;
      }
      $('model').textContent = 'Нет данных';
      $('health').textContent = 'API недоступен';
      $('collection').textContent = 'Нет данных';
      $('message').textContent = `Не удалось получить состояние: ${error.message}`;
    }
  }

  async function exportOpenInterestDataset() {
    const button = $('export-oi');
    button.disabled = true;
    button.textContent = 'Проверяем выравнивание OI…';
    $('oi-dataset-status').textContent = 'Проверяем целостность истории GRAMUSDT 15m…';
    try {
      const result = await callEndpoint('getOpenInterestResearchDataset', { includeCsv: true });
      const status = [
        `Совпадений по времени открытия: ${result.exactOpenTimeMatches ?? 0}`,
        `Максимальный непрерывный участок: ${result.longestContiguousRows ?? 0} / ${result.requiredContiguousRows ?? 3000}`,
        `Ревизий OI: ${result.openInterestRevisionRows ?? 0}`,
      ].join(' · ');
      if (!result.ready || !result.csv) {
        const reason = result.alignment === 'oi_matches_candle_close_time_review_required'
          ? 'Временные метки OI похожи на время закрытия свечи, а не открытия. Автоматический сдвиг запрещён; сначала нужно подтвердить семантику временных меток.'
          : result.alignment === 'ambiguous_timestamp_alignment'
            ? 'Семантика временных меток неоднозначна; выгрузка заблокирована до проверки.'
            : 'Нужны 3 000 последовательных точек без пропусков и с точным совпадением временных меток.';
        $('oi-dataset-status').textContent = `${status}. ${reason}`;
        return;
      }
      const blob = new Blob([result.csv], { type: 'text/csv;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'gramusdt_15m_with_oi.csv';
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      $('oi-dataset-status').textContent = `Датасет выгружен: ${result.exportedRows} строк, ${result.startOpenTime} — ${result.endOpenTime}. ${status}`;
    } catch (error) {
      $('oi-dataset-status').textContent = `Не удалось проверить/выгрузить датасет: ${error.message}`;
    } finally {
      button.disabled = false;
      button.textContent = 'Проверить и выгрузить датасет OI';
    }
  }

  $('refresh').addEventListener('click', refresh);
  $('export-oi').addEventListener('click', exportOpenInterestDataset);
  refresh();
})();
