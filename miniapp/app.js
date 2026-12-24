(() => {
  const tg = window.Telegram?.WebApp;
  tg?.ready();
  tg?.expand();
  const apiBase = window.NEUROGRAM_API_URL || "";
  const $ = (id) => document.getElementById(id);
  async function refresh() {
    $("message").textContent = "Запрашиваем состояние системы…";
    if (!apiBase) {
      $("message").textContent = "API TGCloud ещё не подключён. Интерфейс работает в безопасном демонстрационном режиме.";
      $("health").textContent = "API не подключён";
      return;
    }
    try {
      const response = await fetch(apiBase.replace(/\/$/, "") + "/api/status", {
        headers: { "X-Telegram-Init-Data": tg?.initData || "" }
      });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      $("model").textContent = data.model_status || "Не обучена";
      $("trained").textContent = data.last_training || "—";
      $("signal").textContent = data.last_signal || "Нет данных";
      $("health").textContent = data.status || "Неизвестно";
      $("message").textContent = data.message || "Состояние обновлено.";
    } catch (error) {
      $("health").textContent = "Ошибка API";
      $("message").textContent = "Не удалось получить состояние: " + error.message;
    }
  }
  $("refresh").addEventListener("click", refresh);
  refresh();
})();
