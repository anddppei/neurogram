// TGCloud HTTP handler adapter. Confirm the exact TGCloud request/response contract at deploy time.
module.exports = async function statusHandler(req, res) {
  const payload = {
    symbol: "GRAMUSDT",
    status: "initializing",
    mode: "paper",
    real_orders_enabled: false,
    model_status: "Не обучена",
    last_training: null,
    last_signal: null,
    message: "NEUROGRAM API доступен; обучающий конвейер ещё не подключён."
  };
  if (req.method && req.method !== "GET") {
    res.statusCode = 405;
    return res.end(JSON.stringify({ error: "Method not allowed" }));
  }
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  res.statusCode = 200;
  res.end(JSON.stringify(payload));
};
