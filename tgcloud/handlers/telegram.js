// Telegram webhook scaffold. No trading actions are available in this handler.
module.exports = async function telegramWebhook(req, res) {
  if (req.method && req.method !== "POST") {
    res.statusCode = 405;
    return res.end("Method not allowed");
  }
  let body = req.body;
  if (!body && typeof req.on === "function") {
    body = await new Promise((resolve, reject) => {
      let raw = "";
      req.on("data", chunk => raw += chunk);
      req.on("end", () => { try { resolve(JSON.parse(raw || "{}")); } catch (e) { reject(e); } });
      req.on("error", reject);
    });
  }
  const text = body?.message?.text || body?.callback_query?.data || "";
  const reply = text === "/start"
    ? "НЕЙРОГРАМ готовится к работе. Актив: GRAMUSDT. Режим: paper. Реальные ордера отключены."
    : "Команда принята. Функции обучения и аналитики будут подключены следующим этапом.";
  // Bot API delivery is intentionally not wired until TGCloud secrets and webhook contract are configured.
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.statusCode = 200;
  res.end(JSON.stringify({ ok: true, received: Boolean(text), reply }));
};
