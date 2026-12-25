import { api } from 'sdk';

export default async function messageHandler(message) {
  const command = (message.text ?? '').trim().split(/\s+/, 1)[0];
  if (command === '/start' || command === '/status') {
    await api.sendMessage({
      chat_id: message.chat.id,
      text: [
        'НЕЙРОГРАМ · GRAMUSDT',
        'Режим: research / paper',
        'Реальные ордера: отключены',
        'Сбор данных и проверка прогнозов выполняются отдельным циклом TGCloud.',
        'Статус и статистика доступны в Telegram Mini App.',
      ].join('\n'),
    });
  }
}
