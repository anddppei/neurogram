import { db } from 'sdk';
import { eq } from 'sdk/db';
import { shadowEvents, shadowForecasts } from '../schema.js';

export default async function getShadowMetrics() {
  const events = await db.select().from(shadowEvents)
    .where(eq(shadowEvents.eventType, 'settled')).all();
  const forecasts = await db.select().from(shadowForecasts).all();
  const settled = events
    .map((event) => event.payload)
    .filter((payload) => payload && payload.direction !== 0)
    .sort((a, b) => Date.parse(a.entryTime) - Date.parse(b.entryTime));
  const returns = settled.map((item) => Number(item.netReturn));
  const gains = returns.filter((value) => value > 0).reduce((sum, value) => sum + value, 0);
  const losses = -returns.filter((value) => value < 0).reduce((sum, value) => sum + value, 0);
  let equity = 1;
  let peak = 1;
  let maxDrawdown = 0;
  for (const value of returns) {
    equity *= 1 + value;
    peak = Math.max(peak, equity);
    maxDrawdown = Math.max(maxDrawdown, (peak - equity) / peak);
  }
  const trades = returns.length;
  const wins = returns.filter((value) => value > 0).length;
  return {
    symbol: 'GRAMUSDT',
    interval: '15m',
    settledForecasts: events.length,
    pendingForecasts: forecasts.filter((item) => item.status === 'pending').length,
    directionalTrades: trades,
    directionalHitRate: trades
      ? settled.filter((item) => item.directionalHit).length / trades
      : null,
    netWinRate: trades ? wins / trades : null,
    netProfitFactor: losses > 0 ? gains / losses : null,
    compoundedNetReturn: trades ? equity - 1 : null,
    maxDrawdown: trades ? maxDrawdown : null,
    status: 'observational_only',
    realOrdersEnabled: false,
  };
}
