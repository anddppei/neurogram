# News & Market Intelligence

## Scope

This module adds auditable, point-in-time news context to the GRAMUSDT 15m research
pipeline. It does not place orders, fetch news, or infer sentiment from arbitrary
article text. Collection and source verification remain separate adapters.

## Event contract

Each record must include:
- `published_at`: timezone-aware original publication timestamp (not ingestion time);
- `title`, `source`, `source_tier`;
- `category`: one of the explicit categories in `neurogram.news.CATEGORY_IMPACT`;
- optional `confidence` (0..1), `impact` (-1..1), stable `event_id`, and canonical `url`.

Source tiers are explicit: official, exchange, reputable_media, community, unknown.
The default category impact and source reliability are transparent heuristics, not
learned facts. Analysts must retain the source URL and verify important events.

## Causality and event studies

`build_news_features` creates trailing 1h/4h/24h features for each closed 15m
candle. An event contributes only after its publication timestamp. Duplicate event
IDs/URLs are collapsed. Missing news means zero observed news, not proof that no
news existed; feed coverage must be tracked by the ingestion adapter.

`event_study` measures GRAMUSDT forward returns at 1h/4h/24h after the first
closed candle available at publication. It is descriptive, not causal proof.
Before using results for model training, align all feeds to reliable publication
timestamps, measure coverage, compare against BTC/market moves, and use chronological
walk-forward evaluation. Do not tune against the previously consumed holdout.

## Safety

- Locked to GRAMUSDT 15m; no multi-asset trading universe is introduced.
- No exchange credentials or order APIs are used.
- Features are research-only and are not connected to the champion gate.
- No live signals or real orders are enabled.
