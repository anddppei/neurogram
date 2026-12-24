# Expert Trader Learning

## Purpose

Learn reusable decision-making methods from experienced traders, not copy their live calls.
This is a research-only knowledge and hypothesis layer for GRAMUSDT on the existing 15m
decision clock. It does not place orders and does not bypass the candidate/champion gate.

## What can be learned

Represent each expert method as a versioned playbook with:
- market context and regime assumptions;
- setup conditions and required confirmations;
- entry trigger and invalidation condition;
- stop placement and position-risk rule;
- exit, profit-taking and trailing logic;
- no-trade conditions;
- source, author attribution, publication date, and usage/license notes.

A playbook must distinguish explicit source statements from machine-generated interpretations.
No trader's performance, credentials, or endorsement may be invented.

## Evidence inputs

Accept only traceable material:
1. user-provided notes, books/articles excerpts, or documented lessons;
2. public educational material with source URL, author, publication date, and permitted-use notes;
3. structured trade examples with timestamps and enough context to reconstruct the decision.

Do not infer an individual's private order flow or claim to identify anonymous market participants.
Do not scrape private groups or use broker/account credentials. Public GRAMUSDT market data
can test a method, but cannot prove that a named trader used it.

## Pipeline

1. **Source registry** — preserve provenance, attribution, rights/usage notes, and content hash.
2. **Method extraction** — convert source material into a structured playbook; mark uncertain fields.
3. **Human-readable review** — keep the original excerpt/reference beside every extracted rule.
4. **Hypothesis compiler** — translate only deterministic, testable rules into causal features and
   event conditions. Unstructured advice remains reference material, not executable logic.
5. **Historical research** — evaluate on GRAMUSDT 15m with closed-candle MTF context, chronological
   splits, purge/embargo where labels overlap, and realistic fees/slippage.
6. **Ablation and robustness** — compare the playbook with the baseline and test regime sensitivity,
   parameter stability, trade count, drawdown, and failure cases.
7. **Paper-forward** — run accepted research candidates in shadow/paper mode before any promotion.

## Leakage and evaluation rules

- Never use future candles, future labels, or unfinished higher-timeframe candles.
- Extracted rules and thresholds must be frozen before each evaluation window.
- Do not tune against the already-consumed historical holdout. Use new forward data for fresh
  independent confirmation.
- Keep source quality, extraction confidence, backtest evidence, and forward evidence as separate
  fields; a popular source is not proof of edge.
- Compare net-of-cost results against simple baselines and a no-trade baseline.
- A playbook that fails validation is archived with its failure report, not silently discarded.

## Promotion boundary

Expert playbooks are hypotheses, not a Champion model. No playbook can directly change production
predictions or enable trading. Promotion requires reproducible independent evaluation and
prospective paper-forward evidence under the existing training policy. Real orders remain out
of scope.

## Initial implementation boundary

The first implementation should add source/playbook schemas, provenance validation, and tests.
It must not fabricate a library of expert traders or claim learning has occurred before actual
source material has been supplied and evaluated.
