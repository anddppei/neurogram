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

## Courses and educational articles

Structured courses, lessons, books, webinars, and educational articles may be used as
learning material alongside expert-trader playbooks. Their role is to teach concepts and
generate testable hypotheses—not to install trading rules as unquestioned truth.

### Supported material types

- Exchange and market-structure education: order types, liquidity, spreads, funding, and
  derivatives mechanics.
- Technical analysis: trend, support/resistance, momentum, volatility, chart patterns, and
  multi-timeframe analysis.
- Quantitative methods: probability, statistics, time-series validation, risk/reward, and
  backtesting methodology.
- Risk and portfolio discipline: position sizing, drawdown control, expectancy, and
  trade/no-trade selection.
- Behavioral discipline: cognitive biases, overconfidence, loss-chasing, and decision journals.

### Course-to-knowledge pipeline

1. Register each course/article/lesson with title, author or institution, canonical URL or
   user-provided file reference, publication/update date, material type, language, and
   rights/usage status.
2. Break courses into lessons and learning objectives; retain lesson order and prerequisite
   relationships where available.
3. Extract concepts, definitions, assumptions, examples, decision rules, risk caveats, and
   source references into structured knowledge records.
4. Label each record as fact/definition, educational claim, heuristic, empirical claim, or
   testable trading hypothesis. Preserve uncertainty and conflicting views.
5. Check extracted claims against independent references where appropriate; do not treat
   popularity, course price, or author reputation as evidence of profitability.
6. Translate only falsifiable hypotheses into GRAMUSDT-specific research tests. General
   knowledge can improve interpretation without becoming a trading signal.
7. Record what was learned, its source, extraction version, evaluation result, and whether it
   was accepted, rejected, or remains untested.

### Content rights and source integrity

Use user-provided material, public material, and material whose license or terms permit the
intended processing. Store metadata, short notes, derived concepts, and permitted excerpts;
do not reproduce or redistribute copyrighted courses/articles or bypass paywalls, access
controls, or private communities. A URL alone is not proof that the content was accessed or
studied. If only metadata is available, mark the source as registered but not ingested.

### Learning quality controls

- Separate educational correctness from trading usefulness: a valid concept may have no
  exploitable edge on GRAMUSDT.
- Preserve disagreements between sources rather than forcing a false consensus.
- Detect duplicate or near-duplicate lessons so repetition does not inflate confidence.
- Track source age and market applicability; exchange mechanics and regulations may change.
- Never let extracted advice override the risk governor, no-trade logic, or validation gates.
- Do not claim a course was completed or a concept learned until its content was actually
  ingested, processed, and recorded.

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
