# Undervisited Radar — robustness-tuned momentum ensemble

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg?ref=gr3weejb)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=gr3weejb)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bintangputra777/undervisited-radar-r3/rank.svg?ref=gr3weejb)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=gr3weejb)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bintangputra777/undervisited-radar-r3/reward.svg?ref=gr3weejb)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?ref=gr3weejb)

Ranks the under-25,000-visit Roblox games in a snapshot by breakout
probability: which of them will pass 100,000 visits within 30 days. Reads
`/input/<id>.in`, writes at most 10 ranked ids to `/output/<id>.out`.

## Method

A two-stage ensemble fitted on the kit's 12 public practice snapshots
(2,325 eligible games, 68 breakouts, exact 30-day outcomes) plus 152
snapshots from an independent re-implementation of the generator described
in the competition rules, with generator parameters varied per batch
(platform drift, growth scale, spike frequency and decay, staying-power
coupling, daily noise), so the fit cannot lean on one parameter setting.

- **Stage 1 (ridge)** predicts the log 30-day growth ratio from
  spike-resistant momentum features: an R²- and reliability-shrunk
  log-linear slope, surge/accel terms, peak-drop, max jump, and
  staying-power proxies (favorites ratio, session length).
- **Stage 2 (two regularized logistics, averaged)** estimates breakout
  probability from persistence-damped exponential projections of the
  margin to 100k, required growth, staying power (session length capped
  at 30 minutes), launch terms, a flat-late-riser term, platform drift,
  and within-snapshot percentile ranks of margin and slope, which stay
  meaningful when the generator's scale shifts.
- **List sizing** maximizes a blend of expected checker score and
  expected pass-points at the 0.2/0.4/0.6 bars, enumerating hit patterns
  over the top picks against a Poisson model of unpicked breakouts whose
  rate blends the model's probabilities with a drift-based week-kind
  prior. Probabilities are shrunk toward the regime base rate. Dead-week
  gates return an empty list when platform drift is deeply negative.

Deterministic (id-string tie-breaks, no RNG); two runs write identical
bytes.

## Verification

- Leave-one-snapshot-out CV on the 12 practice snapshots: passes 11/12 at
  bar 0.2, 11/12 at 0.4, 8/12 at 0.6; mean score 0.687. All three
  no-breakout weeks are answered with an empty list.
- Full fit on the 13 public cases: 12/13 pass at bar 0.4 (scores: ex1
  1.00, p01 0.00, p02 0.49, p03 0.77, p04 0.49, p05 0.49, p06 0.68,
  p07 0.75, p08 0.87, p09 0.79, p10–p12 1.00).
- Held-out simulated batches (hidden-test mix: 6 quiet, 3 normal,
  6 viral, 2 no-breakout weeks; expected points of 100): 84–94 across
  seven batches with varied generator parameters, ahead of the previous
  entry's 70–84 on every batch.
- Two consecutive runs over all 13 public inputs are byte-identical;
  edge cases (empty snapshot, all games ≥25k, 7-day series, UTF-8 BOM,
  duplicate ids, negative counts, ties, malformed input) exit cleanly
  with valid output.
