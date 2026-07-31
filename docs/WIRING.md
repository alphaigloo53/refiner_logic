# Wiring the WP model into freedom-analytics

Written 2026-07-19 (updated 07-31) from a full-code analysis of freedom-analytics main. This is both the integration plan and the kickoff brief for the integration session. Everything cited was verified in-code on that date.

## Current serving reality (verified)

One live in-game surface: /in-game/decisions (decisions-shell.tsx; fourth-down and third-down-range pages are redirects into it). Request chain: browser fetch -> Next catch-all proxy apps/web/src/app/api/models/[...path]/route.ts (maxDuration 60, cold-start retry in lib/api-server.ts, no auth added) -> Hono apps/api/src/routes/models.ts POST /models/fourth-down and /models/third-down-range -> LOCAL TypeScript heuristic (stubbedFourthDown / stubbedThirdDownRange / buildOutcomes), isReal:false hardcoded. apps/ml is an undeployed FastAPI skeleton (no lightgbm dep, absent from render.yaml); ML_SERVICE_URL exists only in .env.example, not in the validated env (apps/api/src/env.ts). The in-game UI no longer renders isReal anywhere (badges deleted 7/30, commit e4dbfba). model_feedback capture works today (web server action -> Postgres) and snapshots the full input with the model's rec.

## What the UI already sends (fourthDownInputSchema, packages/shared/src/models.ts)

down, distance, yardline100, quarter (1|2|3|4|"OT"), clockSecondsRemaining (0-900 within quarter), offenseTimeouts, defenseTimeouts (collected, schema-valid, IGNORED by the stub — the real model is the first consumer), scoreDiff (offense-perspective; the shell flips its them-us input at callModel), spread, total, venue, receivesSecondHalf, weather + weatherDetail, goRateOverrides, fgRateOverrides (the coach tables — merged web-side from per-game rates ?? stored team overrides). Not sent: gameWeighting (still unwired on main — it shapes rate tables, not WP-of-state; leave out of this integration), opponentFootballTeamId (never populated by the shell).

## Conventions the integration MUST honor (all implemented + pinned in this repo)

1. Spread sign flip: wire spread is Vegas (negative = offense favored); model offense_spread is positive = favored. wire.py flips; tests/test_wire.py pins.
2. Clock: wire has per-quarter seconds only; seconds_remaining_game/half reconstructed (OT -> 0/0 + is_overtime). Pinned.
3. venue -> offense_is_home (home/away/absent-or-neutral -> True/False/None); receivesSecondHalf -> receive_2h_ko (None passes through as missing — LightGBM handles natively, never impute).
4. goal_to_go derived: yardline100 + distance >= 100.
5. Engineered features (elapsed_share, diff_time_ratio, spread_time) computed by refiner_models.wp.features — parity with training pinned by tests/golden/wp_feature_vectors.json. Never re-implement the derivation in TS.

## Decision layer (implemented here, v0)

decide_fourth_down: E[WP] over the five outcome branches the UI already renders. P(outcome) from the coach-overridable rates ON THE WIRE (goRateOverrides via goRateFor(distance), fgRateOverrides via fgRateFor(kickDistance) — same helpers the stub uses); WP(resulting state) from the model, one batch predict. Flipped-possession branches score 1 - WP(new offense). Includes the context-aware indifference rule: relative epsilon (10% of distance-from-certainty, floor 5e-4); within the band the conventional call wins (trailing -> go>fg>punt, else punt>fg>go) and toss_up=true is exposed for the UI. Third-down-range = the same decision swept over distances 1..currentDistance with down=4 semantics per the existing stub's loop — batch ALL branch states across ALL distances into one predict call (~200 rows), not per-distance calls.

## Integration steps (freedom-analytics)

1. apps/ml: add lightgbm+numpy (+ pip dep on this repo or vendor the package), copy/depend on refiner_models, load WpModel in FastAPI lifespan, implement POST /models/win-probability {wp, model_version}, POST /models/fourth-down and /models/third-down-range that (a) validate the SAME wire schema, (b) map via state_from_wire, (c) run the decision layer with goRateFor/fgRateFor parity (port or mirror rate-tables.ts defaults — they are data, keep one JSON source), (d) return the existing FourthDownOutput/ThirdDownRangeOutput shapes with isReal:true, served_by:"refiner-models-v0", and outcomes[] built from Decision.branches (stateBuckets can stay heuristic v0 or be dropped — schema has them optional).
2. render.yaml: add the apps/ml service (python, uvicorn, healthCheckPath /health).
3. apps/api: add ML_SERVICE_URL to env.ts (optional string); in models.ts, when set, proxy the validated body to the ML service with a short timeout + circuit breaker; on failure/unset, fall back to the existing stub (isReal:false). The pinned models.test.ts suite keeps passing because the stub path is unchanged; add proxy-path tests with a mocked ML server.
4. apps/web: nothing REQUIRED (schemas unchanged). Product decisions for Evan: re-add a truth badge ("Model v1" pill now that isReal can be true), render toss_up, and whether marginPct copy changes ("win-prob pts" is now real).
5. Feedback loop: no change — model_feedback rows now carry real-model recs; add model_version into inputJson snapshot at the shell (1-line) so feedback is attributable across versions.

## Acceptance

- Golden parity suite green in this repo AND a mirrored parity test in apps/ml against the same JSON goldens.
- models.test.ts green (fallback path untouched); new proxy tests green.
- Manual spot: 4th&1 opp 35 -> go; 4th&12 own 25 -> punt; 4th&5 opp 15 -> fg-ish; up-17 long-distance late -> toss_up punt; down-14 late midfield -> go. (First three mirror the stub's pinned expectations — verify the real model agrees or flag deltas to Evan before flipping.)
- p95 latency < 500ms warm on Render (batch predict; the range endpoint especially).
- served_by/isReal truthful end-to-end; heuristic fallback observable in logs.

## Open items owned elsewhere

gameWeighting -> rates plumbing (known gap, out of scope here). OT sub-model gated on corrupted-OT recovery in the data repo. Two-point/onside models future. Neon play table stays scouting-shaped (training reads parquets via training_view).
