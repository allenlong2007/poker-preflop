# Exact-only coverage — Claude handoff

**Current v8 status (2026-11-08).** Start with [the Claude v8 handoff](docs/claude-v8-handoff.md). The October exact-only summary below is historical.

**Current as of 2026-10-25: implementation reviewed; 121 tests passed at source checkpoint `76d16af`. Training STOPPED cleanly at the 16 GiB disk limit. No model promoted.** User explicitly chose: **withhold action and queue exact training** for states lacking a validated exact policy. Historical running-job notes below are superseded by this summary and the final completion note.

## Claude: start here

This is the onboarding handoff requested by the user. Read this summary first, then open only the relevant guide/source or use `git diff` for the exact patch. `CLAUDE.md` already points here. No source changes or new training were made while preparing this handoff.

- **Decision/version logging:** `docs/decision-logging.md`, `bot/audit.py`, and `bot/pokernow/server.py` explain decision provenance and version/config fingerprints. Withheld decisions retain audit IDs and version links; repeated cached polling must not inflate coverage counts.
- **Exact-card strategy/training:** `docs/exact-card-training.md` and `docs/handoff-exact-card-training.md` cover the original implementation and lifecycle. Literal cards/suits, blockers/kickers via exact state identity, visible board order, exact depth, and full action history distinguish policies. This is implemented representation, not evidence that every such state is trained.
- **Opponent uncertainty:** `docs/handoff-opponent-confidence.md` is the concise implementation/test handoff; `docs/opponent-confidence.md` has thresholds and assumptions. Independent-hand evidence and uncertainty gate reads; selected showdown labels remain shadow-only for range calibration. The measured report had zero accepted reads. Default exact mode bypasses broad legacy opponent overrides; do not re-enable them to fill gaps.
- **Exact serving and coverage:** `docs/exact-coverage.md` is the current contract, and `docs/exact-coverage-progress.md` records small RED/GREEN steps. Default serving withholds missing, undertrained, unsupported, or unpromoted states and persists exact gaps. It never substitutes the old 12 hand buckets, group averages, or deeper-stack policies. Raise menus include 14 pot fractions and observed literal totals; this is not exhaustive continuous sizing. Long raise sequences have no arbitrary depth cutoff.

### Final measured run and remaining work

The coverage candidate and final frozen snapshot both contain **1,095,300 iterations, 8,296,169 exact information sets, and 7,430,184 regret updates**. **569/761 queued targets** pass the update-floor/valid-average readiness check; this does not establish convergence, strength, validation, or live eligibility. Street breakdown: **338/357 preflop, 133/185 flop, 85/131 turn, 13/88 river**. Thus **192 requested targets remain unready**, especially river and deeper raise histories. Seven targets meet the update count but fail the broader readiness check (576 update-floor targets versus 569 usable).

- Candidate: `output/exact/coverage-2026-10-24/overnight/candidate.sqlite`.
- Matching frozen snapshot: `output/exact/coverage-2026-10-24/overnight/latest.sqlite`.
- Status/log: `candidate.status.json` and `training.log` in that directory; status is `completed`, reason `candidate_disk_limit`. Each checkpoint is about 16 GiB; increasing iterations alone with the same disk cap will not resolve the capacity limit.
- Plan: `output/exact/coverage-2026-10-24/targets.json`. These 761 cells are a requested frontier, not all boards/hands/depths/histories. Another 16 unsupported histories remain queued; 935 historical decision rows lack reconstructable contexts. Do not report full board coverage as complete.
- Training and its completion monitor have stopped; the monitor was deleted. Historical PIDs/session IDs below are not active-worker instructions. No evaluation or promotion was performed on this candidate, and no updated live server was started.

Recommended next work: inspect the saved status/coverage slices and unsupported reasons, then design a storage-bounded continuation for the remaining exact targets without weakening serving or readiness gates. Preserve source/config/runtime/manifest resume guards; training-code changes can invalidate direct resume. Require independent frozen evaluation before promotion. The user's compute preference is local CPU with overnight runs; do not launch paid/cloud work. This onboarding request does not itself launch another run.

### Review and working-tree pointers

Source checkpoint: `76d16af`; subsequent docs checkpoint: `ead9927`. Main feature ranges: `16765ac..76d16af` for exact coverage, and `4e2cc23..1bdb638` for uncertainty gates (use `git show 16765ac` / `git show 4e2cc23` for the initial RED tests). Previously recorded validation: 121 passing tests, 88% combined coverage of measured production modules, compileall and diff checks; no test rerun was needed for this documentation-only refresh.

`HANDOFF.md` contains uncommitted operational updates and this refresh. Untracked `AGENTS.md` and the unrelated outputs listed below belong to the existing working tree; do not stage, delete, or revert them incidentally. Keep this handoff current after each small implementation step.

## Shipped

- `bot/engine.py`: default exact-required mode; exact private cards/suits/visible board/depth/full histories on all streets. No legacy lookup/adjustment or bucket/group/deep-stack substitute. Missing/unpromoted/undertrained/unsupported policies raise `ExactCoverageError` and persist the exact gap. Strict mode needs no legacy policy files. `exact_required=False` preserves explicit research benchmarks; call sites/tests updated accordingly. Deep-cell substitution removed globally.
- `bot/coverage.py`: durable `output/pokernow/coverage.sqlite`, exact target identities, per-reason fallback counts/fractions, exact/withheld/legacy source counts, street/depth/raise-count slices, idempotent archive import. Cached polls count once. New counters start with new instrumented attempts; no fake historical counts.
- `bot/pokernow/server.py`: returns `decision:null`/visible wait on gaps; no automatic substitute. Blocked audit events keep IDs/versions. `bot/audit.py` fingerprints strict-mode config. CLI `bot.ask` also queues gaps. No server was started/restarted; load the updated server before playing.
- `preflop/exactcoverage.py`: guided **whole-game-from-blinds** MCCFR, both players, literal-card/board chance 80/20 mixture with p/q correction; observed-prefix 90/10 action proposal with existing importance corrections. No uniform-prior focus policy substitution. Queued readiness requires update floor AND valid positive average strategy/matching actions. Resume verifies exact target table, source/config/runtime and manifest config.
- `preflop/exactgame.py`: observed exact raise totals augment configurable legal menus; repeated raises have no arbitrary depth cutoff. Empty-extra config fingerprints preserve old frozen artifact readability. `preflop/exacttrain.py` adds proposal hooks. `scripts/prepare_coverage.py` imports action-time contexts, hashes manifests, optionally expands every compatible literal private combo at requested public roots. `scripts/train_exact.py` adds bounded coverage mode/progress/early stop.

## Measured coverage and limits

- Plan: `output/exact/coverage-2026-10-24/targets.json` (ignored). **761 trainable exact cells: 357 preflop, 185 flop, 131 turn, 88 river; 247 exact depths; 68 extra observed sizing totals; 14 pot increments; histories through six prior bets/raises.** Queue also retains 16 unsupported histories (777 requests total); 935 old decision rows lack reconstructable contexts. Raw archives untouched.
- Bounded real-data validation: 2000 iterations, 21971 infosets, 13422 regret updates, 6.52s,~52.8MB; 0/761 cells reached 1000-update readiness. Files: `output/exact/coverage-2026-10-24/validation/`. Mechanics validation only; no strength or convergence claim.
- **121 tests passed**; measured production modules 88% combined; queue 96%, target trainer 89%, preparation 95%. `compileall` and `git diff --check` passed. Coverage DB: `/private/tmp/poker-exact-coverage.coverage`. MLE/Python reviewers approve; regressions cover readiness-with-zero-average, manifest tampering/config drift, strict routing without legacy files, exact turn/river/long raises, private-card expansion, queue idempotency, unsupported gaps, and detailed fallback counters. Synthetic positive-policy routing fixtures are not training evidence.
- Historical source rollup: `output/exact/coverage-2026-10-24/historical-fallbacks.json`: 935 legacy decisions (422 preflop/69 solver/414 model/12 rule/18 short). Old logs lack detailed reason diagnostics; those frequencies are unknown. New live counters currently 0 attempts (archive import is not play).
- **Full board/game coverage is NOT complete.** Reports always retain `full_game_complete:false`. Counts concern the requested frontier only. Zero-own-reach historical lines can remain without average mass even with many visits. High variance/sparse coverage remain risks. No model promoted; default serving will withhold until a real frozen candidate passes independent evaluation/promotion. Broad opponent-read heuristics are bypassed in exact mode; evidence/shadow calibration retained.

## Reproduce / continue

```sh
.venv/bin/python -m bot.coverage
.venv/bin/python scripts/prepare_coverage.py --output output/exact/coverage-2026-10-24/targets.json
.venv/bin/python scripts/train_exact.py status --path output/exact/coverage-2026-10-24/overnight/candidate.sqlite
# Resume only after writer stops; do not change source/config during the run:
.venv/bin/python scripts/train_exact.py train --path output/exact/coverage-2026-10-24/overnight/candidate.sqlite --hours 8 --max-gb 16
```

New requests arriving after manifest freeze need a new manifest/job. Don't silently change a running distribution. Candidates never become live just because target visit counts are met.

Checkpoints: `16765ac` RED contract; `ffac880` strict serving/queue; `d571beb` guided full-game trainer; `4424868` CLI RED; `6225b3e` manifest/CLI/readiness; `b614d95` detailed fallback RED; final GREEN/docs source checkpoint: `76d16af`. Full step ledger: `docs/exact-coverage-progress.md`.

Prior opponent-confidence handoff: `docs/handoff-opponent-confidence.md`. Previous completed exact run remains untouched/readable: 5896000 iterations, 15259454 infosets;  `output/exact/overnight/latest.sqlite`; prior detailed handoff `docs/handoff-exact-card-training.md`. Do not resume it after training source/config changes.

Unrelated outputs left untouched: `output/match/equity_vs_random.json`, `output/match/rival_train.json`, `output/trap_study.log`, `output/trap_study/`.


## Verified background job — do not edit training source

- PID **11858**, managed exec session **40621**; source checkpoint **76d16af**. One worker, nice+10, numerical threads 1. Budget: 8 hours or 16 GiB candidate+WAL (free-disk guard); stops earlier if all requested targets meet valid 1000-update readiness.
- Actual command: `.venv/bin/python scripts/train_exact.py train --path output/exact/coverage-2026-10-24/overnight/candidate.sqlite --coverage-targets output/exact/coverage-2026-10-24/targets.json --hours 8 --batch 100 --max-gb 16 --target-min-updates 1000 --snapshot-every 900` (thread limits and nice set in launching environment).
- Candidate/status/log/PID in `output/exact/coverage-2026-10-24/overnight/`; frozen `latest.sqlite` every 900s and clean exit. Latest verified snapshot: **15000 iterations; 157022 exact infosets; 100709 regret updates; 0/761 ready** at47.02s. This snapshot will become stale; read the status file.
- Completion heartbeat **poker-exact-coverage-completion** is ACTIVE, checking about every 10 minutes. It stays quiet on normal progress and notifies once on stop/completion/failure, then disables itself. Verify process/session liveness before interpreting stale status. Keep the Mac/Codex managed session running.
- No model promotion or new live server startup. 121 tests pass; no playing-strength claim. Stop with SIGTERM to the verified live PID only; resume saved RNG/config after the writer stops. Do not change `preflop/exactgame.py`, `preflop/exacttrain.py`, or `preflop/exactcoverage.py` during this run.


## Unexpected coverage-run stop detected 2026-10-24

The run stopped unexpectedly; the last status still says running but is over four hours stale. PID11858 no longer exists (`ps` returned no process), and managed session40621 is unknown. No clean stop reason or error was logged, so the cause is unknown; this was not a reported time/disk-limit or target-floor completion. Last committed candidate metadata confirms **352,700 iterations;3,039,421 exact infosets;2,380,675 regret updates**. Last matching status reports **165/761 usable queued targets** after1,943.59s (~32m24s). Candidate saved at `output/exact/coverage-2026-10-24/overnight/candidate.sqlite`; existing frozen `output/exact/coverage-2026-10-24/overnight/latest.sqlite` is older:329,800 iterations/2,862,338 infosets. Earlier RUNNING notes above are historical. No source changed, training restarted, snapshot created, evaluation run, or model promoted. Full board/game coverage and solver validation remain incomplete; strict serving still withholds uncovered actions. Completion monitor is being deleted after this one notification.


## Coverage training resumed at user's request — 2026-10-24

Confirmed no previous trainer was alive. Source/config/runtime/target-manifest resume guards passed; resumed the existing candidate/RNG from **352,700 iterations;3,039,421 infosets;165/761 usable targets**. No training source or model configuration changed.

New detached PID **98024**, verified reparented to PID1 and nice+10; no managed exec session. Numerical threads remain1. New finite budget:up to8hours,16GiB candidate+WAL,1000-update readiness floor and existing free-disk guard; same snapshot cadence900s. Logs append to `output/exact/coverage-2026-10-24/overnight/training.log`; PID in `training.pid`, launch details in `resume-launch.json`, previous status preserved in `candidate.status.before-resume-2026-10-24.json`.

Verified advancing: **357,200 iterations;3,074,475 exact infosets;2,411,561 regret updates;169/761 usable targets**. Read `candidate.status.json` for current progress. Completion heartbeat **poker-exact-coverage-completion** is restored and ACTIVE; notify once on stop/completion/failure, then delete. Earlier PID11858/session40621 notes are historical. No live model promotion or fallback enablement. Full board/game coverage remains incomplete.

Completion monitor schedule updated at the user's request: `poker-exact-coverage-completion` now checks every 30 minutes to reduce token use. It remains quiet during normal progress and notifies once when training stops/completes/fails; training itself is unchanged.


## Continue request checked — 2026-10-25

Existing detached trainer PID98024 is alive and advancing with fresh status. No duplicate worker or resume was started. Verified 757,100 total iterations, 5,982,541 exact infosets, 380/761 usable queued targets. Existing finite run limits and strict exact-only serving remain unchanged; source/config/model untouched. Completion monitoring remains on the user-requested30-minute interval. Full coverage/validation/promotion are still incomplete.


## Resumed coverage run completed at disk limit — 2026-10-25

Detached trainer PID98024 stopped cleanly at `candidate_disk_limit` (16GiB candidate/WAL cap). Final committed totals: **1,095,300 iterations;8,296,169 exact information sets;7,430,184 regret updates;569/761 usable queued targets**. Reported elapsed time34,462.66s. Both candidate `output/exact/coverage-2026-10-24/overnight/candidate.sqlite` and frozen `output/exact/coverage-2026-10-24/overnight/latest.sqlite` exist; read-only metadata checks confirm both contain all1,095,300 iterations and matching aggregate counts. Each file is17,181,073,408bytes. Earlier RUNNING notes are historical. This completes this bounded run, not all requested targets, full board/game coverage, convergence, or solver validation. No source changed, job restarted, evaluation run, model promoted, or legacy fallback enabled; strict serving still withholds uncovered actions. Completion monitor is being deleted after this one notification.


## Storage-bounded continuation designed — 2026-10-25

Design only: `docs/storage-bounded-continuation.md`. Measured (read-only) ~2.07 KB/infoset: the verbose JSON key is stored twice (rowid table + PK index), regrets and totals are JSON text, 45% of rows are all-zero regret vectors, and `latest.sqlite` is a second full copy. 88% of infosets are visited once. The round-robin over all 761 targets spends ~75% of guided trajectories on ready targets. Proposal:
- lossless schema v2 (digest key, float64 BLOBs, deduplicated menus, key text kept for targets and ready nodes) for ~5-7x capacity;
- verified migration;
- algorithm fingerprint separated from storage fingerprint;
- declared phase-2 scheduling of unready targets only;
- APFS clone snapshots;
- a small ready-only export for evaluation.

Gates are unchanged. Nothing implemented, trained, migrated, deleted or promoted; four user decisions are listed at the end of the doc.


## Storage-bounded continuation implemented — 2026-10-25

The user approved all four decisions (schema 2 with verified migration, phase-2 unready scheduling, deleting the old 17 GB `latest.sqlite` after verification, keeping the 16 GiB cap).

- Implementation: commits `462f4a9` and `d00a159`; design and usage in `docs/storage-bounded-continuation.md`.
- Validation: 132 tests pass (11 new in `tests/test_exact_storage.py`).
- Migration-equivalence tests (plain and coverage candidates) show schema-1 training, then migration, then schema-2 training is bit-identical node-for-node to uninterrupted training.
- Source check: candidate.sqlite was produced by 76d16af code (training_code_sha256 5b2104…, re-derived from git).
- Live migration: `output/exact/coverage-2026-10-24/overnight/candidate.v2.sqlite`; log `migration.log`; report `candidate.v2.sqlite.migration.json`. The schema-1 candidate is untouched.
- Not done: no evaluation, no promotion, no live server. Readiness counts are not strength.

### Migration and phase 2 — 2026-10-25 (operational)

Migration verified (2,094 s):
- **8,296,169 nodes bit-identical**, 761 targets, 763 keyed rows.
- Source confirmed as produced by 76d16af code.
- 17,181,073,408 → **4,680,790,016 bytes (3.7x; 564 B/infoset)**: less than the 5-7x estimate because of B-tree overhead from random digest inserts.
- Readiness is unchanged on the migrated file: 569/761 usable, 576 at the update floor, same street split.

Housekeeping:
- The old 17 GB `latest.sqlite` was deleted (user approved).
- The schema-1 `candidate.sqlite` is kept as a fallback until phase 2 finishes successfully; deleting it is the remaining approved cleanup.

Phase 2 launched, detached:
- PID **23012** (reparented to 1, nice 15, 1 thread); log `phase2.log`, PID in `phase2.pid`, status in `candidate.v2.status.json`.
- Command: `train --path candidate.v2.sqlite --hours 8 --batch 100 --max-gb 16 --target-min-updates 1000 --snapshot-every 900 --phase2-unready`.
- Phase metadata records start iteration 1,095,300.
- First batches ran at ~100 it/s (the schema-1 run averaged ~32 it/s).
- Snapshots are APFS clones written to `latest.sqlite`.

No evaluation, promotion or live server. Next steps after the run:
1. `export-ready`;
2. independent frozen evaluation;
3. promotion as a separate user decision.


## Experiment 49 short-stack work — 2026-10-25

User request: depth-consistent ranges, richer low-SPR decisions, short-stacked opponents.

Implemented:
- `bot/depth.py` (blended depths) and depth-aware `potodds.preflop_weights`;
- depth-based shove reference rate;
- `bot/lowspr.py` EV model (opt-in);
- a fix so self-play passes the stack (all prior self-play was effectively 100bb).

Benchmark: `scripts/short_stack_train.py`; results in README "Experiment 49". Defaults are blend on, depth ranges on, legacy low-SPR. The EV model lost in self-play, so it is kept opt-in.

This only affects the research/legacy engine (`exact_required=False`); live serving stays exact-only. Phase 2 training (PID 23012) was not touched. No `preflop/exact*.py` file changed.

### Phase 2 result — checked 2026-10-26
- PID 23012 finished cleanly at about 14:28 on Oct 26: `state: completed`, `stop_reason: time_limit`, no errors in `phase2.log`.
- It ran 17h of wall time on an 8h budget. The deadline uses `time.monotonic`, which pauses while the Mac sleeps, so about 9h was sleep.
- Coverage: **729/761** targets trained (95.8%), up from 570. All 761 targets are at the update floor of 1000 or more.
- Untrained targets by street: preflop 0/357, flop 1/185, turn 10/131, river 21/88. The 6-prior-raise spots have 0/2 trained.
- 3.81M iterations, 22.8M infosets, 32.4M updates. `candidate.v2.sqlite` is 9.3 GB (410 B/infoset).
- Still pending, each needing user confirmation: delete schema-1 `candidate.sqlite` (17 GB); `export-ready`; frozen evaluation; promotion.
- 2026-10-26, user approved: deleted schema-1 `candidate.sqlite` and its shm/wal/lock files, freeing 17 GB. Nothing had it open, and the v2 migration from it was verified bit-identical.
- `export-ready` (`.venv/bin/python`, min-updates 1000) wrote `ready-2026-10-26.sqlite`.
  - Size and contents: 1.8 MB, **729 nodes**, average strategy only.
  - Source: candidate sha256 `7e618efc…`, 3,814,700 iterations.
  - Log: `export-ready.log`.
  - Not evaluated or promoted. The frozen evaluation is next.
- 2026-10-26: frozen evaluation of `ready-2026-10-26.sqlite`: **FAILS the promotion gate**.
  - Setup: 2000 duplicate deals, seed 1000003, with results in `evaluation-2026-10-26.json` and `evaluation.log`.
  - Result: +21.8 ± 12.5 bb/100 against the legacy baseline, with 0 illegal actions.
  - Coverage: the exact policy served **2 of 8402 decisions (0.02%)**, against the required 25%.
  - The +21.8 is therefore not evidence. The two engines differ almost only in RNG seed (seed+1 vs seed+2).
  - Cause: the 729 ready nodes are specific live action contexts (exact PokerNow raise totals, imported combos). Random evaluation deals almost never reach them.
  - Promotion is blocked. Options: train a broad tree, or design a separate evaluation on the live-context distribution. The gate stays as it is.
- 2026-10-26: built `scripts/live_context_eval.py` (commit above, with 3 tests; 149 tests pass).
  - Method: replays all 761 coverage targets.
    - Hero is the candidate (A) vs the legacy engine (B) on identical deals with identical RNG; the villain is the frozen legacy engine.
    - Two estimates: uniform villain hands, and the baseline posterior (2000 draws resampled to 200).
    - Reported in bb per visit; SEs are over targets.
  - Pilot (seed 2000003, `output/exact/live_context/pilot-2026-10-26.json`): **the candidate loses at its own spots**.
    - Uniform: -0.90 ± 0.21 bb/visit. Posterior: -2.13 ± 0.23 bb/visit.
    - Negative on every street; preflop is -1.07 ± 0.15 (uniform).
    - The exact policy served the root on 95.8% of plays, with 0 illegal actions.
  - Caveats: after the root, the hero's continuation is mostly legacy, and nodes have only about 1000 MCCFR updates each, so the averages are noisy.
  - No promotion. The criteria in the script are proposals only.
- 2026-10-26: diagnosis (`scripts/live_context_diagnose.py`, e60b0c1; output `output/exact/live_context/diagnose-2026-10-26.json`).
  - Setup: 761 targets × 12 deals, seed 4000037; every root action priced under the legacy continuation.
  - **Cause: undertraining over a huge action menu.**
    - Root menus average 57 actions, 96% of them bet sizes. The many `extra_sizes_bb` (observed live raise totals) are added to every node.
    - The candidate's average strategy is close to uniform: median normalised entropy 0.79, median top action probability 0.14. So it bets or raises 92% of the time (legacy 43%) and folds 1% (legacy 16%).
  - The loss is all over-betting: the bet/raise contribution is -2.2 bb. Folding less is actually +0.5 bb, and calls and checks are about 0.
  - It loses against every villain: legacy -2.1, geo -1.6, trapper -0.9, limper -1.1, threebet -2.4, base -1.2 bb/visit. So it is not specific to the legacy villain.
  - The loss shrinks with updates (legacy villain: 1k-2k -2.7, 2k-10k -1.8, 10k+ -1.0), but even 10k+ nodes have normalised entropy 0.66.
  - Mismatch with the legacy continuation is not the main cause. Actions where the hero acts again lose; actions that end the hero's play are slightly positive (+0.3 to +1.3).
  - Fix options, each needing a user decision:
    - (a) Restrict observed sizes to the nodes where they occurred, or map hero menus to a few fractions. This means changing `exactgame` menus and starting a new candidate.
    - (b) Gate readiness on convergence (updates per action or strategy stability), not a flat 1000.
    - (c) More updates alone is impractical: at about 57 actions, 1000 updates is only about 10 explorations per action.

### Menus and readiness fix — 2026-10-26 (22ef9c7)
- Node menus:
  - `Config.node_sizes_bb` adds an observed live size only at its public node (stack + history).
  - `prepare_coverage` defaults to node menus: 1/3, 3/4 and 3/2 pot, plus min-raise and all-in.
  - `--rebuild-from` re-menus an existing plan. The same 761 targets went from 58.6 to 6.1 actions on average (max 8). Output: `output/exact/coverage-2026-10-26/targets.json`.
- Readiness record set at creation, `{"per_action": 300, "stable_tv": 0.05}`:
  - Requirement: max(1000, 300 × actions) updates AND average-strategy TV ≤ 0.05 since the last doubling of updates.
  - `target_checkpoints` rows commit with each batch through `Trainer._before_commit`.
  - Enforced in coverage readiness, `export_ready` (which copies the checkpoint rows) and `ExactPolicy`.
  - Old artifacts have no record and keep the flat floor; their fingerprints are unchanged.
  - `--flat-readiness` opts out.
- 156 tests pass.
- Smoke run: 806 it/s (vs about 100 before), and the median target reached 256 updates in 5 minutes.
- Overnight run launched 2026-10-26 evening:
  - PID 81130 (in `training.pid`), nice 15.
  - Writes `output/exact/coverage-2026-10-26/candidate.sqlite`; log `training.log`.
  - Settings: `--hours 8 --batch 100 --max-gb 16 --snapshot-every 900 --phase2-unready`.
- Next steps: `export-ready`, then `scripts/live_context_eval.py` with a fresh seed. Promotion stays the user's decision.
  - The whole-game `evaluate` 25% coverage gate still can't be met by a coverage candidate. Promotion would need the live-context criteria approved.

## 2026-10-27: preflop stability fix + new run
- Run 2026-10-26 finished (time_limit, 14.48M iters, 4.1 GB): 405/761 ready. Preflop 75/357; 282 preflop targets failed only the stability gate (TV median 0.175 vs 0.05) despite ~30k updates.
- Probe (8 min on a clone): current regret-matching strategy stable (TV 0.004 over ~500 updates) but average 0.27 away from it. Cause: uniform averaging keeps early near-uniform play.
- Fix e847e85: new candidates use linear averaging (t-th node update weighted by t), recorded as metadata `averaging`. Exact sizes kept, readiness gate unchanged.
- New run: `output/exact/coverage-2026-10-27/` PID 1813, started 10:28, 8h, same targets/menus/flags. Compare to old run at 2h53m: 381/761 ready, preflop 71/357.
- Old candidate `output/exact/coverage-2026-10-26/candidate.sqlite` can't be resumed (code hash changed); keep for reference or delete.
- 2026-10-27 later: linear averaging did NOT fix preflop. Run 2026-10-27 at 5.3h: preflop 53/357 (301 unstable, TV med 0.24). Current strategies themselves swing (A4o BTN 25% jam, K5o near-uniform). Earlier 500-update probe was too short to see it.
- Fix 49cf1b6: VR-MCCFR baselines (per-infoset EMA, decay 0.05, table `baselines`, metadata `baseline`); `--no-baseline` for A/B. Kuhn: mixed at small n.
- A/B queued (output/exact/vr-ab-2026-10-27/run_ab.sh): waits for PID 1813, then 45 min baseline arm, then 45 min plain arm. Compare preflop stability; launch full run only if baseline wins.
- 2026-10-27 A/B result (45 min each, output/exact/vr-ab-2026-10-27/): baselines did NOT help. Preflop stability med 0.220 (baseline, cp@2048) vs 0.216 (plain, cp@3389); ready 148 vs 180; baseline 25% slower (576 vs ~740 it/s) and +50% disk. Likely cause: the subtree below a preflop node is mostly fresh infosets, so their baselines are still 0. No full run launched.
- 2026-10-27 night: option 3 chosen. 73796e1 adds preflop/exactdepth.py DepthLimitedTrainer (`train --depth-limit flop`): exact preflop nodes, each flop leaf valued by one rollout of the frozen legacy engine (both seats, deal's runout). Continuation fingerprint recorded in metadata `continuation`, checked on resume; plain trainers refuse it. Baselines now opt-in (`--baseline`). potodds speedups are bit-identical (checked vs old code on 120 random spots + test).
- Caveat: the preflop strategy is trained for "both players continue with legacy postflop", not vs a postflop deviator.
- Run: output/exact/depth-2026-10-27/ PID 73359, started ~23:05 Oct 27, 8h, 357 preflop targets, ~93 it/s. Next: export-ready + live_context_eval (it uses the same legacy continuation) on a fresh seed. Serving needs preflop (this) + postflop (coverage-2026-10-27) merged later.

## 2026-10-28 depth-limited run result
- Stopped at 831k iterations (the Mac slept much of the night, so it got ~3h of compute instead of 8h). 9/357 preflop spots ready.
- Preflop stability stayed flat: median TV 0.208 at 512 updates, 0.207 at 1024 (310 spots), 0.185 at 2048 (25 spots). Full-game training was also flat (~0.21-0.22). So noisy postflop values were not the main cause.
- Likely cause: outcome-sampling variance at preflop (1/q importance weights with exploration 0.6) plus one rollout per leaf.
- Next: full-width preflop traversal (external sampling) with several rollouts averaged per leaf. Keep the Mac awake for long runs (caffeinate -i).

## 2026-10-28 sampling A/B (output/exact/variance-ab-2026-10-28/)
- Code: --depth-sampling external, --leaf-runouts N (785d874). Both opt-in; default stays outcome sampling with 1 rollout.
- Noise per target update, 24 preflop targets: outcome/1 rollout 48 upd/s, var 0.06, efficiency 805; outcome/4 rollouts 13 upd/s, var 0.05, eff 260; external/1 0.53 upd/s, var ~0.003, eff 179. Plain outcome sampling is the most efficient per CPU second. Rollout noise is not the main noise source.
- About half the flat TV is mass sliding between neighbouring exact raise sizes: preflop full-menu TV median 0.18 vs 0.10 over fold/call/raise/all-in (depth run); 0.17 vs 0.08 (full-game run).
- Options: readiness on coarse TV (fold/call/raise/jam) so sizes can drift, more nights of compute with caffeinate, or both. Needs a user decision (it relaxes the readiness gate).

## 2026-10-28 overnight run (user chose option 3: coarse readiness + more compute)
- 111161d: new candidates measure stability over fold/call/raise/all-in ("stability": "coarse" in the readiness record).
- Run: output/exact/depth-2026-10-28/candidate.sqlite, depth-limited (outcome sampling, 1 rollout), 14h, under caffeinate -is. Started ~10:30 Oct 28.
- Mac must be plugged in with the lid open, or it sleeps and the run stalls (monotonic deadline, so sleep time doesn't count).
- After: export-ready, then live_context_eval on a fresh seed (not 2000003, 4000037, 5000011, 1729).

## 2026-10-29 overnight run result
- 14h done: 3.83M iterations, 209/357 preflop spots ready (coarse rule); stalled at ~209 for the last 2h. The other 148 sit at ~8k updates with coarse TV ~0.136.
- export-ready: 208 nodes in output/exact/depth-2026-10-28/ready.sqlite.
- live_context_eval seed 7000013 (eval fix committed): served exact at 58% of plays. Uniform hands: +0.04 bb/visit (se 0.105). Posterior (legacy's own ranges): -0.26 bb/visit (se 0.09, lower95 -0.44). FAILS the gate. Unready spots fall back to legacy, so the loss comes from the ready spots.
- Caveat: the candidate is trained against its own preflop ranges, then judged per spot against legacy's ranges; a spot-level loss there is not proof of a whole-game loss. Next: live_context_diagnose on the worst spots, and/or a whole-game head-to-head.

## 2026-10-29 diagnosis (diag.json, seed 7000019) and match check
- Root gap per spot vs villain: legacy -0.69 bb (z -3.6); geo +0.66 (z 2.4), trapper +0.29, threebet +0.29, base +0.15, limper +0.06. Loses only to the legacy villain (whose ranges the posterior uses); neutral-to-positive vs the 5 held-out bots.
- Style: candidate raises 73% (legacy 51%), jams 13% (3%), folds 5% (18%). Raising is where it loses vs legacy (-0.87). Lines where the hero acts again postflop lose (-0.98); lines that end preflop win (+0.28).
- Read: trained assuming the opponent's preflop range is the solver's own; legacy's real ranges at these spots are stronger, so the extra aggression is punished. Plus the legacy postflop plays raised pots badly.
- Whole-match test is pointless: 200-deal evaluate hit 0 of 854 decisions at an exact spot (targets are literal hand+stack+history). Not run at scale.

## 2026-10-29 whole preflop game (user chose: hand classes + leaf model + nearest-stack mapping; sizes stay exact)
- Why: literal targets never recur live (317/357 unique); whole-match exact coverage was 0%.
- 529fd3a: preflop/leafvalue.py, preflop/exactpreflop.py, scripts/build_leaf_model.py; ExactPolicy grid serving; train --preflop-game LEAF; evaluate --live-stacks.
- Grid: 10,15,20,27,35,45,57,70,85,100bb. Menu A: opens 2/2.25/2.5/3/3.5/4/5bb + 0.75x/1.5x pot + all-in. 100bb tree 13k nodes (x169 classes).
- Serving: live stack -> nearest grid stack within 20%; all-ins map to grid all-in; any other off-menu size -> unseen -> legacy fallback. Served all-in/call amounts use the live stack.
- Speed: ~2,100 it/s with leaf model (vs ~80 with rollouts).
- Leaf build running: output/exact/leaf-2026-10-29/ (600k train + 60k holdout + 200 pinned states x 200 rollouts). The running build predates the in-script "legacy" stamp: stamp with preflop.exactpreflop.stamp_leaf_model after it ends (bot/, exactgame.py, exactdepth.py unchanged since launch).
- Next: check leaf validation, stamp, train overnight (--preflop-game), export-ready, evaluate --live-stacks on a fresh seed.
- Leaf model done: holdout calibration by decile within ~1-2 se everywhere (single-rollout R2 0.02 is noise-bound). Built-in pinned check was flawed (fixed board per state); redone with fresh runouts (pinned_runouts.py): R2 0.82 vs true state values, bias -0.004 pot, noise-corrected RMSE 0.11 pot (~1.0bb). Stamped with legacy fingerprint (bot/, exactgame, exactdepth unchanged since build launch).
- Training: output/exact/preflop-grid-2026-10-29/candidate.sqlite, 12h, caffeinate -is, ~3,300 it/s at start. Started ~11:00 Oct 29.
- After: export-ready, then evaluate --live-stacks on a fresh seed (>= 2000 deals).
- 2026-10-29: grid run stopped at 5.3h by a session fork/close (clean stop, 33.6M it, 1,217 ready nodes). Resumed detached (start_new_session) for 6.7h; logs in training2.log, first run's status in run1.status.json.
- 2026-10-30: preflop grid run done (110.9M it, 1.58M infosets, 5,977 ready of 114k checkpointed). Whole-match eval, 2000 deals, seed 8000017, live 10-100bb stacks: +0.34 bb/100 (SE 10.6), exact coverage 20.4% (1596/7841), 0 illegal. Fails promotion gates (coverage <25%, 95% lower bound not > -5). Not promoted. Gotcha: run timer counts awake time only; on battery the Mac slept and 6.7h took ~24h wall-clock.
- 2026-10-30 17:15: resumed grid training for 7h more (detached, training3.log) to push live coverage past 25%; then re-export and re-run the match eval on a fresh seed.
- 2026-10-31: +7h grid run (180.3M it, 9,358 ready). Match eval seed 8000029: -10.1 bb/100 (SE 10.7), coverage 20.1%: more training did NOT raise coverage. Diagnosis (diag/coverage_split.py): gate counts postflop decisions (47% of total) the preflop candidate never serves; preflop coverage is 38%. 61% of preflop decisions miss because nodes fail stability, incl. 66% of root nodes despite 32k-131k updates (median coarse TV 0.14, worst 0.7, mostly trash hands flipping limp vs raise at 57-100bb). Readiness is stuck on oscillation, not compute. Fixes need a user call: value-based readiness and/or a preflop-only coverage gate.
- 2026-11-01: value readiness (5b6bbbd): export-ready --value-loss 0.05 keeps nodes whose average strategy loses <=0.05bb vs best action (from regrets; per-action floor unchanged). Probe on 180M-it candidate: 85% of roots pass (34% under coarse TV); deep low-update nodes are noisy. Running 2h more training for a disjoint-window noise check, then auto value export + 10k-deal eval seed 8000041 (diag/after_train.sh). Promotion still a user decision.
- 2026-11-02: value export (0.05bb) from 204M-it candidate: 13,281 nodes. 10k-deal eval seed 8000041: +2.16 bb/100 (SE 4.87), coverage 40.4% (passes 25%), 0 illegal; fails only the lower-bound gate (-7.4 vs -5). Noise check weak: disjoint 24M-it window correlates 0.15 with full-run losses; passing nodes show median 0.24bb loss in that short window (likely window noise, unproven). Not promoted.
- 2026-11-02: 20k-deal eval seed 8000053 on value export: -0.48 bb/100 (SE 3.49), coverage 40.3%, 0 illegal; fails lower-bound gate (-7.3). Pooled with the 10k run: about +0.4 +/- 2.8 bb/100, i.e. no measurable edge over legacy. Recommendation: keep legacy bot live; stop compute on this line.
- 2026-11-02: gotcha: since Codex ffac880 the live server defaulted to exact-only serving with no promoted policy, so a bot started from HEAD would withhold every decision. Switched server to Engine(pot_odds=True, exact_required=False) for v7. Codex also disabled exp-40 untrained-cell fallback (random play in untrained short-stack cells; 20bb -5 bb/100 vs v6); restored in legacy mode. v7 vs v6 held-out check: +22 to +25 bb/100 at 100bb; 20bb rerun with the fix pending. Not tagged yet.
- 2026-11-02: HUBot v7 tagged (f07411a, local tag, not pushed). Fallback fix cleared the 20bb loss. v7-v6 on held-out bots: 100bb +19.9/+20.4, 20bb +2.1/+3.7 bb/100 (seeds 70202/70101). Live server now runs legacy mode; exact nodes serve only once a policy is promoted.
- 2026-11-04: Codex handoff for postflop depth models + wider menus: docs/handoff-postflop-depth-and-menus.md (96d126c), A/B harness scripts/version_match.py (PYTHONHASHSEED=0 makes A/A identical). Fixed 2 audit tests broken by the v7 bump (hardcoded version 6); the pushed v7 tag has those 2 failing tests. Local commits not pushed.

## Postflop pilots — 2026-11-04

- A/A launched from the archived v7 tag with seed 70303 and stacks 40,60,30, 6000 duplicate deals per cell. The comparison checks array equality in all 15 cells. See `output/match/depth_ab/aa.log`.
- Pilot A adds opt-in depth blending to the existing model path. Four focused tests passed. The 40bb SRP trainer uses 2.25bb opens, the 40bb preflop ranges and 400 batches of 60,000 hands with OPTS_FINE. At 40bb the preflop tree keeps its 6.75bb 3-bet and 5bb iso sizes. Solver-flop precedence is preserved.
- Detached `output/match/depth_ab/run-a.zsh` waits for verified A/A, trains into `output/match/policy_depth/40/srp.npz`, then evaluates both A/B seeds. See `pilot-a.log` and `pilot-a.pid` in the same run directory. Scale-up requires Allen's decision.
- A/A passed. The harness printed `identical` at 40, 60 and 30bb, and every one of the 15 paired 6,000-deal arrays was exactly equal. Pilot A code commit `44f5c4e` passed all 179 tests.
- Pilot A training started after A/A passed. Batch 1 of 400 is verified in the log. The runner uses the 70303 archive result from A/A as the first baseline, then runs the candidate and the second seed.
- Pilot B code commit `4d686a5` passed all 186 tests. The wide menu has 312 abstract betting actions across the three streets versus 156 for OPTS_FINE, so the run uses 800 batches of 60,000 hands. It saves `output/match/policy_menu/srp.half.npz` at batch 400 and logs reach-weighted mean and reached-row p90 total variation by street. The final path is `output/match/policy_menu/srp.npz`. Both raise-size bugs are covered by tests. Solver-backed flop decisions keep the v7 options.
- Detached `output/match/menu_ab/run-b.zsh` waits for Pilot A's completed evaluation, then trains and evaluates Pilot B on stacks 100,60. Both runners stop on errors. Exact commands are in the scripts and traced logs. Per-seed comparisons print to the logs; both-seed tables and gate verdicts go to each run directory's `results.md`. No scale-up is queued.
- Pilot A completed and **passed**. Training took 29.7 min, 36.7 min including policy evaluation. Both-seed paired results were +7.66 ± 2.08 bb/100 at 40bb (z 3.68), +3.37 ± 2.67 at 60bb (z 1.26), +2.70 ± 1.95 at 30bb (z 1.39). All 30 cells and per-seed pooled values are in `output/match/depth_ab/results.md`. The running shell script was edited to add the report command, so its trailing parse error occurred after both A/B evaluations. The table was generated separately from the four completed raw NPZs.
- Pilot B started after Pilot A's evaluation. Batch 1 of 800 verified in `output/match/menu_ab/pilot-b.log`.

### Final postflop pilot results — 2026-11-04

Both pilots completed under caffeinate, sequentially, local CPU. A/A passed exactly. No scale-up is queued. Pilot A passed. Pilot B failed. All new models stay opt-in.

- A artifact: `output/match/policy_depth/40/srp.npz`, 40bb SRP, OPTS_FINE, 400 x 60,000 hands. Training 29.7 min, 36.7 min including policy evaluation.
- B artifact: `output/match/policy_menu/srp.npz`, 100bb SRP, OPTS_WIDE, 800 x 60,000 hands. The budget uses the 312/156 abstract betting-action ratio. Training 127.5 min, 355.3 min including policy evaluation. Battery/sleep stretched wall time.
- B midpoint: `output/match/policy_menu/srp.half.npz`, batch 400. Weighted mean TV from midpoint to final was 0.0805 flop / 0.0778 turn / 0.0785 river. Reached-row p90 was 0.1803 / 0.1765 / 0.1350. Strategies are still moving materially. No convergence claim.
- Both raise-size bugs fixed. Raise labels now produce their own amounts and faced raises blend the correct raise-index cells. The wide model preserves v7 solver probabilities and legal options on solver-backed flop decisions.
- Commits: `44f5c4e` for A, `4d686a5` for B. Final code test suite passed 186 tests before the B commit. Protected policy folders, server, defaults and version were verified unchanged against v7. No new model files committed.
- Operational issue: editing A's already-running shell script to append reporting caused a trailing parse error after all evaluations had finished. Reporting was rerun independently, with input shape and cell checks, using the saved raw results. Pilot B's runner finished cleanly.

Exact reproduction commands follow. The detached launch mechanism used `subprocess.Popen(["caffeinate", "-is", "zsh", script], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)`. The run scripts and traced logs are retained in each A/B directory.

```sh
base=/tmp/poker-v7.BBbxp5
mkdir -p "$base"
git archive v7 bot preflop | tar -x -C "$base"
ln -s "$PWD/output" "$base/output"

export PYTHONHASHSEED=0 STACKS=40,60,30 SEED=70303
.venv/bin/python scripts/version_match.py play "$base" v7 6000 output/match/depth_ab
.venv/bin/python scripts/version_match.py play "$base" aa 6000 output/match/depth_ab
.venv/bin/python scripts/version_match.py compare output/match/depth_ab/v7_70303.npz output/match/depth_ab/aa_70303.npz

.venv/bin/python -u scripts/match_strategy.py postflop-depth 40 srp
for seed in 70303 70404; do
  export SEED="$seed"
  # Seed 70303 baseline was already saved by A/A.
  if [ "$seed" = 70404 ]; then
    .venv/bin/python scripts/version_match.py play "$base" v7 6000 output/match/depth_ab
  fi
  POSTFLOP_DEPTHS=40,100 .venv/bin/python scripts/version_match.py play . cand 6000 output/match/depth_ab
  .venv/bin/python scripts/version_match.py compare "output/match/depth_ab/v7_${seed}.npz" "output/match/depth_ab/cand_${seed}.npz"
done

.venv/bin/python -u scripts/match_strategy.py postflop-wide srp
export STACKS=100,60
for seed in 70303 70404; do
  export SEED="$seed"
  .venv/bin/python scripts/version_match.py play "$base" v7 6000 output/match/menu_ab
  SRP_POLICY=output/match/policy_menu/srp.npz .venv/bin/python scripts/version_match.py play . cand 6000 output/match/menu_ab
  .venv/bin/python scripts/version_match.py compare "output/match/menu_ab/v7_${seed}.npz" "output/match/menu_ab/cand_${seed}.npz"
done
```

#### Pilot A full table

| Stack | Opponent | v7 70303 | Pilot 70303 | Δ 70303 | v7 70404 | Pilot 70404 | Δ 70404 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 40bb | geo | -6.02 ± 7.75 | +11.05 ± 8.16 | +17.07 ± 7.19 | +5.26 ± 8.08 | +11.46 ± 8.02 | +6.20 ± 6.99 |
| 40bb | trapper | -1.93 ± 7.77 | -0.36 ± 7.78 | +1.57 ± 6.72 | +13.94 ± 7.60 | +17.11 ± 7.44 | +3.16 ± 6.38 |
| 40bb | limper | +58.07 ± 8.02 | +62.55 ± 7.89 | +4.48 ± 5.46 | +55.03 ± 7.90 | +70.37 ± 7.98 | +15.34 ± 4.86 |
| 40bb | threebet | +1.69 ± 7.83 | +0.15 ± 7.83 | -1.54 ± 6.26 | -3.19 ± 8.01 | +8.71 ± 8.00 | +11.90 ± 6.20 |
| 40bb | adaptive | +23.52 ± 9.14 | +36.11 ± 8.17 | +12.59 ± 7.92 | +30.46 ± 8.30 | +36.33 ± 8.55 | +5.87 ± 7.32 |
| 60bb | geo | -4.40 ± 10.43 | -1.25 ± 10.69 | +3.15 ± 9.25 | +10.75 ± 10.39 | +24.45 ± 10.73 | +13.70 ± 9.20 |
| 60bb | trapper | +8.38 ± 9.68 | +5.44 ± 9.86 | -2.94 ± 8.00 | -4.10 ± 10.00 | +11.23 ± 10.18 | +15.33 ± 8.76 |
| 60bb | limper | +51.41 ± 9.69 | +50.07 ± 9.80 | -1.34 ± 6.68 | +48.21 ± 9.84 | +54.30 ± 9.95 | +6.09 ± 4.19 |
| 60bb | threebet | +0.43 ± 10.99 | +5.86 ± 11.00 | +5.42 ± 8.59 | +5.68 ± 10.88 | +8.71 ± 11.15 | +3.03 ± 8.79 |
| 60bb | adaptive | +15.64 ± 10.59 | +20.48 ± 10.48 | +4.84 ± 9.86 | +27.32 ± 10.27 | +13.73 ± 10.29 | -13.59 ± 9.59 |
| 30bb | geo | +12.06 ± 7.00 | +18.38 ± 6.91 | +6.32 ± 6.61 | +24.58 ± 7.00 | +12.38 ± 6.99 | -12.21 ± 6.71 |
| 30bb | trapper | -4.07 ± 6.34 | -1.59 ± 6.39 | +2.48 ± 6.63 | +12.49 ± 6.45 | +13.84 ± 6.53 | +1.35 ± 6.57 |
| 30bb | limper | +14.93 ± 6.72 | +26.58 ± 6.69 | +11.66 ± 3.81 | +32.19 ± 6.60 | +26.50 ± 6.63 | -5.68 ± 5.27 |
| 30bb | threebet | +5.50 ± 6.74 | +12.86 ± 6.69 | +7.37 ± 6.63 | +8.32 ± 6.73 | +18.15 ± 6.59 | +9.83 ± 6.49 |
| 30bb | adaptive | +1.76 ± 6.04 | +4.43 ± 6.02 | +2.68 ± 6.22 | +13.29 ± 6.18 | +16.54 ± 6.03 | +3.25 ± 6.01 |

| Cell | Δ 70303 | z | Δ 70404 | z | Combined Δ | Combined z |
|---|---:|---:|---:|---:|---:|---:|
| 40 / geo | +17.07 ± 7.19 | +2.38 | +6.20 ± 6.99 | +0.89 | +11.64 ± 5.01 | +2.32 |
| 40 / trapper | +1.57 ± 6.72 | +0.23 | +3.16 ± 6.38 | +0.50 | +2.37 ± 4.63 | +0.51 |
| 40 / limper | +4.48 ± 5.46 | +0.82 | +15.34 ± 4.86 | +3.16 | +9.91 ± 3.65 | +2.71 |
| 40 / threebet | -1.54 ± 6.26 | -0.25 | +11.90 ± 6.20 | +1.92 | +5.18 ± 4.41 | +1.18 |
| 40 / adaptive | +12.59 ± 7.92 | +1.59 | +5.87 ± 7.32 | +0.80 | +9.23 ± 5.39 | +1.71 |
| 60 / geo | +3.15 ± 9.25 | +0.34 | +13.70 ± 9.20 | +1.49 | +8.43 ± 6.52 | +1.29 |
| 60 / trapper | -2.94 ± 8.00 | -0.37 | +15.33 ± 8.76 | +1.75 | +6.20 ± 5.93 | +1.04 |
| 60 / limper | -1.34 ± 6.68 | -0.20 | +6.09 ± 4.19 | +1.45 | +2.37 ± 3.94 | +0.60 |
| 60 / threebet | +5.42 ± 8.59 | +0.63 | +3.03 ± 8.79 | +0.35 | +4.23 ± 6.15 | +0.69 |
| 60 / adaptive | +4.84 ± 9.86 | +0.49 | -13.59 ± 9.59 | -1.42 | -4.37 ± 6.88 | -0.64 |
| 30 / geo | +6.32 ± 6.61 | +0.96 | -12.21 ± 6.71 | -1.82 | -2.94 ± 4.71 | -0.62 |
| 30 / trapper | +2.48 ± 6.63 | +0.37 | +1.35 ± 6.57 | +0.20 | +1.91 ± 4.67 | +0.41 |
| 30 / limper | +11.66 ± 3.81 | +3.06 | -5.68 ± 5.27 | -1.08 | +2.99 ± 3.25 | +0.92 |
| 30 / threebet | +7.37 ± 6.63 | +1.11 | +9.83 ± 6.49 | +1.51 | +8.60 ± 4.64 | +1.85 |
| 30 / adaptive | +2.68 ± 6.22 | +0.43 | +3.25 ± 6.01 | +0.54 | +2.96 ± 4.33 | +0.69 |

| Stack | Δ 70303 | z | Δ 70404 | z | Combined Δ | Combined z |
|---:|---:|---:|---:|---:|---:|---:|
| 40bb | +6.83 ± 3.02 | +2.26 | +8.49 ± 2.86 | +2.97 | +7.66 ± 2.08 | +3.68 |
| 60bb | +1.83 ± 3.82 | +0.48 | +4.91 ± 3.73 | +1.32 | +3.37 ± 2.67 | +1.26 |
| 30bb | +6.10 ± 2.72 | +2.24 | -0.69 ± 2.79 | -0.25 | +2.70 ± 1.95 | +1.39 |

Gate **PASSED**. Values are bb/100 ± SE.

#### Pilot B full table

| Stack | Opponent | v7 70303 | Pilot 70303 | Δ 70303 | v7 70404 | Pilot 70404 | Δ 70404 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100bb | geo | +28.28 ± 14.44 | +4.03 ± 14.26 | -24.26 ± 12.94 | -0.21 ± 14.45 | +7.79 ± 14.99 | +8.01 ± 13.27 |
| 100bb | trapper | -23.50 ± 13.79 | -1.21 ± 13.67 | +22.30 ± 12.15 | -13.75 ± 14.70 | -3.01 ± 14.13 | +10.74 ± 12.27 |
| 100bb | limper | +69.70 ± 12.82 | +63.04 ± 12.56 | -6.66 ± 10.67 | +61.46 ± 13.10 | +64.67 ± 13.16 | +3.21 ± 9.24 |
| 100bb | threebet | +29.22 ± 16.00 | +52.51 ± 15.93 | +23.29 ± 13.04 | +5.19 ± 16.31 | +40.26 ± 16.91 | +35.08 ± 12.94 |
| 100bb | adaptive | +53.56 ± 13.24 | +57.97 ± 14.75 | +4.41 ± 13.84 | +32.16 ± 14.07 | +21.39 ± 13.98 | -10.77 ± 12.97 |
| 60bb | geo | -4.40 ± 10.43 | -4.79 ± 10.62 | -0.38 ± 8.97 | +10.75 ± 10.39 | +19.25 ± 10.77 | +8.50 ± 9.51 |
| 60bb | trapper | +8.38 ± 9.68 | -1.48 ± 9.79 | -9.86 ± 8.39 | -4.10 ± 10.00 | -3.31 ± 10.12 | +0.79 ± 8.73 |
| 60bb | limper | +51.41 ± 9.69 | +48.59 ± 9.90 | -2.82 ± 4.88 | +48.21 ± 9.84 | +42.56 ± 10.02 | -5.65 ± 4.48 |
| 60bb | threebet | +0.43 ± 10.99 | +14.48 ± 11.14 | +14.04 ± 8.85 | +5.68 ± 10.88 | +10.25 ± 10.91 | +4.57 ± 8.93 |
| 60bb | adaptive | +15.64 ± 10.59 | +31.47 ± 11.35 | +15.83 ± 10.53 | +27.32 ± 10.27 | +22.57 ± 10.95 | -4.76 ± 10.39 |

| Cell | Δ 70303 | z | Δ 70404 | z | Combined Δ | Combined z |
|---|---:|---:|---:|---:|---:|---:|
| 100 / geo | -24.26 ± 12.94 | -1.87 | +8.01 ± 13.27 | +0.60 | -8.13 ± 9.27 | -0.88 |
| 100 / trapper | +22.30 ± 12.15 | +1.84 | +10.74 ± 12.27 | +0.88 | +16.52 ± 8.63 | +1.91 |
| 100 / limper | -6.66 ± 10.67 | -0.62 | +3.21 ± 9.24 | +0.35 | -1.73 ± 7.06 | -0.24 |
| 100 / threebet | +23.29 ± 13.04 | +1.79 | +35.08 ± 12.94 | +2.71 | +29.18 ± 9.18 | +3.18 |
| 100 / adaptive | +4.41 ± 13.84 | +0.32 | -10.77 ± 12.97 | -0.83 | -3.18 ± 9.49 | -0.34 |
| 60 / geo | -0.38 ± 8.97 | -0.04 | +8.50 ± 9.51 | +0.89 | +4.06 ± 6.53 | +0.62 |
| 60 / trapper | -9.86 ± 8.39 | -1.18 | +0.79 ± 8.73 | +0.09 | -4.54 ± 6.06 | -0.75 |
| 60 / limper | -2.82 ± 4.88 | -0.58 | -5.65 ± 4.48 | -1.26 | -4.23 ± 3.31 | -1.28 |
| 60 / threebet | +14.04 ± 8.85 | +1.59 | +4.57 ± 8.93 | +0.51 | +9.31 ± 6.29 | +1.48 |
| 60 / adaptive | +15.83 ± 10.53 | +1.50 | -4.76 ± 10.39 | -0.46 | +5.54 ± 7.40 | +0.75 |

| Stack | Δ 70303 | z | Δ 70404 | z | Combined Δ | Combined z |
|---:|---:|---:|---:|---:|---:|---:|
| 100bb | +3.82 ± 5.62 | +0.68 | +9.25 ± 5.47 | +1.69 | +6.53 ± 3.92 | +1.67 |
| 60bb | +3.36 ± 3.81 | +0.88 | +0.69 ± 3.87 | +0.18 | +2.03 ± 2.72 | +0.75 |

Gate **FAILED**. Values are bb/100 ± SE.
- Final verification after both pilots: 186 tests passed in 54.35s, git diff --check passed, no pilot workers remain. All source changes committed locally. HANDOFF.md and new outputs remain uncommitted as instructed.

## Pilot A scale-up launched (2026-11-05)

- Allen approved depth-only scale-up. Validated all entering ranges and the existing 40bb SRP artifact. The plan trains 14 new OPTS_FINE models, 400 batches of 60,000 hands each, across 25/40/60bb. The alternate-open ranges use a fresh depth-specific 3bb preflop solve with the v7 sizes. The handoff cites 25bb 3-bet as a possible skip, but actual flop SPR is 1.352 at v7's 6.75bb size, above the 1.2 cutoff. All 15 cells qualify.
- The detached local runner `output/match/depth_scaleup/run.py` trains one model at a time and publishes verified NPZs without overwriting files. See `scaleup.log` and `runner.pid` in the run directory.
- After training, the runner evaluates archived v7 and the opt-in candidate at 100/60/40/25/20bb on seeds 70505/70606, 6,000 deals per cell, with PYTHONHASHSEED=0. It uses the previous exact A/A check and reports 100bb as an unchanged-depth control. The pilot gate governed permission to scale up. The expanded results are for Allen's adoption decision. Full tables go to `output/match/depth_scaleup/results.md`.
- Engine and serving code, version, and v7 policy files were left untouched. Adoption remains a separate decision.
- 2026-11-06: Scale-up completed. All 14 new OPTS_FINE models were published and the detached runner exited after both 6,000-deal seeds. Paired gains vs v7 (bb/100 ± SE) were +7.07 ± 2.86 at 60bb (z 2.47), +8.52 ± 2.19 at 40bb (z 3.89), +10.40 ± 1.43 at 25bb (z 7.29), and +4.79 ± 1.32 at 20bb (z 3.63). Each of those stacks was positive on both seeds. The 100bb control was identical deal for deal. Full results in `output/match/depth_scaleup/results.md`. Adoption is pending Allen's decision.

## Local v8 release candidate (2026-11-06)

- Candidate branch codex/v8-candidate, commit 7034923, worktree /Users/allenlong/poker-preflop-v8-candidate. Contains all 15 validated depth models and the existing realization fit required by live adaptation. The server enables depth models, preloads them and records them in decision audit fingerprints.
- Authenticated localhost /decide smoke passed at 20/25/40/50/60/100bb. The 50bb route blended 40 and 60bb. The 100bb route used the baseline. Audit metadata reported v8. Full suite passed 187 tests after packaging the existing fit.
- Ready for review before switching the live bot.

## Exact turn and river training (2026-11-06)

- Started a fresh exact-policy candidate under caffeinate with an 8-hour training budget and 8 GiB candidate cap. Targets are 131 turn and 88 river decisions from the archived exact manifest. The prior grid checkpoint is a different preflop curriculum. This run preserves literal hole cards, board, effective stack and full action history. Observed chip totals are attached to 258 public betting nodes. The existing menu also supplies a few default sizes. Readiness measures stability across individual size labels.
- Run files: `output/exact/postflop-2026-11-06/`. See `run.sh`, `candidate.status.json` and `training.log`. On completion the runner exports ready nodes to a separate `ready.sqlite`. No benchmark, promotion or server change is in the runner.
- Doug Polk's public material suggests three implementation candidates. Couple each BTN open size to its own solved range, with shallow-stack limps retained. Train blocker-sensitive bluff and bluff-catch decisions at the actual size and line, including suit swaps. Add selected off-menu sizes only at relevant public nodes, such as the small paired-flop size in his Negreanu 3-bet-pot example. Prefer training those candidate actions over prescribing a fixed action from one hand.
- 2026-11-07: At the progress check, the exact turn/river run had 13.43M iterations and 128/219 ready (70 turn, 58 river). All targets had reached the update floor. The approved Polk follow-up waits for training and export to finish before starting. Validated 52 literal targets at 25/100bb covering 2.25/2.5bb opens, a shallow limp branch, a 20% paired-flop bet in a 3-bet pot, and paired river combos facing exact 8/24bb bets. The two-hour experiment is sampled and cannot establish full opening ranges. See `output/exact/polk-followup-2026-11-07/`. No benchmarks or promotion are queued.
- 2026-11-07: The 8-hour turn/river run completed at 14,226,900 iterations and exported 129 ready nodes (70/131 turn, 59/88 river). The Polk follow-up started automatically after export. At the next check it had 21/52 ready after 846,000 iterations.
- 2026-11-07: Allen approved four more hours on the 52-target Polk candidate. Detached `resume-4h.sh` waits for the two-hour training and export, saves `two-hour.status.json`, then resumes the same candidate with a 4 GiB cap. The first export is preserved and the continuation exports `ready-after-6h.sqlite`. See `resume-4h.log`.
- 2026-11-07: The Polk continuation finished on time at 18,274,900 cumulative iterations and exported 20/52 ready nodes (12/12 river, 7/12 flop, 1/28 preflop). The two-hour export had 19/52 (10 river, 7 flop, 2 preflop). Both exports are preserved. Extra training improved river readiness while preflop remained unstable.
- 2026-11-07: Allen approved another three hours for the unready Polk targets (5 flop, 27 preflop at launch). Resumed from 18,274,900 iterations using phase 2's scheduler, which prioritizes targets that currently fail readiness. Raised the disk cap from 4 to 6 GiB to leave room for three more hours. Verified the detached run advanced. The six-hour export is preserved. See `resume-3h.log` and the planned `ready-after-9h.sqlite`.
- 2026-11-07: The three-hour Polk continuation finished at 25,927,300 cumulative iterations and exported 21/52 ready spots (12/12 river, 7/12 flop, 2/28 preflop) to ready-after-9h.sqlite. Net gain of one ready preflop spot vs. the six-hour checkpoint.
- 2026-11-07: Resumed the Polk candidate from 25,927,300 iterations for an approved four additional hours. Verified progress under the phase 2 scheduler, starting with 31 unready spots. Disk cap 6 GiB. See resume-to-13h.log. The runner exports ready-after-13h.sqlite.
- The four-hour Polk continuation completed at 35,456,100 cumulative iterations. The thirteen-hour export has 22/52 ready spots (12/12 river, 8/12 flop, 2/28 preflop), up one flop spot from nine hours. Candidate size 5.70 GiB. Export ready-after-13h.sqlite.
- Resumed the Polk candidate from 35,456,100 iterations for four additional hours, prioritizing the 30 spots still below the stability threshold at launch. Verified advancement. Raised the disk cap from 6 to 8 GiB because the checkpoint was already 5.7 GiB. The runner logs to resume-to-17h.log and exports ready-after-17h.sqlite.
- 2026-11-08: Seventeen-hour export completed at 42,768,400 iterations with 22/52 spots ready (12 river, 8 flop, 2 preflop). Resumed for seven hours with priority on the 30 remaining spots. Raised disk cap to 12 GiB for headroom from the 6.8 GiB checkpoint. Verified the detached run advanced. See resume-to-24h.log and planned ready-after-24h.sqlite.
- 2026-11-08: Seven-hour continuation ended at the time limit with 61,037,400 cumulative iterations and exported 23/52 ready spots (12/12 river, 8/12 flop, 3/28 preflop). One preflop spot gained since the seventeen-hour export. Candidate size 9.47 GiB. Export ready-after-24h.sqlite.
- 2026-11-08: Read-only 24h diagnosis. All 52 targets cleared the update floor. Preflop median 1.34M updates and 17.3% TV at the last completed doubling (5% gate). Comparing the final average to the most recent stored strategy, 20/28 preflop exceed 5% at exact sizes and 13/28 still exceed 5% with actions grouped. Two of three exported preflop rows and two of eight exported flop rows have moved over 5% since their last recorded stability check. All 12 river rows show no measurable movement. Recommendation: freeze the run, add a fresh-window stability check before considering promotion, and use a compact suit-canonical preflop study at 25/100bb with 2.25/2.5 opens, shallow limp and a limited 3-bet menu. Leave current serving thresholds intact.

## River and compact preflop checks (2026-11-08)

- Results and scripts in `output/exact/polk-diagnosis-2026-11-08/`. Frozen 24-hour river export versus depth-aware v8, 12 specific spots on the same board, two fresh seeds and 500 paired plays per spot per seed. Uniform-card results +10.39 and +10.46 bb/visit. Action-kind-weighted results +16.89 and +14.99 bb/visit. All roots served, zero illegal actions. AsJc lost at both sizes on both weighted seeds. The weighted replay does not infer the range specific to the exact bet size and all targets share the same public line until the river bet. This is a narrow spot check.
- Fresh river training used 450k independent iterations with 150k warm-up and two disjoint 150k windows. Only 2/12 spots had positive new average-strategy mass in both windows. Both moved over 5% between windows (12% and 29% TV) and disagreed strongly with the frozen policy. River fresh-window stability remains unverified. Keep frozen policies offline.
- Compact preflop at 25/100bb used 169 suit classes, a legal minimum raise, 2.25/2.5bb opens, limp, jam and one explicit nonminimum 3-bet per open. Two seeds, 600k iterations per seed and two disjoint 200k post-warm-up windows. Median root TV 12.1%–13.6%, with 40–49/169 classes clearing 5% per depth/seed. Paired forced-open rollouts favored 2.25bb by 0.039–0.081 bb at 25bb and 0.215–0.378 bb at 100bb, on the 90%–94% of draws supported by both frozen continuations. These EVs use the verified older leaf fit, not v8 postflop. Recommendation: retain 2.25bb, and improve fresh river sampling and exact-size range conditioning before another adoption review.
- 2026-11-08: Size-conditioned river follow-up enumerated all 990 compatible opponent combos for each of 12 spots and exactly integrated the v8 continuation after each candidate root action. V8 assigns zero probability to the literal 8bb and 24bb river bets on this line, so the exact-size posterior is undefined. Three log-size kernels around recorded aggressive chip totals gave equal-spot gains of +4.58 to +4.77 bb per visit for the frozen root policy, with 9/12 positive under each kernel. Two independent 4,096-draw windows agreed on the best allowed root action in all 12 spots and all kernels. That is stability of a fixed-v8 response estimate, not independent self-play policy convergence. Results and script in output/exact/polk-diagnosis-2026-11-08/river-size-conditioned.json and river_size_study.py.
- 2026-11-08: Trained an offline river subgame before the first river bet, with the literal 8bb and 24bb bets in the legal menu. Fixed entry ranges came from v8's observed pre-river line with a 0.30 log-size kernel and 1% uniform support. Deal sampling rejects overlapping cards. Two independent 300k-iteration seeds both used both bet sizes (8bb 14.7%/16.7%, 24bb 10.2%/10.6% of entry marginal before hero-card filtering). After filtering known hero cards and normalizing, inferred range TV between seeds was 49%–52% at 8bb and 62%–64% at 24bb. Only 9/12 and 10/12 response spots had strategy mass in both post-warm-up windows, with 2 and 0 clearing the 5% window check. Comparable rows got only 1–37 updates per window. Next experiment should oversample rare target hands and paths with importance corrections. Results in output/exact/polk-diagnosis-2026-11-08/river-training/results.json.
- 2026-11-08: Guided river experiment completed two fresh seeds at 300k iterations each. BTN updates used an 80% target-hand mixture and 80% exact-bet path mixture with importance corrections. All 12 response spots had strategy mass in both windows and 5,369–5,671 raw updates per window versus 1–37 among comparable unguided spots. Only 3/12 and 2/12 passed 5% window stability, with median movement 14.0% and 22.2%. The conditional bet ranges still differed by 67%–71% across seeds. This resolves sparse visits for target responses but does not establish a stable policy or range. See output/exact/polk-diagnosis-2026-11-08/river-guided/results.json.
- 2026-11-08: Continued copies of both guided river checkpoints to 600k iterations per seed. BB updates used a 50/50 blend of the original marginal and a flatter square-root marginal, corrected by the exact importance ratio. Within-seed stability improved to 7/12 and 6/12 at the 5% threshold in the last windows (previously 3/12 and 2/12). Only 5/12 matched across seeds, with 21.8% median TV. Size-conditioned range TV across seeds was still 67%–69% for 8bb and 71%–73% for 24bb. Continued training and the sampler change were applied together. Results in output/exact/polk-diagnosis-2026-11-08/river-guided-bb/results.json.
- 2026-11-08: Started the approved deterministic river solve under detached caffeinate, sequentially solving the fixed 100bb river line with nominal and two alternate v8-derived entry priors. Preserves the complete existing river menu, with 934 decision nodes and 1,070,190 ordered compatible deals. Dense terminal payoff checks passed for both seats. Gates and launch outputs in output/exact/polk-diagnosis-2026-11-08/river-deterministic/. All results are offline.
- 2026-11-08: Deterministic river solve finished for all three priors. Exploitability was 0.0493, 0.0172 and 0.0179 bb/deal for bandwidths 0.30, 0.15 and 0.60, below the 0.05 limit. The response gate failed for all three. Aggregate 8bb bet frequency was 0.085%–0.194%, 24bb was 0.005%–0.020% (0.5% floor). Worst nominal root action regret was 4.20–5.01 bb/visit (0.10 limit). The best action agreed across priors for all six 8bb hands but varied for five of six 24bb hands. Nominal strategy improved mean root EV by 3.25–5.69 bb/visit against projected v8 root actions in this solved-continuation comparison, with 8/12 positive for every prior. Up to 9.98% of an individual v8 action distribution was mapped to a legal raise. Keep the river policy offline. Results, action EVs and three strategy snapshots in output/exact/polk-diagnosis-2026-11-08/river-deterministic/full/. The launcher attempted a restart after completion, which the existing-output guard rejected. The launcher was removed and no training process remains.

## v8 release validation (2026-11-08)

- Started sequential local validation of candidate 7034923 under caffeinate. Full suite passed 187 tests. Candidate A/A with PYTHONHASHSEED=0 and seed 70303 matched all 20 cells deal for deal at 250 duplicate deals per cell. The follow-up compares v7 and v8 at 30/50/80bb and the 100bb control, on seeds 70303 and 70404 at 6,000 duplicate deals per stack/opponent/seed. Outputs are in output/match/v8_release_validation/.
- Replayed 219 archived turn/river decisions. All probability distributions and depth weights checked out. One raw engine bet was below the legal minimum (0.67bb). Authenticated localhost /decide reproduced it and returned the legal 1bb bet. The demo log also produced eight unique v8 decisions across all four streets over 31 HTTP requests.
- Both v8 validation seeds finished with no runner errors. Paired deltas vs v7 (bb/100 ± deal-level SE) were +4.44 ± 2.12 at 30bb, +5.28 ± 2.66 at 50bb, -5.31 ± 3.56 at 80bb, and exactly zero at 100bb on both seeds. The 80bb estimate was negative on both seeds and its combined 95% interval includes zero. Treat the 60–100bb interpolation as unresolved. All 15 candidate policy files matched the scale-up artifacts byte for byte. Full report in output/match/v8_release_validation/results.md.
- Started the approved 70/80/90bb interpolation follow-up using the same v7 and v8 builds, two fresh seeds (70707 and 70808), PYTHONHASHSEED=0 and 6,000 duplicate deals per cell after a 250-deal A/A. The runner is detached under caffeinate. Outputs in output/match/v8_deep_blend_validation/.
- Completed the 70/80/90bb interpolation follow-up. A/A matched all 15 cells exactly. Fresh two-seed v8 minus v7 deltas (bb/100 ± deal-level SE) were -0.19 ± 3.28 at 70bb, +0.94 ± 3.52 at 80bb and +2.18 ± 3.71 at 90bb. Every depth changed sign between seeds. Combining the two earlier 80bb seeds with the fresh ones gives -2.18 ± 2.50 bb/100 (approximate 95% interval -7.09 to +2.72). A broad regression is unconfirmed. No worker remains. Full tables in output/match/v8_deep_blend_validation/results.md.
- Started a native 80bb SRP pilot under detached caffeinate, with one model and the existing OPTS_FINE menu. A/A on the isolated build matched the v8 candidate exactly across all five opponents before training. Solved and validated the 80bb entering ranges using the existing 2.25bb open. Training began at 400 batches of 60,000 samples. After artifact validation the runner compares the native SRP against the 60/100bb blend at 80bb on seeds 70909 and 71010, 6,000 duplicate deals per opponent, with PYTHONHASHSEED=0. Gate requires both seeds positive and an approximate pooled 95% lower bound above zero. All other pot types use the existing v8 models. See output/match/v8_native80_srp/run.log and the planned results.md.
- Native 80bb SRP pilot completed all 400 batches in 72.6 minutes and passed artifact validation. Paired A/B against the v8 blend gave +1.17 ± 4.42 and +3.06 ± 4.74 bb/100, pooled +2.11 ± 3.24. The gate failed because the approximate 95% lower bound was -4.23 bb/100. The pilot artifact remains in its isolated build. Full tables in output/match/v8_native80_srp/results.md.

## Claude Code handoff receipt

- 2026-11-08: Added the current v8 index in `docs/claude-v8-handoff.md` and linked it from `CLAUDE.md`. Claude Code session `5c431be9-b454-4403-ad5d-573ff8bafe46` confirmed the candidate commit, test count, pilot and river gate outcomes, and future work. The full experiment evidence remains indexed in the guide.
- 2026-11-08: reviewed Codex v8 candidate (branch codex/v8-candidate, 7034923, worktree ~/poker-preflop-v8-candidate; not tagged/pushed): depth postflop models 25/40/60bb x 5 pots, opt-in engine, server enables depths on that branch only. 187 tests pass. My fresh-seed check (71313, 4000 deals) v8-v7: 30bb +8.6±3.5, 50bb +12.7±4.6, 80bb -1.3±6.1 (geo -38.9±14.3), 100bb identical. 80bb unproven and it's the live median depth. Wide menu pilot failed its gate; native 80bb SRP pilot failed its gate.
- 2026-11-08: v8 tuned (codex/v8-candidate, commit after 7034923): nearest depth model instead of blend (blend lost at 70/90bb). Seed 71818 v8-v7: 20bb +5.2, 25 +9.5, 30 +13.8, 40 +11.6, 50 +13.4, 60 +12.3, 70 +10.9 (SE 1.9-4.6), 80/100 identical to v7. 188 tests pass. Not tagged, merged or pushed; Allen to decide.
- 2026-11-23: Bot2 UHbot_v1 is registered for S16 and connected from the latest v8 candidate (d2d908a plus uncommitted profile/CLI changes). See the candidate worktree HANDOFF.md for UUID, process IDs, independent output/chipzen2 storage and validation. Full suite 223 passed. Nine-opponent smoke average +1.06 win percentage points. No Bot1 history or scouting was copied.
