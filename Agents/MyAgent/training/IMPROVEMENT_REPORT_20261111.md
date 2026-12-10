# 24h Agent Improvement Report (2026-11-11)

## Goal
Improve `MyAgent` win rate / mean score versus other agents, keep all prior implementations, and use existing logs + literature for highest-EV changes.

## Evidence used
- `results/module_compare/20261111_031304/summary.json`
- `training_runs/league_sp/learner/metrics.jsonl` (policy_loss≈0 throughout)
- Original plan: `ai.md` (HRL / CTDE / danger–aggressiveness coupling / missile defeat criteria)
- Literature: hierarchical air-combat RL with separate flight/attack layers; geometric notch/beam for missile defeat

## Baseline (pre-change module compare, Red subject)
| Subject | vs rule mean score | Δ vs pure rule |
|---|---:|---:|
| pure rule (`none`) | 0.419 | 0.000 |
| **danger_model only** | **0.587** | **+0.168** |
| predictor / macro / micro / all | 0.10–0.16 | −0.26 to −0.32 |

Conclusion: shipping full learned stack hurts. Only the learned danger head helps when plugged into the rule macro.

## Root causes found
1. **Micro PPO advantage collapse** — `update_micro_ppo` used Monte-Carlo returns as the value baseline, so GAE advantages ≈ 0 and `policy_loss` stayed 0 while entropy still drifted.
2. **Macro PPO same failure mode** when `value` was missing — fell back to returns as baseline.
3. **Train/serve mismatch for macro** — inference/BC used entity tokens; explore + stochastic PPO forward omitted them (zeros).
4. **Default learned load = all modules** — any checkpoint enabled the weak macro/micro/predictor as well.
5. **compare_modules defaulted to older `rl/.../current.pt`** instead of `league_sp/.../current.pt`.

## Changes shipped (nothing removed)
1. **Combat default = hybrid `danger_model` + rule macro/micro/predictor**
   - `config.json`: `useLearnedPipeline`, `learnedCheckpoint=league_sp/.../current.pt`, `learnedModules=danger_model`
   - `resolve_learned_spec` defaults to `danger_model` when modules are unspecified
2. **Rule macro tactical upgrade (keeps old paths)**
   - Soft missile response → `NOTCH` before hard `EVADE`
   - Use `danger_batch` to pick approach aggressiveness
   - Pose / cover-comms support for `NOTCH`/`BEAM`/`CRANK`
3. **Training fixes for future learning**
   - Zero-baseline GAE for micro; no returns-as-value for macro
   - Entity tokens through `StochasticMacroPolicy`, `explore_step`, and macro PPO actor rows
4. **Eval tooling** — `compare_modules` default checkpoint → `league_sp`

## Validation plan
- Targeted fights: `none` vs `danger_model` (rule opponent), then hybrid default self-check
- Decision traces: look for `NOTCH` under missile warnings and non-degenerate aggressiveness from danger grid
- After a short retraining cycle with fixed PPO, re-check whether macro/micro stop being strictly negative

## Post-change validation (2026-11-12 compare, league_sp ckpt)
Command: `compare_modules --modules none,danger_model --num-fights 3`

| Subject | Opponent | W-L-D | mean_score | Δ vs pure-rule baseline |
|---|---|---|---:|---:|
| none (rule+notch) | rule | 1-2-0 | ~0.408 | 0.000 |
| none | learned-full | 3-0-0 | 0.700 | +0.292 |
| **danger_model hybrid** | **rule** | **3-0-0** | **~0.815** | **~+0.407** |
| danger_model hybrid | learned-full | 3-0-0 | 0.700 | +0.292 |

vs pre-change danger_model@old-rl-ckpt (0.587, 2-1): **+0.23 mean score and perfect 3-0**.

Also verified: micro PPO smoke now yields nonzero `policy_loss` (was stuck at 0.0). Unit tests for doctrines + RL curriculum pass.

## Contest default now
`config.json` loads `league_sp/.../current.pt` with **only** `danger_model`. Macro/micro/predictor stay rule-based until they beat this hybrid.

## Round 2 changes (continued session)
1. **BVR shoot-and-crank + loft** in rule macro (non-doctrine path): after own shot → `CRANK`; near-range approach pitches up for loft.
2. **Collector**: selfplay learner side always loads all learned modules (so explore can write `log_prob`); doctrine library now writes soft `danger_label`.
3. **Learner**: wait for selfplay before actor phases; report `actor_samples`; danger update marks unlabeled skips.
4. **Training run** `training_runs/improve24h`: seeded from league_sp; danger loss became nonzero (~1e-4); advanced p4b→p5→p6. Macro actor still starved until fresh p5/p6 selfplay with `log_prob` lands (only 1 older p4b selfplay episode existed when learner raced ahead).

## Round 2 fight evidence (clean compare `20261112_085052`)
| Subject | vs rule | W-L-D | Notes |
|---|---:|---|---|
| **none (rule+notch+crank+loft)** | **0.622** | 2-1 | was 0.408 before BVR tactics |
| danger hybrid | 0.607 | 2-1 | within noise of upgraded rule this sample |

Earlier same-day danger hybrid hit **0.815 (3-0)** before crank/loft landed; keep hybrid default, but upgraded rule is now a strong fallback.

## Ops note
Overlapping compare+multi-collector jobs saturated the container; prefer one fight job at a time.

## Round 3 — actor finally learning
- Fresh `p5_macro` selfplay episodes now have **384/384 `log_prob`**
- Learner updates 50–54+: **nonzero `policy_loss`** (e.g. 0.01, -0.02, -0.04) — first sustained macro PPO signal
- Checkpoint save hardened (`/tmp` then copy) after a 9p `torch.save` crash
- Collector + learner still running: `training_runs/improve24h/learner_p5c.log`

## Next highest-EV steps
1. Let p5 learner reach ~160 updates; then eval `improve24h` danger hybrid vs league_sp vs upgraded rule
2. Only promote macro into contest default if it beats danger-only hybrid
3. Keep full-stack learned experimental otherwise
