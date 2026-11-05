# Mathematical audit of the HammerTime time-loss formulation

Recorded 2026-11-05 on branch `dev/gnnv5`. The evidence comes from read-only diagnostics on the authentic 2023 normalized source (22 races, 420,692 `mini_sector_v1` labels) and from the two completed GNNv4 runs. Raw JSON is in `.local/research-history/r2-formulation-audit-20261105.json` (ignored by Git). No model was trained for this audit.

## 1. The acceptance targets came before any real-data result

`claude.md` §9 sets R² 0.68–0.82, "XGBoost R² about 0.50 expected", and a DRS-train loss of 0.4–0.8 s per lap (0.10–0.80 s in the 100-tier config). These were written while sector durations came from a prescribed synthetic sine/hash/wake formula (ASSUMPTIONS A13, "previous behavior"). The 50-tier wake priors (≈35% downforce loss below 0.8 s) describe pre-2022 cars. For the 2022 regulations, F1 targeted ≈4% loss at 20 m and ≈18% at 10 m. Reported measurements were ≈95% / ≈85% downforce retained in 2022, degrading by 2025 ([The Race](https://www.the-race.com/formula-1/exclusive-new-data-f1-aero-losses-ruining-close-racing.md); [formula1.com](https://www.formula1.com/en/latest/article/10-things-you-need-to-know-about-the-all-new-2022-f1-car.4OLg8DrXyzHzdoGrbqp6ye)). For 2023 the wake signal is physically small.

## 2. Feasibility of the R² gate

Mean `DeltaT_Sector` by gap during the sector (`AvgGap`):

| Gap (s) | Mean (s) | Std (s) | Labels |
|---|---|---|---|
| < 0.5 | +0.116 | 0.465 | 30,682 |
| 0.5–1.0 | +0.049 | 0.225 | 68,554 |
| 1.0–1.5 | +0.034 | 0.202 | 44,958 |
| 1.5–2.0 | +0.024 | 0.179 | 36,489 |
| 2.0–3.0 | +0.016 | 0.176 | 52,099 |
| ≥ 3.0 | +0.012 | 0.194 | 187,891 |

Explained-variance ceiling, Var(E[y | bins]) / Var(y), with 95% CIs from a race bootstrap:

| Predictor | Ceiling | 95% CI |
|---|---|---|
| Gap bins only | 0.015 | 0.010–0.025 |
| Gap × mini-sector bins | 0.030 | 0.024–0.057 |
| Gap × mini-sector bin means fitted on training races, scored on test races | −0.003 | — |

Traffic gap therefore explains about 1–3% of label variance. Achieving R² ≥ 0.68 would require explaining non-traffic noise, which is mostly measurement and driving variability (clean-air lap-to-lap residual correlation median 0.19). **The R² gate is not attainable for this estimand by any model.** GNNv2's 0.095 is already above the gap-only ceiling, so it draws on own-car state, not traffic. The gate is unchanged pending review (OPEN_QUESTIONS #25).

## 3. Target-definition defects (`src/target.py`)

1. **Zero-point offset.** The baseline is the clean-air median, but the target is right-skewed. Clean-air mean +0.0116 s against median 0.000 gives an offset of ≈ +0.23 s per 20-sector lap with no traffic. This biases lap sums, the DRS gate and the clean-air test.
2. **Scale dependence.** By baseline-duration quintile, the mean goes from −0.003 to +0.057 s and the std from 0.19 to 0.29 s. An absolute-seconds target with an unweighted loss over-weights long sectors.
3. **Boundary artifact.** Mean by mini-sector rises to +0.050 at 17 and falls to −0.026 at 19. Integrated distance undershoots by about 1.2% (median lap scale 0.988), so the last sectors are mis-sized.
4. **Outcome-window, race-order gap.** `AvgGap` is the race-order gap averaged over the predicted sector itself. It defines clean air and drives both physics tests.
5. **Fallback baselines.** 8.7% of (race, driver, sector) groups use a team or grid baseline. Per-driver clean-air mean std is 0.027 s, so this effect is minor.

## 4. Gate specification defects

- **DRS-train gate.** Observed traffic loss on held-out complete DRS-train laps is ≈1.15 s/lap (per-sector estimate, GNNv4 dense test pass), above the 0.80 s upper bound. A perfect predictor would fail it.
- **Clean-air test.** It requires mean |prediction| ≤ 0.05 s, which rewards predicting zero. The observed clean-air mean is +0.0116 s/sector. A calibration test should compare the mean prediction with the observed mean.

## 5. Model and data-path defects

- **Self-loop attributes (GAT path).** `_ensure_self_loops` writes RBF = 1 (a 0 s gap) next to 0 in the z-scored gap/Δv columns (the *mean* gap and closing speed). Every car appears to follow a car at zero gap. Fixed by an opt-in typed self-loop channel (`model.self_loop_mode`).
- **Unknown target sector.** The label is the sector entered 1.25 s after the last input. Its identity, length and curvature are known at prediction time but are not inputs. Addressed by `circuit_context_v4` target-sector conditioning.
- **Aero head identifiability.** The additive aero head and the GNN both see the gap, so the head's coefficients are not uniquely the aero effect. It also uses current-frame curvature. Addressed by the additive architecture, where only the interaction branch sees leader features.
- **Selection noise.** Stride-1 windows are near-duplicates. Early stopping on 3 validation races swings validation R² between 0.07 and 0.17 per epoch. A single 4-race test split has no uncertainty estimate. Training (Huber), selection (MAE) and the gate (R²) are three different criteria.
- **Concurrent cohort build race.** Simultaneous launches crashed with `Directory not empty`, and killed builds left staging folders. Fixed by an exclusive lock and stale-staging cleanup.

## 6. What GNNv4 showed

- **Default target:** test MAE 0.0938 against 0.0925 s for always-zero. R² 0.041 (GNNv2 0.095). Overfitting began at epoch 4. Predictions rank traffic correctly but are compressed by about ×3.
- **Official-sector target:** no held-out skill. The DRS "pass" reflects the aero head's initial values.

## 7. Redesign

See the plan implemented on this branch:
- a pace model (`src/pace_model.py`);
- shape-constrained interaction models, including a censored "potential pace" formulation (`src/interaction_model.py`);
- an evaluation protocol with race-grouped CV, bootstrap CIs, noise-ceiling normalization, Student-t NLL/CRPS and conformal intervals (`src/evaluation_protocol.py`);
- a release/catch event study (`src/traffic_events.py`);
- parameter-recovery simulation (`tools/simulate_recovery.py`);
- a neural additive model (`model.architecture: additive_v5`).

Review-gated estimands and gate proposals are recorded in `OPEN_QUESTIONS.md`.
