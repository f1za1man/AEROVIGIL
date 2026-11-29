# Project audit

Plan Step L: the whole project checked end to end, so that nothing is mixed up and no
result is wrong or misleading. Every check below ran on the real files the results were
computed from. Written by

    python src\aerovigil\evaluation\audit.py --clone

which re-runs every check (about 25 minutes with the fresh-clone test). Status:
**PASS** the check holds; **EXPLAINED** it does not hold literally, and the measured
reason is given; **FAIL** something is wrong (none may remain).

Result: 20 pass, 5 explained, 0 fail (29 Nov 2026).

| # | Section | Check | Status |
|---|---|---|---|
| 1 | Data and splits | Every flight in the base report loads; no duplicate flight IDs; row counts match | **PASS** |
| 2 | Data and splits | Normal flights contain no attack rows; attacked flights have sensible onset times | **PASS** |
| 3 | Data and splits | Train / validation / test are flight-disjoint; unseen-mission sets are mission-disjoint; a test proves no window crosses splits | **PASS** |
| 4 | Data and splits | No test flight is used for training, tuning, normalisation, noise tuning, threshold calibration or attacker practice | **PASS** |
| 5 | Time, units and sensor quirks | No code converts a row count to time with a fixed rate; time comes from timestamps | **PASS** |
| 6 | Time, units and sensor quirks | Every running sum over IMU data drops the NaN dropout rows first | **PASS** |
| 7 | Time, units and sensor quirks | Wherever filter times are compared with flight times, the IMU start offset is handled | **PASS** |
| 8 | Time, units and sensor quirks | Units are consistent: metres, m/s, seconds, alarms per flight-hour | **PASS** |
| 9 | Fair comparison | Every detector uses the same 1 alarm/flight-hour budget and the same refractory period, calibrated only on non-test normal flights | **PASS** |
| 10 | Fair comparison | Every false-alarm rate reports alarms, hours and the 95% bound; the cross-validated rate is used where available | **PASS** |
| 11 | Fair comparison | Every detector is scored on the same test flights | **PASS** |
| 12 | Results sanity | Detection never gets worse as the drift gets faster for the same attack shape, unless explained | **EXPLAINED** |
| 13 | Results sanity | No ROC-AUC below 0.5 and no perfect result left unexplained; perfect results are checked for leakage | **EXPLAINED** |
| 14 | Results sanity | The Kalman filter's innovations behave as its noise model says on normal flights | **EXPLAINED** |
| 15 | Results sanity | Delays and displacements are non-negative | **PASS** |
| 16 | Results sanity | Seed-to-seed spread is reasonable; no single seed drives a headline number | **EXPLAINED** |
| 17 | Results sanity | Known artefacts are labelled wherever they appear | **PASS** |
| 18 | Consistency across the project | Every number in the README, the model card, the data card and the figure captions matches the result file it comes from | **PASS** |
| 19 | Consistency across the project | The threat-model table matches the results it is built from | **EXPLAINED** |
| 20 | Consistency across the project | Plan module names and repo module names are used consistently | **PASS** |
| 21 | Consistency across the project | No stale outputs from old runs remain unmarked; every figure is newer than the final results | **PASS** |
| 22 | Code hygiene | black, ruff and the full pytest suite pass | **PASS** |
| 23 | Code hygiene | No stray duplicate files or unused diagnostics | **PASS** |
| 24 | Code hygiene | A fresh clone plus the README steps reproduces the headline figure | **PASS** |
| 25 | Code hygiene | No hard-coded personal paths | **PASS** |

## Found and fixed during the audit

| Found | Done |
|---|---|
| Linux CI failed: FIGURES.md listed data files with Windows back-slashes | paths stored with forward slashes; a test now rejects back-slashes; SVGs made byte-identical on rebuild (fixed ids, no date) |
| `C_all_detectors.csv` had no 95% false-alarm bound for the two LSTMs | filled with the same rule as the classical models (mean over seeds of each seed's bound); `run_all.py` rebuilt the table |
| The supervised LSTM's unseen-mission false-alarm rate (8.8/h) is a mean that two of five seeds drive (15.6 and 19.6/h; the others 2.3-3.4/h, all on the held-out random mission) | the README and the model card now give the per-seed range next to the mean |
| README / notes said 41 synthetic attacks stay under 2 m and 2 ramps reach the 500 m cap | measured: 86 (41 position-only + 45 velocity-consistent) and 4 (2 draws x 2 modes); README corrected; the old switch-on overshoot is now labelled there too |
| Two Kalman figure notes blamed a 'slow bias over long flights' for the CUSUM climbing on normal flights | measured: flight length does not matter (correlation 0.01); the position innovation's offset follows the flight's mean velocity (correlation 0.9); notes corrected. A GPS delay in the filter was tested as a fix and rejected (see Explained) |
| The logging-rate facts ('125 or 250 Hz', '172 rows/s') and the M2 duration figure described the dataset's Merged CSV, which only the first version used | measured on the v2 base table: gps.csv logs every 4 ms in all flights, repeats 34% of its timestamps, leaving 153-221 rows/s (mean 182); flights are ~10% longer than in Merged. M2 figures, README and data card corrected (no result used a row-count clock, so no number changes) |
| Data card: dropouts 'about 8% of rows' | measured 7.6-8.9% per stream, 11.8% of rows miss at least one stream |
| M10 caption: ARI 0.09-0.16 | measured 0.06-0.16 (the fused detector's clustering was left out); caption corrected |
| The FilterPy cross-check read v2 flights without dropping the IMU dropout rows | now drops them; re-run: our filter matches FilterPy to 1e-14 on 3 real flights. The filter input now refuses dropout rows outright |
| 35 first-version scripts, 1 config, 4 docs and 3 result files that nothing used | removed with the owner's agreement (see Code hygiene) |
| `consistency/diagnose_quaternion.py` no longer ran: it imported a helper removed earlier, which also smoothed over a fixed 250 rows ('2 s at 125 Hz') and used test flights; its final line named the NED frame as best on a 0.002 m/s^2 tie | the helpers now live in the tool, smooth over 2 s of `t_s`, read training flights, and break ties on the vertical error; re-run: order (x, y, z, w) with median tilt 11 deg, convention body_to_world / specific_force / ENU, as the project uses |
| The audit's own personal-path check spelled out this computer's user name | the name is now read from the computer when the check runs |
| An example command in `compare_trees.py` named a folder on this PC | replaced with a placeholder |

## Data and splits

### 1. Every flight in the base report loads; no duplicate flight IDs; row counts match

**PASS.** 360 base files open, each holds exactly one flight id and the row count of `data/interim/module03_v2/base_report.csv` (9,149,362 rows in all); 216 attacked / 144 normal; per mission (flights, attacked): curved 108/72, random 144/72, straight 108/72; the split file lists the same 360 flights.

### 2. Normal flights contain no attack rows; attacked flights have sensible onset times

**PASS.** 144 normal flights: every label column is 0 and the GPS equals the unspoofed raw GPS, except 37 rows on 31 flights that differ by about one step of the 7th decimal of a degree (0.11 m; largest 0.151 m), rounding between the dataset's two GPS files. 216 attacked flights: onset 1.2-26.1 s (median 5.4 s, at most 20% into the flight), onset <= ramp end <= spoof end <= flight end on every flight, and no row is spoofed without the dataset's label. On 132 flights the label stays on for up to 417 rows (about 2 s) after the offset has fallen below 1 m; those rows are phase 4 (post-attack), which is why Module 03 v2 measures the phases instead of trusting the label.

### 3. Train / validation / test are flight-disjoint; unseen-mission sets are mission-disjoint; a test proves no window crosses splits

**PASS.** Each of the 360 flights is in exactly one split (252/54/54, seed 42); missions per split: test curved 16, random 22, straight 16; train curved 76, random 100, straight 76; validation curved 16, random 22, straight 16. All 1,587 synthetic attacks sit in their source flight's split. `tests/evaluation/test_no_leakage.py` (windows, sequences, calibration sets, the seen and the three unseen-mission protocols, on the real files): 11 passed in 10.15s.

### 4. No test flight is used for training, tuning, normalisation, noise tuning, threshold calibration or attacker practice

**PASS.** Traced step by step:

| Step | Fitted / chosen on | Evidence |
|---|---|---|
| Feature normalisation (M3) | 252 training flights, clean phases | `src/aerovigil/preprocessing/normalize_features_v2.py:65` (skips every non-training flight) |
| IMU convention (M6) | normal training flights | `src/aerovigil/kalman/calibrate_imu.py:88` (training split only) |
| Filter noise tuning (M6) | normal training flights | `src/aerovigil/kalman/tune_noise.py:54` (training split only) |
| Chi-square / CUSUM thresholds (M6) | normal time of train + validation flights (3.91 h) | `configs/kalman/kalman.yaml` calibration_splits: [train, validation] |
| Consistency threshold (repo M09) | 51 `calib` normal training flights | `consistency.evaluate.jobs()` re-run: every calibration flight is a training flight |
| Velocity / fused thresholds (repo M10) | normal train + validation flights (4.50 h) | `src/aerovigil/fusion/fuse.py:307` (train + validation normals) |
| Physics protocols (M9) | seen: train + validation normals; unseen mission: the two other missions; CV: the other folds | `src/aerovigil/evaluation/physics_protocols.py:336` (fit normals) |
| CUSUM k choice (M9) | validation attacks | `src/aerovigil/evaluation/physics_protocols.py:126` (validation flights only) |
| Classical models and LSTMs (M5, M7, M9) | training windows; thresholds on clean validation / `calib` windows | `tests/evaluation/test_no_leakage.py` (previous check) |
| Adaptive attacker practice (M8, Step D) | 5 normal validation flights; exam on test flights | `src/aerovigil/adaptive/search.py:255` (practice flights) |
| Adversarial hardening (Step D) | attacks on train + validation flights; retrained on training windows only | `src/aerovigil/stealth/harden.py:143` (training windows) |
| Explanation normals (M10) | clean training flights | `src/aerovigil/explain/reasons.py:110` (training flights) |
| int8 setting (M11) | validation windows | `src/aerovigil/edge/benchmark.py:12` (validation windows) |
| Fallback variant (M12) | validation flights | `src/aerovigil/mitigation/run.py:360` (validation coasts) |


## Time, units and sensor quirks

### 5. No code converts a row count to time with a fixed rate; time comes from timestamps

**PASS.** 31 lines in `src/aerovigil` mention 125, 250, 172, HZ or rate_hz; each is a display setting, a comment on the fixed 125 Hz bug, a resampling onto a time grid built from timestamps, or the Kalman filter's own 10 Hz tick (listed in `RATE_ALLOWED` in this script). Module 06 counts normal hours as valid ticks x 0.1 s; on all 360 real flights that gives 11.682 h against 11.682 h from the tick timestamps (ticks jitter 0.084-0.112 s with the logs' 4 ms time step but average 0.1 s).

### 6. Every running sum over IMU data drops the NaN dropout rows first

**PASS.** Every running sum over IMU data starts from rows with `aligned_all == 1`: `src/aerovigil/kalman/pipeline.py:56` (the filter input refuses a flight that still has dropout rows); `src/aerovigil/kalman/pipeline.py:171` (run_flight drops them (and the matching truth rows) before that); `src/aerovigil/mitigation/fallback.py:68` (fallback drops them before its heading sum); `src/aerovigil/kalman/calibrate_imu.py:118` (IMU convention fit); `src/aerovigil/kalman/crosscheck_filterpy.py:61` (FilterPy cross-check). The only other caller of the filter input, `kalman/crosscheck_filterpy.py`, now drops them too (it did not; found in this audit and re-run: it matches FilterPy to 1e-14). No other cumulative sum touches IMU columns (the others count gaps or integrate an attack's own velocity). Result on the real data: 420,560 valid filter ticks over 360 flights, none with a NaN NIS, although 11.8% of all log rows miss at least one sensor stream.

### 7. Wherever filter times are compared with flight times, the IMU start offset is handled

**PASS.** The filter drops the dropout rows that open the log, so its own clock starts at the first complete row: 0.112 s after `t_s = 0` (median, range 0.104-0.152 s over 360 flights). Callers that compare filter alarms with base-table times read the row's own `t_s`: `src/aerovigil/fusion/signals.py:136` (base-table clock); `src/aerovigil/stealth/detectors.py:162` (base-table clock); `src/aerovigil/explain/attribution.py:57` (base-table clock); `src/aerovigil/edge/benchmark.py:447` (base-table clock); `src/aerovigil/demo/build.py:129` (base-table clock). Callers that keep everything on the filter's ticks (labels, offsets and alarms read from the same rows, so the offset cancels): `kalman/evaluate_detectors.py`, `adaptive/oracle.py`, `evaluation/physics_protocols.py`, `figures/kalman_figs.py`.

### 8. Units are consistent: metres, m/s, seconds, alarms per flight-hour

**PASS.** 453 column names in `reports/tables` use _m, _s, _mps, _deg, _per_hour, _kb; none uses km, cm, minutes or km/h. Only the edge tables use smaller time units, named as such (latency_ms_median, latency_ms_p95, latency_ms_p99). In every table with false alarms (B_classical_models.csv, C_ablations.csv, C_all_detectors.csv, C_classical_models.csv, C_physics.csv, D_frontier_fixed.csv, D_hardening.csv, F_compact_forests.csv, F_edge_models.csv, F_int8_settings.csv) fa_per_hour equals fa_alarms / fa_hours on every row.


## Fair comparison

### 9. Every detector uses the same 1 alarm/flight-hour budget and the same refractory period, calibrated only on non-test normal flights

**PASS.** The budget is set in 6 places, all 1.0 alarm per flight-hour, and the refractory period in 9 places, all 10 s (`src/aerovigil/baselines/all_models_v2.py:99`, `src/aerovigil/consistency/detector.py:49`, `src/aerovigil/edge/streaming.py:44`, `src/aerovigil/evaluation/metrics.py:25`, ...). Calibration uses non-test normal flights only (see the tracing check under Data and splits).

### 10. Every false-alarm rate reports alarms, hours and the 95% bound; the cross-validated rate is used where available

**PASS.** Every row of `reports/tables/C_all_detectors.csv` that has false alarms carries alarms, hours, rate and the one-sided 95% Poisson upper bound (51 rows). The cross-validated protocol covers 13 detectors over all 144 normal flights (5.25 h), and the model card quotes it as the rate to use (seen-mission rates rest on 0.75 h).

### 11. Every detector is scored on the same test flights

**PASS.** Under the seen protocol all 13 detectors are scored on the identical 264 test flights (54 real test flights plus their synthetic attacks; 54 distinct source flights), read from each detector's per-flight file (the drift sweep is scored separately, by Step D, on the same 21 normal test flights for every detector).


## Results sanity

### 12. Detection never gets worse as the drift gets faster for the same attack shape, unless explained

**EXPLAINED.** Fixed attacks (`D_frontier_fixed.csv`, `module06/sweep_frontier.csv`, same drift shape at 0.05-5 m/s): detection never falls with speed except CUSUM's 0.25->0.5 m/s 14%->10%, 0.25->0.5 m/s 14%->10%, 1->2 m/s 14%->5%. Those CUSUM catches are chance alarms: they come from 4 source flights, each alarming at about the same moment whatever the speed (log_20_04_2023_18_06_31: 1.0 speeds, 207-207 s; log_20_04_2023_22_38_17: 2.0 speeds, 154-222 s; log_21_05_2023_12_36_20: 6.0 speeds, 86-92 s; log_21_05_2023_14_16_42: 7.0 speeds, 68-77 s), so one of them dropping out is noise, not a weaker detector (see the CUSUM note under Explained below). The adaptive and white-box attacks (6 and 7 falls) are a separate search at every speed, so the attack shape is not the same and falls are expected; each speed is reported with its own confidence interval.

### 13. No ROC-AUC below 0.5 and no perfect result left unexplained; perfect results are checked for leakage

**EXPLAINED.** No ROC-AUC below 0.5 in `reports/tables`. Below 0.5 elsewhere: Module 05's real-attacks-only models on velocity-consistent synthetic windows (`module05_v2/rescore_window.csv`, 2 rows, 0.466-0.480): they never saw that attack type, and the rows trained on synthetic attacks reach 0.57-0.90; single-feature AUCs in `module03_v2/windows/window_feature_auc.csv` fall below 0.5 for features that drop under attack (direction, not skill); and the Module 05 v1 / Module 07 v1 result folders (stale, see Consistency). Perfect scores: B_classical_models.csv:roc_auc (3 rows), C_ablations.csv:roc_auc (19 rows), C_all_detectors.csv:roc_auc (5 rows), C_classical_models.csv:roc_auc (5 rows), F_compact_forests.csv:roc_auc (6 rows), F_edge_models.csv:roc_auc (2 rows). Each is on the dataset's real attacks, which are abrupt jumps: the GPS moves 7.5-11.1 m within a median 3.8 s, far outside normal GPS noise, so any detector separates them. Leakage was ruled out by the split tests above, and the same models stay below 1.0 on synthetic attacks.

### 14. The Kalman filter's innovations behave as its noise model says on normal flights

**EXPLAINED.** On all 144 normal flights the whitened velocity innovations have an RMS of 0.95 (east) and 0.96 (north), close to the 1.0 the noise model expects; the position innovations 0.89 and 0.83, with heavier tails than a normal distribution. On some flights the position innovation sits off zero for the whole flight, and that offset follows the flight's mean velocity (correlation 0.92 east, 0.91 north; flight length does not matter: correlation 0.01 between the CUSUM peak and duration). 11 normal flights bring the CUSUM within 80% of its threshold h = 1051 (Random 10, Curved 1), which is why h is so high and CUSUM catches little slow drift. A fixed GPS delay was tested as the cause (position measured as p + c x v, 30 normal training flights, current noise): the mean horizontal NIS is 9.71 at c = -0.10 s, 5.18 at c = -0.05 s, 3.61 at c = +0.00 s, 5.01 at c = +0.05 s, 9.36 at c = +0.10 s, so the filter without a delay fits best and was kept. The thresholds are set on normal flights at the shared budget, so the offset costs sensitivity, not false alarms.

### 15. Delays and displacements are non-negative

**PASS.** 189 delay / displacement / distance columns in 151 result files (`reports/tables` and `data/processed`): no negative value. A delay is measured from the attack onset to the first alarm inside the attack; alarms before the onset are counted as false alarms, never as negative delays.

### 16. Seed-to-seed spread is reasonable; no single seed drives a headline number

**EXPLAINED.** Five seeds (42-46) per learned model. Spread (sd over seeds) of the share of synthetic attacks caught: median 0.004, largest lstm_supervised unseen missions 0.039, lstm_supervised unseen attack types 0.026, isolation_forest unseen missions 0.021. Real attacks: every seed catches 100% under the seen protocol. False alarms per seed, flagged when one seed has 10+ more alarms than the median seed and over 3 times as many: lstm_supervised (unseen missions): [3.0, 2.3, 15.6, 19.6, 3.4] per hour for seeds 42-46. The supervised LSTM's unseen-mission mean (8.8/h) is therefore driven by two seeds, both on the held-out random mission (they alarm on 39 and 42 of its 72 normal flights, the other seeds on 10-13); the README and the model card now give the per-seed range next to the mean. Largest LSTM false-alarm sd 8.18/h. Physics detectors have no seed (one deterministic filter); their numbers carry 95% confidence intervals over flights instead.

### 17. Known artefacts are labelled wherever they appear

**PASS.** The removed switch-on overshoot is labelled in the README and in FIGURES.md (M4_onset_old_vs_new, M8_oracle_selftest); the attacks that stay under 2 m (consistent 45, position_only 41) and the exponential ramps that reach the 500 m cap are in the README's label caveats (4 attacks: 2 draws in both velocity modes). The '8 capped ramps' of the old data no longer exist; the cap is now approached smoothly.


## Consistency across the project

### 18. Every number in the README, the model card, the data card and the figure captions matches the result file it comes from

**PASS.** 55 statements (24 in the README, 23 in the model card, 3 in the data card, 5 figure captions) are rebuilt from `reports/RESULTS.md` (156 numbers, each read from its file by `src/aerovigil/evaluation/results.py`) and found word for word. RESULTS.md is rewritten by this check, so it always matches the saved results.

### 19. The threat-model table matches the results it is built from

**EXPLAINED.** Rebuilt in memory from the per-module result files, `data/processed/module10/threat_model_table.csv` matches cell for cell (10 rows x 8 detectors). Its Module 05 column is the single Module 05 v2 run (random forest, real attacks 100% at 1.5 s), while Step C's `C_all_detectors.csv` averages 5 seeds (100% at 1.6 s): two runs of the same model, labelled by source. Its physics columns use the Module 06 / 10 calibrations, the same as Step C's seen protocol.

### 20. Plan module names and repo module names are used consistently

**PASS.** The README's module table, FIGURES.md and RESULTS.md use the plan numbering (M1-M15) everywhere; the two extra detectors the plan did not have are called R09 and R10 (repo Modules 09 and 10) and both files say so. Code folders keep the repo names, and the README's table maps each plan module to its folders.

### 21. No stale outputs from old runs remain unmarked; every figure is newer than the final results

**PASS.** No tracked file under `data/` or `reports/` comes from the first version of the pipeline (the Module 05 v1 results and the smoke-test attack manifest were removed in this audit; the v1 module figures in Step K). Every figure listed in FIGURES.md is newer than each data file it was drawn from.


## Code hygiene

### 22. black, ruff and the full pytest suite pass

**PASS.** `black`: 162 files would be left unchanged.; `ruff`: All checks passed!; `pytest`: 291 passed, 54 warnings in 286.99s (0:04:46).

### 23. No stray duplicate files or unused diagnostics

**PASS.** No two tracked files have the same content (429 files), except `data/processed/module05_v2/feature_names.csv = data/processed/module07_v2/feature_names.csv` (each module records the 36 features it was built from; equal because Modules 05 and 07 use the same ones). Removed in this audit (first-version pipeline that nothing used any more; Git history before this commit keeps every file): attacks/ check_features, check_inputs, check_speed_column, generate_attacks, injector, plot_attacks, validate_attacks; baselines/ build_window_tables, check_inputs, datasets, plot_results, run_baselines, validate_windows; lstm/ alarms, build_sequences, check_inputs, common, datasets, diagnose_ae, evaluate_lstm, plot_lstm, sequences, train_models, tune_lstm, validate_sequences; preprocessing/ normalize_features, write_docs; windowing/ make_windows, pca_analysis; kalman/plot_filter (its `cusum_path` moved to kalman/detectors.py); configs/lstm/lstm.yaml; the v1 Module 03 docs; the Module 05 v1 results and the smoke-test attack manifest. Their tests were cut to the parts that test code v2 still uses (attack profiles and sampler, window statistics, the classical and LSTM models). 124 Python files remain. Kept although no pipeline step calls them, because each one produced a measured fact the project relies on: `data/analyze_raw_offsets.py` (true spoofing offset of every raw attacked flight); `data/analyze_timestamp_issues.py` (log gaps and their flight context); `data/check_gps_duplicates.py` (the two copies of a repeated gps.csv timestamp); `data/check_raw_streams.py` (gps vs raw_gps vs groundtruth in one raw flight); `data/inspect_timestamps.py` (sampling steps per flight); `data/profile_dataset.py` (column profile of the dataset); `data/verify_dataset.py` (dataset structure against its README); `data/verify_flight_ids.py` (flight ids are unique and complete); `consistency/diagnose_quaternion.py` (quaternion column order (x, y, z, w)); `kalman/crosscheck_filterpy.py` (own Kalman filter = FilterPy to 1e-14); `evaluation/compare_runs.py` (Step A old vs new table); `evaluation/compare_trees.py` (Step J clean rebuild vs committed results).

### 24. A fresh clone plus the README steps reproduces the headline figure

**PASS.** Cloned https://github.com/f1za1man/AEROVIGIL.git at 9baabb4 into an empty folder, made a new virtual environment, `pip install -r requirements.txt -r requirements-dev.txt`, `pip install -e .`, then `.\make.ps1 smoke` (253 passed, 38 skipped, 54 warnings in 111.63s (0:01:51)) and `make_figures.py --only M8`: the headline figure `reports/figures/final/M8_stealth_frontier.png` is byte for byte the committed one, and 0 files under `reports/` changed after rebuilding every table and the M8 figures. Total 12.2 min.

### 25. No hard-coded personal paths

**PASS.** 429 tracked files searched for drive paths, user names and home folders: none.

