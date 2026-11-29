# Results

Every headline number of the project with the file it comes from. Written by
`python src\aerovigil\evaluation\results.py` from the saved results; the audit
(`reports/AUDIT.md`) checks that the README, the model card and the figure captions
print the same values. All rates use the same budget (1 false alarm per flight-hour)
on held-out test flights unless the line says otherwise. Plan modules M2-M12; R09 and
R10 are repo Modules 09 and 10.


## M2 - Data

| What | Value | Source |
|---|---|---|
| Flights in the dataset | 360 | `data/interim/module03_v2/base_report.csv` |
| Attacked flights | 216 | `data/interim/module03_v2/base_report.csv` |
| Normal flights | 144 | `data/interim/module03_v2/base_report.csv` |
| Mean logging rate (rows per second, all flights) | 182 | `data/interim/module03_v2/base_report.csv` |
| Median flight length, straight mission (s) | 44 | `data/interim/module03_v2/base_report.csv` |
| Median flight length, random mission (s) | 122 | `data/interim/module03_v2/base_report.csv` |
| Median flight length, curved mission (s) | 261 | `data/interim/module03_v2/base_report.csv` |
| Real attacks: smallest plateau offset (m) | 7.5 | `data/interim/module03_v2/base_report.csv` |
| Real attacks: largest plateau offset (m) | 11.1 | `data/interim/module03_v2/base_report.csv` |
| Fewest base-table rows per second in one flight | 153 | `data/interim/module03_v2/base_report.csv` |
| Most base-table rows per second in one flight | 221 | `data/interim/module03_v2/base_report.csv` |
| Share of raw gps.csv rows that repeat a timestamp | 34% | `data/interim/module03_v2/base_report.csv` |
| Rows without barometer data (dropout) | 7.6 | `data/interim/module03_v2/base_report.csv` |
| Rows without IMU data (dropout) | 8.9 | `data/interim/module03_v2/base_report.csv` |
| Rows that miss at least one sensor stream (%) | 11.8 | `data/interim/module03_v2/base_report.csv` |

## M4 - Synthetic attacks

| What | Value | Source |
|---|---|---|
| Synthetic attacks (5 families x 2 velocity modes) | 1440 | `data/interim/module04_v2/attack_manifest_v2.csv` |
| Drift-sweep attacks (21 test flights x 7 speeds) | 147 | `data/interim/module04_v2/attack_manifest_v2.csv` |
| Position-only synthetic attacks that stay under 2 m | 41 | `data/interim/module04_v2/attack_manifest_v2.csv` |
| Velocity-consistent synthetic attacks that stay under 2 m | 45 | `data/interim/module04_v2/attack_manifest_v2.csv` |
| Synthetic attacks that stay under 2 m | 86 | `data/interim/module04_v2/attack_manifest_v2.csv` |
| Exponential ramps that reach the 500 m cap | 4 | `data/interim/module04_v2/attack_manifest_v2.csv` |

## M5 - Classical baselines

| What | Value | Source |
|---|---|---|
| Random forest: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| Random forest: median time to alarm, real attacks (s) | 1.6 | `reports/tables/C_all_detectors.csv` |
| Random forest: velocity-consistent synthetic caught (seen) | 91% | `reports/tables/C_all_detectors.csv` |
| Random forest: false alarms per hour, seen (0.75 h) | 0.8 | `reports/tables/C_all_detectors.csv` |
| Random forest: false alarms per hour, unseen mission | 22.0 | `reports/tables/C_all_detectors.csv` |
| Random forest: cross-validated false alarms per hour (144 normal flights) | 0.19 | `reports/tables/C_all_detectors.csv` |
| Logistic regression: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| Logistic regression: median time to alarm, real attacks (s) | 1.5 | `reports/tables/C_all_detectors.csv` |
| Logistic regression: velocity-consistent synthetic caught (seen) | 83% | `reports/tables/C_all_detectors.csv` |
| Logistic regression: false alarms per hour, seen (0.75 h) | 2.7 | `reports/tables/C_all_detectors.csv` |
| Logistic regression: false alarms per hour, unseen mission | 28.8 | `reports/tables/C_all_detectors.csv` |
| Logistic regression: cross-validated false alarms per hour (144 normal flights) | 0.38 | `reports/tables/C_all_detectors.csv` |
| Random forest (all features, real + synthetic): event AUC, position-only synthetic | 0.994 | `data/processed/module05_v2/rescore_window.csv` |
| Random forest (all features, real + synthetic): event AUC, velocity-consistent synthetic | 0.902 | `data/processed/module05_v2/rescore_window.csv` |

## M6 - Kalman filter, chi-square test and CUSUM

| What | Value | Source |
|---|---|---|
| Kalman chi-square: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| Kalman chi-square: median time to alarm, real attacks (s) | 0.4 | `reports/tables/C_all_detectors.csv` |
| Kalman chi-square: velocity-consistent synthetic caught (seen) | 60% | `reports/tables/C_all_detectors.csv` |
| Kalman chi-square: false alarms per hour, seen (0.75 h) | 3.2 | `reports/tables/C_all_detectors.csv` |
| Kalman chi-square: false alarms per hour, unseen mission | 1.8 | `reports/tables/C_all_detectors.csv` |
| Kalman chi-square: cross-validated false alarms per hour (144 normal flights) | 1.13 | `reports/tables/C_all_detectors.csv` |
| CUSUM: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| CUSUM: median time to alarm, real attacks (s) | 4.1 | `reports/tables/C_all_detectors.csv` |
| CUSUM: velocity-consistent synthetic caught (seen) | 32% | `reports/tables/C_all_detectors.csv` |
| CUSUM: false alarms per hour, seen (0.75 h) | 4.8 | `reports/tables/C_all_detectors.csv` |
| CUSUM: false alarms per hour, unseen mission | 3.6 | `reports/tables/C_all_detectors.csv` |
| CUSUM: cross-validated false alarms per hour (144 normal flights) | 1.13 | `reports/tables/C_all_detectors.csv` |
| Chi-square test: drift sweep caught at 0.25 m/s | 5% | `data/processed/module06/sweep_frontier.csv` |
| Chi-square test: drift sweep caught at 0.5 m/s | 5% | `data/processed/module06/sweep_frontier.csv` |
| Chi-square test: drift sweep caught at 1 m/s | 100% | `data/processed/module06/sweep_frontier.csv` |
| Chi-square test: drift sweep caught at 5 m/s | 100% | `data/processed/module06/sweep_frontier.csv` |
| Chi-square (NIS) threshold | 25.74 | `data/processed/module06/detector_calibration.json` |
| CUSUM threshold h | 1051 | `data/processed/module06/detector_calibration.json` |

## M7 - LSTM autoencoder and supervised LSTM

| What | Value | Source |
|---|---|---|
| LSTM autoencoder: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| LSTM autoencoder: median time to alarm, real attacks (s) | 2.7 | `reports/tables/C_all_detectors.csv` |
| LSTM autoencoder: velocity-consistent synthetic caught (seen) | 72% | `reports/tables/C_all_detectors.csv` |
| LSTM autoencoder: false alarms per hour, seen (0.75 h) | 1.3 | `reports/tables/C_all_detectors.csv` |
| LSTM autoencoder: false alarms per hour, unseen mission | 3.5 | `reports/tables/C_all_detectors.csv` |
| LSTM autoencoder: cross-validated false alarms per hour (144 normal flights) | 0.38 | `reports/tables/C_all_detectors.csv` |
| Supervised LSTM: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| Supervised LSTM: median time to alarm, real attacks (s) | 2.6 | `reports/tables/C_all_detectors.csv` |
| Supervised LSTM: velocity-consistent synthetic caught (seen) | 79% | `reports/tables/C_all_detectors.csv` |
| Supervised LSTM: false alarms per hour, seen (0.75 h) | 1.1 | `reports/tables/C_all_detectors.csv` |
| Supervised LSTM: false alarms per hour, unseen mission | 8.8 | `reports/tables/C_all_detectors.csv` |
| Supervised LSTM: cross-validated false alarms per hour (144 normal flights) | 0.19 | `reports/tables/C_all_detectors.csv` |
| Supervised LSTM, unseen mission: lowest seed false alarms (/h) | 2.3 | `data/processed/module07_v2/protocols/flights.csv` |
| Supervised LSTM, unseen mission: middle seed (/h) | 3.4 | `data/processed/module07_v2/protocols/flights.csv` |
| Supervised LSTM, unseen mission: second-highest seed (/h) | 15.6 | `data/processed/module07_v2/protocols/flights.csv` |
| Supervised LSTM, unseen mission: highest seed (/h) | 19.6 | `data/processed/module07_v2/protocols/flights.csv` |

## M8 - Adaptive attacker, Stealth Frontier and hardening

| What | Value | Source |
|---|---|---|
| Kalman chi-square: adaptive attacker at 0.5 m/s, caught | 10% | `reports/tables/D_frontier_adaptive.csv` |
| Kalman chi-square: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 42 | `reports/tables/D_frontier_adaptive.csv` |
| Velocity check: adaptive attacker at 0.5 m/s, caught | 0% | `reports/tables/D_frontier_adaptive.csv` |
| Velocity check: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 43 | `reports/tables/D_frontier_adaptive.csv` |
| Fused: adaptive attacker at 0.5 m/s, caught | 5% | `reports/tables/D_frontier_adaptive.csv` |
| Fused: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 44 | `reports/tables/D_frontier_adaptive.csv` |
| CUSUM: adaptive attacker at 0.5 m/s, caught | 10% | `reports/tables/D_frontier_adaptive.csv` |
| CUSUM: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 44 | `reports/tables/D_frontier_adaptive.csv` |
| Consistency: adaptive attacker at 0.5 m/s, caught | 0% | `reports/tables/D_frontier_adaptive.csv` |
| Consistency: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 43 | `reports/tables/D_frontier_adaptive.csv` |
| Random forest: adaptive attacker at 0.5 m/s, caught | 95% | `reports/tables/D_frontier_adaptive.csv` |
| Random forest: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 5 | `reports/tables/D_frontier_adaptive.csv` |
| LSTM autoencoder: adaptive attacker at 0.5 m/s, caught | 5% | `reports/tables/D_frontier_adaptive.csv` |
| LSTM autoencoder: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 43 | `reports/tables/D_frontier_adaptive.csv` |
| Supervised LSTM: adaptive attacker at 0.5 m/s, caught | 34% | `reports/tables/D_frontier_adaptive.csv` |
| Supervised LSTM: adaptive attacker at 0.5 m/s, median metres moved before the alarm | 37 | `reports/tables/D_frontier_adaptive.csv` |
| Random forest: adaptive attacker at 0.25 m/s, caught | 70% | `reports/tables/D_frontier_adaptive.csv` |
| White-box free attacker vs Kalman: median mean speed hidden (m/s) | 8 | `data/processed/stealth/whitebox_free.csv` |
| White-box free attacker vs Kalman: median metres moved | 700 | `data/processed/stealth/whitebox_free.csv` |
| Supervised LSTM at 0.5 m/s before hardening: caught | 34% | `reports/tables/D_hardening.csv` |
| Supervised LSTM at 0.5 m/s after hardening (re-searched attacker): caught | 90% | `reports/tables/D_hardening.csv` |
| Supervised LSTM at 0.5 m/s before: metres moved | 37 | `reports/tables/D_hardening.csv` |
| Supervised LSTM at 0.5 m/s after: metres moved | 11 | `reports/tables/D_hardening.csv` |
| Supervised LSTM at 1 m/s after hardening: metres moved | 24 | `reports/tables/D_hardening.csv` |
| Supervised LSTM at 2 m/s after hardening: metres moved | 63 | `reports/tables/D_hardening.csv` |
| Supervised LSTM test false alarms before (/h) | 1.1 | `reports/tables/D_hardening.csv` |
| Supervised LSTM test false alarms after (/h) | 1.6 | `reports/tables/D_hardening.csv` |
| Random forest at 0.1 m/s before hardening | 21% | `reports/tables/D_hardening.csv` |
| Random forest at 0.1 m/s after hardening | 47% | `reports/tables/D_hardening.csv` |
| Random forest at 0.25 m/s before hardening | 70% | `reports/tables/D_hardening.csv` |
| Random forest at 0.25 m/s after hardening | 90% | `reports/tables/D_hardening.csv` |
| Random forest test false alarms before (/h) | 0.8 | `reports/tables/D_hardening.csv` |
| Random forest test false alarms after (/h) | 1.3 | `reports/tables/D_hardening.csv` |
| White-box attacker vs random forest, 1-5 m/s: lowest share caught | 86% | `reports/tables/D_whitebox.csv` |
| White-box attacker vs random forest, 1-5 m/s: highest share caught | 95% | `reports/tables/D_whitebox.csv` |

## R09 - Consistency detector (repo Module 09)

| What | Value | Source |
|---|---|---|
| Consistency: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| Consistency: median time to alarm, real attacks (s) | 0.3 | `reports/tables/C_all_detectors.csv` |
| Consistency: velocity-consistent synthetic caught (seen) | 23% | `reports/tables/C_all_detectors.csv` |
| Consistency: false alarms per hour, seen (0.75 h) | 0.0 | `reports/tables/C_all_detectors.csv` |
| Consistency: false alarms per hour, unseen mission | 0.2 | `reports/tables/C_all_detectors.csv` |
| Consistency: cross-validated false alarms per hour (144 normal flights) | 0.19 | `reports/tables/C_all_detectors.csv` |
| Velocity channel (Module 09): real attacks caught | 97% | `data/processed/module09/summary_by_attack.csv` |
| Velocity channel (Module 09): median delay (s) | 0.2 | `data/processed/module09/summary_by_attack.csv` |
| Velocity channel (Module 09): median displacement at the alarm (m) | 0.8 | `data/processed/module09/summary_by_attack.csv` |

## R10 - Fused detector and threat model (repo Module 10)

| What | Value | Source |
|---|---|---|
| Velocity check: real attacks caught (seen) | 97% | `reports/tables/C_all_detectors.csv` |
| Velocity check: median time to alarm, real attacks (s) | 0.2 | `reports/tables/C_all_detectors.csv` |
| Velocity check: velocity-consistent synthetic caught (seen) | 24% | `reports/tables/C_all_detectors.csv` |
| Velocity check: false alarms per hour, seen (0.75 h) | 1.3 | `reports/tables/C_all_detectors.csv` |
| Velocity check: false alarms per hour, unseen mission | 1.7 | `reports/tables/C_all_detectors.csv` |
| Velocity check: cross-validated false alarms per hour (144 normal flights) | 0.95 | `reports/tables/C_all_detectors.csv` |
| Fused: real attacks caught (seen) | 100% | `reports/tables/C_all_detectors.csv` |
| Fused: median time to alarm, real attacks (s) | 0.2 | `reports/tables/C_all_detectors.csv` |
| Fused: velocity-consistent synthetic caught (seen) | 58% | `reports/tables/C_all_detectors.csv` |
| Fused: false alarms per hour, seen (0.75 h) | 1.3 | `reports/tables/C_all_detectors.csv` |
| Fused: false alarms per hour, unseen mission | 1.7 | `reports/tables/C_all_detectors.csv` |
| Fused: cross-validated false alarms per hour (144 normal flights) | 1.33 | `reports/tables/C_all_detectors.csv` |
| Fused: cross-validated false alarms, 95% upper bound (/h) | 2.50 | `reports/tables/C_all_detectors.csv` |
| Adaptive replay, speed-limited 0.05-5 m/s: fused caught (mean over speeds) | 11% | `data/processed/module10/adaptive_summary.csv` |
| Adaptive replay, speed-limited: Kalman caught | 19% | `data/processed/module10/adaptive_summary.csv` |
| Adaptive replay, unlimited attacker: fused caught | 43% | `data/processed/module10/adaptive_summary.csv` |
| Adaptive replay, unlimited attacker: Kalman caught | 57% | `data/processed/module10/adaptive_summary.csv` |

## M9 - Evaluation framework (all detectors, one protocol)

| What | Value | Source |
|---|---|---|
| Largest cross-validated false-alarm rate of any detector (/h) | 1.33 | `reports/tables/C_all_detectors.csv` |
| Random forest, 2 s windows: unseen-mission false alarms (/h) | 0.84 | `reports/tables/C_ablations.csv` |
| Logistic regression, 2 s windows: unseen-mission false alarms (/h) | 6.67 | `reports/tables/C_ablations.csv` |

## M10 - Explanations

| What | Value | Source |
|---|---|---|
| Test-flight alarms explained (three reasons each) | 6,785 | `data/processed/explain/alarms.csv.gz` |
| K-Means clusters vs attack family: lowest ARI | 0.06 | `reports/tables/E_kmeans.csv` |
| K-Means clusters vs attack family: highest ARI | 0.16 | `reports/tables/E_kmeans.csv` |

## M11 - Edge benchmark

| What | Value | Source |
|---|---|---|
| LSTM autoencoder size, PyTorch (KB) | 82 | `reports/tables/F_edge_models.csv` |
| LSTM autoencoder size, ONNX int8 (KB) | 33 | `reports/tables/F_edge_models.csv` |
| Supervised LSTM size, PyTorch (KB) | 38 | `reports/tables/F_edge_models.csv` |
| Supervised LSTM size, ONNX int8 (KB) | 13 | `reports/tables/F_edge_models.csv` |
| int8 size reduction of the LSTMs (smaller of the two, x) | 2.5 | `reports/tables/F_edge_models.csv` |
| Random forest size, ONNX (MB) | 16 | `reports/tables/F_edge_models.csv` |
| Random forest time per window, ONNX (ms) | 0.11 | `reports/tables/F_edge_models.csv` |
| 20-tree depth-8 forest size (KB) | 101 | `reports/tables/F_compact_forests.csv` |
| LSTM autoencoder, ONNX int8: time per window (ms) | 0.11 | `reports/tables/F_edge_models.csv` |
| Supervised LSTM, ONNX int8: time per window (ms) | 0.06 | `reports/tables/F_edge_models.csv` |
| Supervised LSTM, ONNX float32: time per window (ms) | 0.05 | `reports/tables/F_edge_models.csv` |
| 20-tree depth-8 forest: time per window (ms) | 0.03 | `reports/tables/F_compact_forests.csv` |
| 20-tree depth-8 forest: velocity-consistent synthetic caught | 82% | `reports/tables/F_compact_forests.csv` |
| 20-tree depth-8 forest: real attacks caught | 100% | `reports/tables/F_compact_forests.csv` |
| Streaming velocity check: time per log row (us) | 3.4 | `reports/tables/F_streaming.csv` |
| Streaming Kalman filter: time per 0.1 s tick (us) | 164 | `reports/tables/F_streaming.csv` |

## M12 - Fallback after an alarm

| What | Value | Source |
|---|---|---|
| Dead reckoning within 10 m: median seconds | 20 | `reports/tables/G_coast.csv` |
| Dead reckoning within 10 m: 10th percentile (s) | 14 | `reports/tables/G_coast.csv` |
| Dead reckoning within 25 m: median seconds | 30 | `reports/tables/G_coast.csv` |
| Real attacks: the fallback beats the spoofed GPS for a median (s) | 16 | `reports/tables/G_attacks.csv` |
