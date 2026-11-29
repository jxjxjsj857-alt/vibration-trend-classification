# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty. `main.py` (Python 3.13 stdlib only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

## Method

All classification happens in log space.

1. **Floor detection.** Idle/sensor-floor readings form a tight low cluster
   separated from the active level by a log gap; the floor is found from the
   largest valid gap in sorted values (overlap and interleaving in time must
   confirm it is a floor, not a real level change). Floor readings are
   excluded from all later analysis.
2. **Insufficient data.** Fewer than 15 active readings, or an active span
   under 14 days, or a departure that only appears in the last 2-5 readings
   within 7 days of the end, is `insufficient_data`.
3. **Glitch cleaning.** A reading is removed only if it deviates from both
   neighbouring medians while those agree, and both immediate neighbours
   deviate too (so a genuine 2-reading spike survives); a pair of adjacent
   elevated readings more than 2.5 days apart is treated as a glitch pair.
4. **Step scan.** A two-level L1 split over count-bin medians, confirmed by a
   local raw jump around the boundary, gives `step_stable`.
5. **Spike test.** A rolling-3-median peak well above the baseline, with an
   elevated run of at least 2 readings and a return to the pre-spike level,
   gives `spike_recovery`.
6. **Rise.** A significant end-minus-start median difference triggers a
   two-line kink fit (flat-ish line before the onset, steeper line after);
   the onset is the midpoint of the kink argmin and the right edge of the
   near-flat loss region. Otherwise the series is `no_change`.

Deterministic, no randomness, no third-party dependencies. Worst case
(n = 30000) runs in ~0.3 s per case.
