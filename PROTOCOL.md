# Protocol, fixed before the full test split was generated

- Question: does an auxiliary loss that reconstructs the board after the opponent's move improve
  held-out pair accuracy on pinned-knight legality?
- Arms: auxiliary weight 0 (baseline) and one selected weight. Same model, initial weights, batch
  order, optimizer and 4,000 updates per seed. Both arms keep the board head.
- Weight: 0.1, 0.3 or 1.0, by mean best validation pair accuracy at 8,000 pairs over tuning seeds
  100 and 101. The selected weight is used at both training budgets.
- Checkpoint: highest validation pair accuracy, ties to lower validation loss, for both arms.
- Final seeds: 0 to 4. Budgets: 2,000 pairs, nested inside 8,000 pairs. Same test split.
- Primary metric: test pair accuracy. The comparison is auxiliary minus baseline per seed. The
  interval is a bootstrap over test geometries.
- Secondary: accuracy, false-legal rate, false-illegal rate, breakdowns, blocked-line probe.
- The test split is scored once, after all final runs finish.

A pilot on other data (`configs/pilot.json`, data seed 1, training seed 100) set the model size,
update count and budgets. An earlier generator version was also piloted. Shortcut probes on that
version led to three generator changes: balanced final slider squares, more legal halves in which
the slider attacks the knight, and a 60/20/20 geometry split. All of this used pilot data only.

## Deviations

- The shortcut probes were scored on the test split at the start of the full run, before weight
  selection. They train their own small models and nothing was chosen from their scores. The transformer
  predictions were still made once, after the final runs. `run_all` now runs the probes last.
- A code review during the full run changed how test logits are rounded in saved files, figure layout,
  and one summary label. It also added the seed-level interval. No transformer had been scored on test.
