# Audit verification

| Item | Status | Evidence |
|---|---|---|
| 1 | fixed | `physics/fog_model.py`, `tests/test_physics.py` |
| 2 | partially fixed | documented weather taxonomy; legacy generator remains |
| 3 | partially fixed | `physics/turbulence_model.py` samples fading; legacy env discards it |
| 4 | fixed in channel core | `physics/fso_channel.py` Andrews--Phillips variance |
| 5 | fixed | `aperture_aware_wander_gain` |
| 6 | open | legacy waist action retained |
| 7 | open | legacy env noise floor retained |
| 8 | partially fixed | `physics/receiver.py`; env reward remains legacy |
| 9 | open | sweeps not rerun |
| 10 | open | legacy step semantics retained |
| 11--17 | open/partial | `docs/EXPERIMENT_PROTOCOL.md`, legacy `environment/fso_env.py` |
| 18--20 | open | legacy logs retained; no rerun |
| 21--23 | open | `docs/BASELINES_TODO.md`, protocol |
| 24--26 | documented | README, audit, manifest |

Items 11--17: confirmed in `environment/fso_env.py`; legacy behavior is retained and marked for replacement. Physical receiver/reliability primitives are now in `physics/receiver.py`.

Items 18--23: confirmed from the committed experiment scripts/results; no new headline claim is made without rerunning the benchmark.

Items 24--26: confirmed as reporting/hygiene issues in the legacy scripts and README; this document and the new package namespace provide the audit trail. Remaining controller/training work is explicitly outstanding because the required runtime dependencies are unavailable.
