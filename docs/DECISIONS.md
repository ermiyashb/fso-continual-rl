# Decisions

- The repository display name is `fso-drl-power-control`; GitHub renaming is intentionally not performed by code.
- No measured dataset is present. The data interface remains synthetic/replay-ready and all generated data are labelled synthetic.
- The full E1--E14 training matrix is not honestly runnable in this container: Git and Python packaging are unavailable. No unexecuted numbers are reported.
- Physics corrections are implemented before RL changes. The legacy environment and committed v1 artifacts are retained for comparison.
