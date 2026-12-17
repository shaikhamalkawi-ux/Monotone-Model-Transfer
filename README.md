# Monotone Model Transfer

**Ghassan Malkawi — Monotone Transfer Lab**

[Open the browser application](https://shaikhamalkawi-ux.github.io/Monotone-Model-Transfer/Ghassan_Malkawi/) | [Standalone HTML source](Ghassan_Malkawi/index.html)

Research software for the R02 mathematical baseline, *Exact Minimax Bounds for Static Monotone Model Transfer under Box Uncertainty: A Pneumatic-Valve Case Study*. The repository provides exact favorable, adversarial-refit and fixed-map minimax calculations for deterministic independent input boxes and target intervals; the finite-slope and unrestricted monotone cases are distinguished. The application uses direct pair enumeration, up to 2,500 observations and 40 prediction columns. Its calculations are local to the browser. It is not a safety certificate, sensor calibration, or real-time control tool.

## Resources

- [Ghassan Malkawi — Online application](Ghassan_Malkawi/index.html)
- [Ghassan Malkawi — Computational algorithms](Algorithms/exact_bounds.py) and [source replay driver](Algorithms/run_s32.py)
- [Mathematical verification](Verification/README.md) and [synthetic test suite](Algorithms/test_exact.py)
- [Worked examples and templates](Examples/README.md)
- [Derived numerical results](Algorithms/results/S32_EXACT_OPTIMA.csv), 480 deterministic scenario rows
- [Reproduction guide](Documentation/REPRODUCE.md) and [source attribution](Documentation/SOURCE_ATTRIBUTION.md)

The research code is an independent numerical implementation; the original third-party MATLAB/MEX code and raw recordings are not included. The manuscript, supplementary PDF, private packages, correspondence and earlier accepted paper are not part of this repository. This release preserves the R02 numerical baseline. No claim of global mathematical priority, independent physical validation, or manuscript acceptance is made for Paper 2.

## Quick start

Use Python 3.13 with the dependencies in `requirements.txt`. From `Algorithms/`, run `python test_exact.py`; this regenerates the synthetic verification JSON. Use a working copy to preserve the archived results. The full raw-data replay requires the separately acquired original archives and is an offline, nominal-record-scale calculation.
