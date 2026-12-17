# Reproduce new calculations
Python 3.13, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, numba 0.65.1; matplotlib for figures. The three original ZIP files must be obtained separately from Marques Mendeley V1, doi:10.17632/y7jkjt9jjf.1. Keep their source names. The script verifies SHA-256 before reading records. No third-party raw archive is redistributed.
Run from the `Algorithms` directory:
```
python test_exact.py
python run_s32.py --sources /path/to/originals --out replay --case grafite_grafite
python run_s32.py --sources /path/to/originals --out replay --case teflon_teflon
python run_s32.py --sources /path/to/originals --out replay --case grafite_teflon
python run_s32.py --sources /path/to/originals --out replay --case teflon_grafite
```
Run separately to avoid external execution timeouts. Compare per-case CSVs against `results/`. `test_exact.py` writes the synthetic QA JSON in results; use a working copy if retaining the locked file. The full aggregate combines the four CSV files in the order GG, PP, GP, PG. `generate_figures.py` produces the three new figures from the aggregate in `source/figures/`. `build_app.py` creates standalone HTML from the pure JS core. The released replay modules and derived reference ledgers are in `s20`, `s25`, and `s28`. Private parent histories are retained separately, not redistributed here. The new code performs no target-model refits or physical experiments. A second clean full raw replay of R02 was not run in this stage. The full native/cross replay and all new scenario rows were completed once and checked against locked results and direct enumeration on E200. Source ZIP rendering is independent of raw archive access.

The app in `Ghassan_Malkawi/index.html` uses the same core; its title and navigation are public-release presentation changes only. `build_app.py` recreates the original R02 standalone HTML without those presentation changes.
