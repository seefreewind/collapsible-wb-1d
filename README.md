# Collapsible tube flow in one dimension

Research software and numerical data for *Physical-trace entropy control and momentum consistency in well-balanced discontinuous Galerkin methods for collapsible tube flow*.

Yi Zha, Da Lin, Shuting Wu, Yimeng Li and Yu Zhang

## Version 1.0.1 — Phase 92

At a DG face, the two stored exterior pressures must agree exactly for the matched-wall shortcut. A nonzero jump contributes to physical entropy production even when both flow states coincide. The material flux now uses the specified path or entropy-checked reconstruction with a local pressure datum. The adaptive sensor follows the same matching rule. The C++ material flux already classified pressure jumps exactly and now uses the local datum too.

Run `PYTHONPATH=src python3 scripts/pressure_scan92.py` from the repository root. The output corresponds to `evidence/phase92/v1.0.1.csv`. The companion v1.0.0 table uses the same script with the [original release](https://doi.org/10.5281/zenodo.25554904). Of 5,124 state and pressure combinations, 1,680 rounded to equal pressures on input. Among the remaining 3,444 cases, the number of faces whose fluctuations changed under subtraction of the stored common datum fell from 1,007 to zero. Negative production beyond the roundoff threshold fell from 644 cases to zero. This equal-state check concerns local fluctuations. It provides no general fully discrete entropy guarantee.

The archive refreshes evidence groups 74, 82, 83 and 84 and the matched-storage input in results/phase82. Other groups retain historical evidence and reference inputs. Use v1.0.0 for exact reproduction of its tables. The new arithmetic can change individual trajectories. For example, the checked mean discharge error increased from 0.000435517 to 0.000447798 in external case 13 at 16 elements. The aggregate win counts below are unchanged. CPU-limited comparisons depend on the machine and workload.

With a 0.5 CPU-second ceiling per solve, 45 of 46 cases qualified in this run. The full path improved the mean discharge error relative to FV in 41 of those 45 cases. The original release reported 41 of 46. Eligibility depends on measured runtimes.

## Quick verification

Use a clean checkout on a Unix-like system with Python 3.11 or later. The release checks used Python 3.14.8, NumPy 2.5.5, SciPy 1.18.1 and pytest 9.2.0. In your chosen Python environment, run from the repository root

    python3 -m pip install -r requirements.txt
    python3 scripts/verify.py
    python3 -m pytest -q tests

The verifier checks SHA256SUMS.txt before recomputing comparisons from individual rows. Run it before generating new results. The 26 tests include pressure-shift and C++17 regressions. A C++17 compiler named c++ is required.

## Interpreting the data

* evidence/phase73/faces.csv records the entropy production on 336 pairs. Negative raw production identifies 15 failures. Compare raw_flux and flux to the star discharge in evidence/phase74/incident.csv.
* evidence/phase74/incident.csv groups the same 15 pairs on four grids under failure. The absolute error in mean discharge is gap. Relative to raw, the minimum correction (checked) wins 7 times and the full path (path) wins 55 times out of 60. Grids within a pair are dependent.
* results/phase80 provides the manufactured shock baselines. The regularized runs in evidence/phase84/shock.csv give 57 improvements in equal-area speed and 43 in midpoint speed across a separate set of 60 configurations. See scripts/summary84.py for the pairing keys and tolerance.
* evidence/phase82 contains matched storage and timing comparisons. Timings depend on hardware and software. evidence/phase83 contains local jump and contact checks. Other evidence folders retain selected numerical controls and sensitivity tables. Phase numbers identify experiment groups.
* results/phase63 contains the B1 and B2 8192-cell MUSCL reference trajectories. The other tracked results are inputs for the benchmark scripts. Source and simulation parameters are in src/collapsible_wb and scripts.

## Running simulations

Use separate clean copies for each command below. Runs write under results, and the timing suite overwrites results/phase82/matched.csv. Archived evidence stays separate. Use a C++17 compiler named c++ for the compression suite. Set PYTHON to your interpreter path if needed. Allow several worker processes for the sweeps.

    sh scripts/replay74.sh
    sh scripts/replay82.sh
    PYTHONPATH=src:scripts python3 scripts/check83.py
    sh scripts/replay84.sh

These commands cover contact transmission, matched storage and work, algebraic checks, and the regularized volume, shock and compression experiments respectively. The release provides selected solvers and numerical tables. It does not regenerate every historical simulation, figure or external experimental series. The original experimental resources remain subject to their own terms at the Cambridge repository ([dataset 1](https://doi.org/10.17863/CAM.10363), [dataset 2](https://doi.org/10.17863/CAM.15218), [dataset 3](https://doi.org/10.17863/CAM.15699), [rig lengths](https://doi.org/10.17863/CAM.15226)).

## Reuse

Code is released under the [MIT license](LICENSE). Original numerical data under evidence and results are licensed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the five authors, cite the release version, link the license and identify any modifications. Third-party data are excluded from this grant.
