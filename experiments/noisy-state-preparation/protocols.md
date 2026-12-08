# Numerical protocols

Start in the extracted workspace with the
[numerical environment activated](README.md#set-up-the-numerical-environment).
Paths here are relative to that workspace. A case index is zero-based. The case
maps are the full input specification, including optimizer limits and seeds. A
result path under `recorded/` is part of the frozen evidence. Run commands in a
disposable copy if they target a saved result directory. Set `work` once when
opening your shell.

```sh
work="$PWD"
handoff="$work/claude-handoff"
referee="$handoff/referee-studies/results"
recorded="$handoff/recorded"
export B_JOB_ID=local
```

## 12-qubit native CX

Use `targets12.npz` from the saved campaigns. It contains Gaussian amplitudes
with mean 0.5 and width 0.1, the three TFIM ground states (`tfim_ferro`,
`tfim_critical`, `tfim_para`), and the two random MPS (`random_mps_bond2`,
`random_mps_bond3`). The target ID for the Gaussian is
`gaussian_mu0p5_sigma0p1`. The native gate error rates are 0.0003 and 0.0036,
with unbiased Pauli windows and no idle noise. Use seeds 300, 400 and 500. The
final score is the fidelity fraction from Qiskit Aer 0.17.2.

- **Fixed-depth reference searches.** The inputs and scripts are under
  `output/aer-depth-search-20261129`, `output/aer-paper-followup-20261129` and
  its `fontana-parallel` subdirectory. `campaign.json` enumerates
  `run_case.py CASE_ID` jobs. `paper-plan.json` enumerates
  `run_refit.py REFIT_ID` jobs and identifies each training receipt. Use the
  original campaign that owns each job and add its sibling training directory to
  `PYTHONPATH` for the refitter. Run RobustState at depths 2 and 4 (500 ideal /
  50 noisy Adam updates) and Fontana at depths 1, 2 and 4 (200 ideal / 200 noisy
  BFGS iterations). The final cap is 80 L-BFGS-B iterations. The extra
  fixed-depth Fontana grids use the sealed candidate receipts, QPY circuits and
  `submission/run_refit.py` in the `fontana-saved-aer-20261206` and
  `q12-reference-comparison-20261207` directories. The two manifests in
  `archive/` identify their original trainers. The refits used one numerical
  thread for the saved RobustState worker and four Aer threads for the Fontana
  refit cohort specified in the reference reports.
- **Adaptive-depth reference searches.** In
  `ac-minimal-20261205/server/reference` or `server/fontana`, give the
  corresponding `snapshot` precedence on `PYTHONPATH`. In either directory,
  `referee_c_reference.py finish METHOD TARGET SEED 0` starts at depths 1, 2, 4,
  applies the saved stopping criterion and refits the noisy-fidelity winner. It
  uses 500 ideal and 200 noisy iterations per depth and 80 final L-BFGS-B
  iterations. For example, from `server/fontana` run

  ```sh
  export PYTHONPATH="$PWD:$PWD/snapshot:$PWD/snapshot/src:$PYTHONPATH"
  python referee_c_reference.py finish fontana tfim_critical 300 0
  ```

  Keep the `inputs.json` manifest with the worker. Move `results/train` and
  `results/final` aside in the rerun copy to start fresh. The worker's exact Aer
  replay uses the same scoring convention as the reference table.
- **Native-CX framework.** Work in `ac-minimal-20261205/server/staircase` and
  use `submission/staircase/staircase.dag` for the order. The worker takes
  `referee_c_staircase.py ACTION TARGET SEED LAYOUT CUTOFF`. First train layouts
  `one` and centers `1` through `9` with cutoff `.01`. Include the uncut `one`
  baseline. After the scan, prune `one` and `best` at cutoffs `0` and `.01`. Run
  `final TARGET SEED one 0`, then run `referee_c_score.py TARGET SEED` with the
  adjacent `server/reference` Aer modules before the shared modules on
  `PYTHONPATH`. For training use `YAQS_ROOT="$PWD/snapshot"` and add
  `$YAQS_ROOT`, `$YAQS_ROOT/src` and
  `$YAQS_ROOT/output/compact-q12-manuscript-followup/adapted` to `PYTHONPATH`.
  The `train`, `prune` and `final` records contain masks, angle vectors and the
  budget actually consumed.
- **Table aggregation.** Read
  `q12-reference-comparison-20261207/provenance/comparison-portable.json` for
  the 90 fixed-depth refits and corresponding input records, keyed by target,
  method, seed and depth. Its paths are relative to the workspace. The archived
  best and per-seed tables and `matched/native-cx-by-seed.csv` trace the 54
  adaptive or framework finals. For each of the six targets, take the best
  framework finalist over the three seeds. For each reference use the maximum
  over fixed and adaptive protocols and the available seeds. Round to two
  decimals after multiplying by 100. Compare with `paper-data/q12-cx.csv`.

## 12-qubit native RXX

Run `sweep.py` from `claude-handoff/` to generate the six-target bias sweep. The
script fixes the parent topology, uses construction seeds 1701–1703, holds gate
rates constant and optimizes the exact full channel over six bias values with
`r=0`. `sweep.json` contains the ideal-fit and noisy-fit fidelities `F` and
conditional fidelities `T` for every start.

The `sched_cases.json` roster contains the `β∈{0,1}` and
`r∈{0,0.0003,0.001,0.0036}` schedule settings. Run
`python sched_job.py sched_cases.json INDEX` for the initial one-sided and
fixed-center cases and `python sched2_job.py sched_cases.json INDEX` for the
center scan with the reported ALAP timing. Compare `sched_results/` and
`sched_results2/` using `python sched_collect.py sched_results sched_results2`.
Use the mean over the three construction seeds. Compare the selected layout and
pruning control with the trained one-sided baseline within each target and rate.
`paper-data/idle-sweep.csv` carries the 18 unbiased nonzero-idle cells.
`sched_summary.json` also carries the all-gate dephasing cells.

## Layout search

The frozen target tensors are in `claude-handoff/wide_targets`. The standard
window uses RXX dephasing at 0.0036 with ideal one-qubit gates and
`r∈{0,0.0003,0.001}`. The all-gate control uses Pauli rates 0.0003 and 0.0036
and the two `r` values in the paper. Keep these records with their own channels.
Each eligible layout uses the constructed angles plus two starts perturbed at
standard deviation 0.1. Start identifiers are `0`, `1`, and `2`.

1. In `claude-handoff/`, use `fw_train_cases.json` and `fw-train-indices.txt`
   for the restricted search. Each index row gives the index and script name.
   Run `python wide_job.py fw_train_cases.json INDEX` or
   `python seg_job.py fw_train_cases.json INDEX` as specified.
   `python make_fwseed_cases.py prune` ranks the resulting fits by exact noisy
   fidelity. Run `python prune_wide_job.py fw_prune_cases.json INDEX 50400` for
   each generated case. Run `python fw_collect.py RUN_DIR` to summarize a
   training and pruning workspace. The saved version is in
   `recorded/framework-seeds-20261126/`.
2. The brickwork competitors run through `referee_b_job.py` in the reduced
   campaign and `referee_b_remaining_worker.py` in the larger roster. The frozen
   plans and records are in `recorded/referee-b-reduced-20261204`,
   `recorded/referee-b-remaining-20261205` and
   `referee-studies/results/b-corrected-20261205/submission`. Use each campaign
   and its own `plan.json`, `targets/`, worker sources and task files in the
   corresponding `submission/` directory. Run
   `python referee_b_job.py ideal IDEAL_KEY`,
   `python referee_b_job.py noisy NOISY_KEY` and
   `python referee_b_job.py prune NOISY_KEY` for the staged reduced campaign. A
   depth-four ideal fit uses its matching depth-two parent. For the larger
   roster, set `B_REVISION` to `plan.json`'s `revision` and pass the same
   actions and keys to `referee_b_remaining_worker.py`. Retain the recorded
   `results/validation` and the reused ideal fits listed in the plan when
   regenerating later stages. To rebuild the verified inputs with
   `initialize all`, first copy `claude-handoff/wide_targets` into the archived
   `framework-seeds-20261126` and `size-series-20261127` directories. For the
   corrected mixed-field branch run
   `python referee_b_corrected.py worker ACTION KEY` from its submission
   workspace. Each plan maps `ideal` to its starting tensors and `noisy` to the
   required ideal result. The prune roster and the staged records identify the
   actual candidates and eligible deletions.
3. For the four **all-gate** 50-qubit settings, the 50-qubit plan and the
   complete worker are under `ac-minimal-20261205/server/wide`. Call
   `python referee_a_minimal.py ideal IDEAL_KEY`, followed by `noisy NOISY_KEY`,
   `select CELL`, `pick CELL-INDEX` and `report all` as enumerated by
   `submission/wide`. The matching gate-only and idle-noise records for the two
   targets are in `server/wide/results/`, `server/confirmation/` and
   `final/wide-by-seed.csv`. These are independent of the wide dephasing cells.

Use the best exact noisy score across schedules and starts for the winner table
and resource counts in `paper-data/layout-winners.csv`. The circled staircase
controls and the filled three-start means in the idle plot come from
`paper-data/layout-controls.csv`, `manuscript_v2/data/fw_cases.json` and
`manuscript_v2/data/size_cases.json`. For the separate pruned one-sided versus
selected segmented contrast use the `one_pruned` and `seg_pruned` entries for
the 50-qubit mixed-field target at `r=0.001`, paired by seed.

For the XXZ target generation and cutoff control, run
`python output/q80-q100-scaleup/pool/published_xxz.py WIDTH NEW_FOLDER` for 50
or 100. The routine uses TeNPy 1.1.1, the starting alternating spin pattern with
seed 20261121, Sz conservation, bond cap 100 and up to ten sweeps. It writes the
`published` and `tighter` tensors with their energies and a squared overlap in
`sensitivity.json`. The layout workers use the paper's frozen tensors in
`wide_targets`.

## Width scaling

Use `size_train_cases.json` and `size-train-indices.txt` from `claude-handoff/`
with the same two fitting scripts as the layout search. Run
`python make_size_cases.py prune`, then use `prune_wide_job.py` with the
`size-prune-indices.txt` roster. Pass `50400` for the CPU-second pruning cap
recorded in `size-prune.sub`. Saved fits and pruning records are under
`recorded/size-series-20261127/`. The `make_size_targets.py` and
`reach_tfim/make_targets*.py` scripts regenerate the Ising targets. Existing
`.npz` inputs preserve the tensor gauges used by the workers.

Run `python size_collect.py` to recompute the mean best staircase or segmented
score across the three starts, then fit a straight line to `log(F)` versus width
and interpolate the 80% crossing in log fidelity between the bracketing measured
widths. Compare the output with `paper-data/scaling-fidelity.csv` and
`paper-data/scaling-fits.csv`. The wider best-observed panels use the layout
comparison records, including the corrected 300/400-qubit mixed-field
candidates. At 300/400 qubits with `r>0`, use segmented and brickwork candidates
in the expanded search. Keep this best-of-starts calculation separate from the
restricted exponential fit. Compare the selected ideal fidelities at 200 sites
using the same selected schedule identifiers.

For the 800-qubit TFIM control, run
`python reach_tfim/reach_job.py reach_tfim/reach_cases.json INDEX` from
`claude-handoff/`. The three reported IDs are `tfim800_idle0_one`,
`tfim800_idle0.0003_seg4` and `tfim800_idle0.001_seg3`. Compare the final
pre-pruning noisy values in `recorded/reach_tfim/results/` with log-linear fits
to the 50–400-qubit pre-pruning data. For the independent single-core evaluator
gradient timing, run `python time_size.py` from `claude-handoff/`. It records
the median of nine evaluations after a warm-up. The saved timing receipt is
`time_size.json`.

## Training and pruning

- **Gate-only 50-site mixed-field stage ladder.** The full angle-and-mask record
  is `output/q40-q50-stage-audit/blocks/ising-mixed-50-pruning-states.npz`, with
  stage scores and each deletion in `ising-pruning-replay.json` and
  `ising-stages.csv`. Regenerate the guarded path using
  `output/noisy-prep-campaign-20261121/local/prune.py`, with the frozen q50
  parent and target, five passes, per-deletion loss 0.01, total allowed loss
  0.05 and 120 repair iterations per pass. The exact options are in the recorded
  guard receipt. Start the paired noisy fits as follows.

  ```sh
  fitter=output/q40-q50-exact-hybrid/local/run.py
  python "$fitter" 50 guarded --methods lbfgsb --maxiter 512
  python "$fitter" 50 paired-both-ideal --methods lbfgsb --maxiter 1000
  ```

  The intermediate stage `F` is scored under gate dephasing even when the
  optimizer fits ideally. The idle-noise ladder is read from the seed-zero
  segmented records for 50-site mixed-field Ising, 50-site Schwinger, 100-site
  mixed-field Ising and 100-site TFIM at `r=0.001`. Use `construction`, `ideal`,
  `noisy`, and `pruned` in the frozen `manuscript_v2/data/` selections and use
  their matching windows and gate counts.
- **Fixed schedules and sampling controls.** Use
  `output/q40-q50-exact-hybrid/local/REPRODUCE.md` and `preregistration.json`
  for the three seeds `202611219711`–`202611219713`.
  `python output/q40-q50-exact-hybrid/local/confirm.py SEED` fits 100 histories
  at both widths. The paired complete-channel workers use
  `run.py WIDTH guarded --methods fixed-2 --sweeps 4096`. The 100-site
  mixed-field 64-sweep bank control is
  `output/q80-q100-scaleup/ising/mixed-field/confirm.py 100 SEED`, with the
  three seeds in that directory's preregistration. The deterministic control
  uses the matching frozen `guarded` template. For TFIM at 100 sites, see
  `output/q80-q100-scaleup/ising/tfim/pilot.py 100 lbfgsb STEPS` and its saved
  q100 result and initial tensors. The fixed richer TFIM at 200 sites is
  `output/protected-ising-richer/layers/pre.py 1 same`, followed by
  `hybrid.py pre-same-1 noiseless 128 2` and
  `hybrid.py pre-same-1 IBM-dephasing 128 2`. Add
  `output/connected-80-followup/spin` to `PYTHONPATH` for these workers. The
  historical angles, best iterates and independent scores are in `pre-same-1`.
- **Equal-CPU and native gate controls.** The exact original q50 inputs, three
  confirmation banks, CPU-matched ideal-only run, native-CX and RXX compilers
  and assessed fidelities are in the two evidence ZIPs under
  `output/noisy-prep-campaign-20261121/report`. Extract `finalist-evidence.zip`
  and `published-comparison.zip` separately and follow `REPRODUCE.md` and
  `PUBLISHED-REPRODUCE.md` from that directory. Use the original bank identities
  for the 95.90% mean and the matched ideal-only arm for 86.52%. Compare all
  three circuit banks under the physical RXX/CX channels and the 25-gate CVD
  pair template under each alphabet. The original CVD reconstruction uses Julia
  1.12.1 and the archived `Manifest.toml`.
  [Mansuroglu and Schuch code release](https://doi.org/10.5281/zenodo.15058443)

## Fidelity evaluators

From `claude-handoff/`, `python approx_job.py approx_cases.json INDEX` runs one
stacked-circuit evaluator case. `make_approx_circuits.py` and `hard_targets.py`
construct the circuit and target fixtures available in `approx_circuits` and
`hard_targets`. The case list differentiates truncation caps, uncapped density,
independent trajectories, exact dense references and order/weight sweeps for
Pauli propagation.
`python approx_collect.py recorded/stacked-evaluators/approx_results` summarizes
the saved records. For the 24-qubit brickwork entanglement study, use
`python approx_job.py planted_paper_cases.json INDEX` and
`python planted_collect.py recorded/brickwork-evaluators/approx_results`. The
saved states are outputs of the corresponding noiseless circuits. Preserve the
angle category, central-cut entropy, channel and depth when comparing the
methods. The recorded error variance, CPU per trajectory and bond cap supply the
crossover values in `paper-data/evaluator-costs.csv`. The requested precision is
0.001 in fidelity fractions, and trajectory costs at that precision are
estimates from the sample variance.

## Additional staircase passes

Run `python deep_job.py deep_cases.json INDEX` from `claude-handoff/`. The case
roster fixes the target, residual pass count, ideal fit, noisy fit and the bond
caps of the objective and independent rescore.
`python deep_collect.py recorded/staircase-passes/deep_results` reconstructs the
table. Use the same `deph_idle` and `pauli` channels for a comparison across
pass counts and keep the ideal-fit and trained scores separate. Use the
independently rescored angles for the reported noisy-fidelity rankings.

The separate one-start negative controls use `controls/q12-second-pass` and
`controls/wide-second-pass`. In each directory, run
`PYTHONPATH="$PWD/lib:$PYTHONPATH" python worker.py CASE_ID local` for the IDs
in its `cases.txt` and compare against `summary.csv`. The wide protocol limits
each arm to ten CPU minutes. The published small-register range uses the
`prune-first` rows. Compare `baseline_F` with `final_F` for the six targets. The
`defer-pruning` rows record the other pruning order.

## 30-qubit XY energy

The `xy30` directory has the generated XY target and case files with one and two
passes at its root, three passes in `third-layer`, and four in `fourth-layer`.
Run `PYTHONPATH="$PWD/lib:$PYTHONPATH" python worker.py CASE_ID local` in each
of those directories. The `cases.txt` files enumerate the XY fits used in the
paper. Keep the saved ideal and noisy training checkpoints for both channels.

For the published figure's exact schedule convention, fuse gates on each logical
two-qubit link and compute the energy per site using the saved final angles. Run
the following from the extracted workspace. The recorded replay keeps the
original unrounded energies, link counts and rates.

```sh
python xy30/energy-comparison/replay.py --workers 1 \
  --rates published-gate published-idle \
  --stages selected ideal-trained --output xy-replay.json
```

Check that the best noiseless point at depth 33 and the best fused gate-only and
idle-only points agree with `xy30/energy-comparison/published-rate-replay.json`.
For the reference, use `reference-results.json`.
`digitize_reference.py xy_noi_fig.pdf energy_verify.pdf --output new-reference.json`
extracts sequential values from the vector figures of the source archive. The
noisy reference points add the increments from Fig. A6 to their matching Fig.
3(a) values. [Wei and Malz paper](https://doi.org/10.22331/q-2026-04-21-2079) ·
[arXiv v2 source figures](https://arxiv.org/src/2503.14645v2)

## 54-qubit Gaussian

The paper's comparison is against the inverse-square Gaussian using the
angle-dependent `RZZ` product depolarization in Ballarin et al. The `literal`
directory contains the full assessment target and the capped fit target. The
thresholds are 0.0001 radians and no idle dephasing. The literature's 95.6% with
255 entanglers is the published simulation result.
[Ballarin et al., equations and circuit comparison](https://arxiv.org/html/2511.15674v1)

For the paper's nearest-neighbor Schmidt preparation, run these commands from
the extracted workspace with the default numerical environment.

```sh
compact=output/ballarin-q54-compact-h2
python "$compact/schmidt.py" literal 0
python "$compact/fold.py" literal schmidt-0
python "$compact/fitrank.py" literal schmidt-0-short lbfgs 150
python "$compact/check.py" literal schmidt-0-short lbfgs 150 16384
```

The archived 103-pulse endpoint is in
`literal/schmidt-0-short/lbfgs/verification-150/native.json` within that
campaign. The row with constructor `Sequential Schmidt` and case `literal` in
`report/verified-circuits.csv` gives the independent full-reference score and
circuit hash. For the all-to-all 80-pulse result, run both analytic-start fits
and ranking as listed in `output/ballarin-q54-h2-noise/package/README.md`. Its
independent full-reference replay uses `verification/check.py`,
`replay/analytic840/native.json`, and
`output/ballarin-q54-ours/targets/literal/reference/arrays.npz`. The 80-pulse
endpoint rounds to 94.5%.

## Post-quench states

The abstract includes post-quench states in the target inventory. The
preparation uses the mixed-field Ising quench from a Néel state with
fourth-order TEBD; `quench_targets/` has the archived tensors. In
`claude-handoff/`, use `quench.py` for target generation, `qideal.py` to
generate the ideal-fitted starts, `qtrain_job.py qtrain_cases.json INDEX` to run
a specified training arm and `qeval_job.py qeval_cases.json INDEX` for an
independent assessment. Place training results under `qtrain_results/` before
assessment. `qeval_collect.py` takes `recorded/post-quench/qtrain_results` and
`recorded/post-quench/qeval_results` to rebuild the archived report. The live
abstract names this family without reporting a numerical comparison.
