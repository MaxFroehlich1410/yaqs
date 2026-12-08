# Noisy state preparation reproduction

This bundle accompanies
*A framework for quantum state preparation under gate and idle noise*. The scope
follows the live 9 December 2026 Overleaf export of `v2/main.tex` and its
supplementary methods. The [source fingerprint](paper-source.json) identifies
the files used for the inventory. The [paper data](data/) contain the published
table and supplementary CSVs. The [archive catalog](archives.json) covers the
original scripts, fixed inputs, case rosters, saved fit and evaluation records,
and historical source used by the numerical workers.

## Start here

Run from the root of the `framework-noisy-state-preparation` checkout with
Python 3.11 or later. Verification and extraction use the Python standard
library. If you have a Git checkout, switch to this branch before running the
commands.

```sh
python3 scripts/reproduce_noisy_state_preparation.py list
python3 scripts/reproduce_noisy_state_preparation.py verify
python3 scripts/reproduce_noisy_state_preparation.py prepare "$PWD/../noisy-state-preparation-review"
```

The new workspace holds the saved outputs and the code that produced them, with
`paper-data/` for the published CSVs. Use an additional fresh workspace for
reruns since historical programs may resume or replace the corresponding output
inside their workspace. Keep a copy with the recorded results for comparison.
The archives preserve the relative paths expected by the workers and put the
paper's research implementation in the extracted `src/` directory.

## Experiment index

| Manuscript location                                               | Experiment and archived records                                                                                                                         | Reproduction                                                            |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Twelve-qubit benchmarks and Appendix C                            | Native CX, six fixed targets, RobustState and Fontana, fixed and adaptive search receipts, and final exact Aer evaluations                              | [Native CX](protocols.md#12-qubit-native-cx)                            |
| Twelve-qubit controls and Supplement §2                           | Native RXX bias sweep, conditional fidelity, and all-gate Pauli/dephasing idle sweep                                                                    | [Native RXX](protocols.md#12-qubit-native-rxx)                          |
| Layout benchmarks, Appendix B and Supplement §2                   | Nine 50/100-qubit target–width pairs, per-start layout controls, winners, and four all-gate Pauli settings at 50 qubits                                 | [Layout search](protocols.md#layout-search)                             |
| Size dependence, Appendix B and Supplement §2                     | 50–400-qubit per-start fits and winners, fixed 800-qubit TFIM layouts, and 50–800-qubit fidelity/gradient timings                                       | [Width scaling](protocols.md#width-scaling)                             |
| Training and pruning, Appendix A, Discussion and Supplement §§1–2 | Stage ladder, two training objectives, equal-CPU fits, fixed-schedule controls and native-RXX/CX disentangler comparison                                | [Training and pruning](protocols.md#training-and-pruning)               |
| Appendix A and Supplement §1                                      | Stacked-circuit density-operator and trajectory timings, 12-qubit Pauli propagation, and the 24-qubit brickwork evaluator crossover under both channels | [Fidelity evaluators](protocols.md#fidelity-evaluators)                 |
| Appendix A and Supplement §§1–2                                   | Residual staircase passes, independent bond-cap checks, and nine one-versus-two-pass controls                                                           | [Additional staircase passes](protocols.md#additional-staircase-passes) |
| Appendix A                                                        | 30-qubit XY chain, saved one- to four-pass circuits, fused-link depolarization, and digitized Wei–Malz reference                                        | [XY energy](protocols.md#30-qubit-xy-energy)                            |
| Appendix C and Supplement §3                                      | 54-qubit inverse-square Gaussian, nearest-neighbor and all-to-all preparations, and Ballarin's published simulation                                     | [Gaussian benchmark](protocols.md#54-qubit-gaussian)                    |
| Abstract, target inventory                                        | Mixed-field Ising post-quench target preparation and saved fits                                                                                         | [Post-quench states](protocols.md#post-quench-states)                   |

## Set up the numerical environment

The archived workers use Python 3.11, with the original package versions pinned
for the common review environment. They were run on macOS and Linux. Use a
single numerical thread per process unless a protocol specifies otherwise. The
historical CPU and wall times are in the result records. For timings and
CPU-limited optimizations, compare the protocol and independently scored
checkpoints. Runtime and the last update completed within a budget can vary by
machine.

```sh
review_clone="$PWD"
cd "$review_clone/../noisy-state-preparation-review"
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  -r "$review_clone/experiments/noisy-state-preparation/requirements.txt"
. .venv/bin/activate
export YAQS_ROOT="$PWD"
export PYTHONPATH="$PWD:$PWD/src:$PWD/claude-handoff"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
```

Original submission files supply the case lists, numerical limits and ordering.
The local commands in the protocol guide avoid the original HTCondor
installation paths. A full reference depth search or wide-register fit can take
hours per case. The largest density-operator checks historically requested up to
24 GB of memory. Published comparator points are available as recorded
literature values. The scripts and checkpoints for this paper's simulations are
in the bundle.
