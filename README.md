# SC-TaS: active identification with an unknown noise covariance

Code and data for the L4DC 2027 paper *Estimating the Noise Is Not Enough: Active Identification with
Unknown Noise Covariance* (Lin, Nguyen, Xu, Ruchkin).

Shared-Covariance Track-and-Stop (SC-TaS) decides which of several hypotheses (parameter boxes) a
dynamical system is in, by choosing which controller to run next. The process-noise covariance is
unknown and shared by all controllers. SC-TaS fits the parameter and the covariance jointly, allocates
controllers by the log-determinant information rate, and stops with a likelihood certificate whose
bounds are computed in interval arithmetic, so the error probability stays below δ for every parameter
and covariance.

## Layout

```
sctas/            the algorithm (Algorithm 1 of the paper)
  policy.py         sampling and stopping rule
  estimation.py     joint fit of (theta, Q) with certified admission check
  certificates.py   certified profile and mixture bounds (Arb ball arithmetic)
  planner.py        maximisation of the estimated rate D_hat(w), log-det or trace
  tracking.py       forced exploration and cumulative tracking
  models.py         affine models and the static benchmark S1
  plants.py         pendulum, cart-pole, two-link arm, spacecraft
  runner.py         one simulated run; rules.py: the four allocation rules
experiments/      main studies (task lists, driver, Slurm scripts), theory predictions,
                  appendix/ (natural method, separate covariances, joint hypotheses, priors, oracles)
analysis/         Tables 1-2 and every number quoted in the paper
figures/          Figures 1-6
data/             results used in the paper (main runs, appendix summaries, predictions)
tests/            reproduction and algorithm checks
```

## Install

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The certificates need `python-flint` (Arb); there is no floating-point fallback.

## A single run

```python
from sctas import make_s1, box_center_truth, run

model = make_s1(alpha_deg=90)                  # or make_plant("Spacecraft_lib6")
truth = box_center_truth(model, 0)             # simulation only; the policy never sees it
summary = run(model, truth, "sctas", output="runs/s1", replication=0, seed=20260923,
              B_max=900, log_inv_delta=320)
print(summary["tau_blocks"], summary["label"])  # 309 0
```

Rules: `sctas` (P1), `knownq` (P2, trace rate with the plug-in covariance), `uniform` (P3) and
`dopt` (classical D-optimal design). The data files use the codes P1, P2, P3 and DOPT.

## Reproducing the paper

Tables, numbers and figures from the published results (a few minutes):

```bash
python analysis/make_tables.py       # analysis/out/table_main.tex, table_appendix.tex, numbers.tex
python analysis/verify_numbers.py    # independent recomputation of the main numbers
bash figures/make_all.sh             # figures/out/fig_*.pdf
pytest tests                         # reruns three published runs and checks them exactly
```

Rerunning the main studies (12,800 runs, about 200 CPU hours) on a Slurm cluster:

```bash
cd experiments/slurm
bash submit.sh                       # writes the task lists and submits cmp, alpha and rank
bash status.sh
python ../../analysis/collect.py ../../results/results     # then make_tables.py as above
```

`experiments/run_tasks.py` runs any slice of a task list without Slurm. Replication r uses the same
seed for every rule, and the noise of the k-th use of a controller is the same across rules, so the
comparisons are paired. With the versions in `requirements.txt` the runs reproduce the published
stopping times exactly.

The theory predictions (`data/theory/`) come from `experiments/theory.py`, and each appendix
experiment has its own script in `experiments/appendix/` (see the docstring at the top of each file).
The raw run records (one JSON file per run) are attached to the GitHub release.

## Citation

```bibtex
@inproceedings{lin2027noise,
  title     = {Estimating the Noise Is Not Enough: Active Identification with Unknown Noise Covariance},
  author    = {Lin, Ziyuan and Nguyen, Hoang Ngoc and Xu, Jie and Ruchkin, Ivan},
  booktitle = {Proceedings of the Learning for Dynamics and Control Conference (L4DC)},
  year      = {2027}
}
```

## License

MIT
