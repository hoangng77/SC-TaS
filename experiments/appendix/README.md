# Appendix experiments

Each script runs from this folder, writes new runs under `$SCTAS_WORK` (default `results/appendix`),
and produces the file that is published in `data/appendix/`.

| Appendix E paragraph | Script | Published output |
|---|---|---|
| Ignoring the sharing | `separate.py run / eval / single / summary` | `sep_results.jsonl`, `sep_a0_results.jsonl`, `sep_summary.json` |
| Oracle allocations (Fig. 4) | `oracle_correctness.py oracle` | `oracle_runs.jsonl` |
| Correctness at practical levels (Fig. 1d) | `oracle_correctness.py correctness`, `natural.py run / eval` | `correctness_runs.jsonl`, `natural_S1.jsonl`, `natural_SC.jsonl` |
| Joint parameter-noise hypotheses | `joint.py high / practical / run / eval` | `joint_high.jsonl`, `joint_practical.jsonl`, `aniso_results.jsonl`, `big_results.jsonl` |
| Choice of the covariance mixture | `prior.py SC / S1` (needs the `natural.py` runs) | `prior_results_SC.jsonl`, `prior_results_S1.jsonl` |
| Random test libraries (Fig. 6) | `random_libraries.py` | `random_libraries.csv`, `random_libraries_summary.json` |

The run scripts take `<worker> <n_workers>` and can be launched as a job array. `float_rules.py` holds
the floating-point stopping statistics that are evaluated afterwards on every prefix of a run.
