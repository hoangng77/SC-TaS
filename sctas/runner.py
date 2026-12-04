"""One simulated run: the truth stays here and in the simulator, the policy only sees blocks.

Output folder:
    trajectory.jsonl   one record per block (fit, certificate, allocation)
    raw_data.npz       the observed blocks (x, u, x_next, action)
    run_summary.json   stopping time, decision, counts, timings
    evaluation.json    the truth and whether the decision was correct (written last)
"""
from __future__ import annotations

from pathlib import Path
import platform
import time

import numpy as np
import scipy

from .io import canonical_hash, write_json, append_jsonl, jsonable
from .policy import Policy, FixedTargetPolicy
from .simulator import Simulator


def stream_id(model, truth, replication):
    """Noise-stream identifier. It depends on the model, the instance and the replication, but not
    on the allocation rule, so every rule is run on common random numbers. (The "split" tag is a
    fixed label kept so that the published runs reproduce exactly.)"""
    model_hash = canonical_hash({"model": model.name, "definition": model.exact_definition,
                                 "prior": model.prior, "H": model.H})
    return canonical_hash({"split": "development_10", "model_hash": model_hash,
                           "instance": truth.instance_id, "replication": int(replication)})


def run_trial(model, truth, *, method="P1", replication=0, seed=20260923, output, B_max=256,
              max_cells=512, oracle_max_cells=512, delta=None, log_inv_delta=320.0, continuation=False,
              fixed_allocation=None, project=True, skip_thresholds=None, precision_bits=128):
    """Run Algorithm 1 until the first certified crossing (or B_max blocks).

    method: "P1", "P2", "P3", or "fixed" with `fixed_allocation`.
    continuation: keep sampling after the stop, to record later crossings on the same path.
    """
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite {output}")
    output.mkdir(parents=True, exist_ok=True)
    if log_inv_delta is not None and delta is not None:
        delta = None
    sid = stream_id(model, truth, replication)
    config = {"method": method, "seed": int(seed), "replication": int(replication), "stream_id": sid,
              "model": model.name, "B_max": int(B_max), "max_cells": max_cells,
              "oracle_max_cells": oracle_max_cells, "delta": delta, "log_inv_delta": log_inv_delta,
              "continuation": continuation, "prior": model.prior, "precision_bits": int(precision_bits),
              "fixed_allocation": None if fixed_allocation is None else np.asarray(fixed_allocation)}
    write_json(output / "run_config.json", config)
    options = dict(max_cells=max_cells, oracle_max_cells=oracle_max_cells, delta=delta,
                   log_inv_delta=log_inv_delta, precision_bits=precision_bits, skip_thresholds=skip_thresholds)
    policy = (FixedTargetPolicy(model, fixed_allocation, project=project, **options) if method == "fixed"
              else Policy(model, method=method, **options))
    env = Simulator(model, truth, seed=seed, run_id=sid)
    started = time.perf_counter()
    status, reason = "censored", "B_max"
    try:
        while policy.B < B_max:
            if policy.first_stop_B is not None and not continuation:
                break
            block = env.sample_block(policy.choose_action())
            append_jsonl(output / "trajectory.jsonl", policy.observe(block))
        if policy.first_stop_B is not None:
            status, reason = "stopped", "certified_crossing"
    except Exception as exc:
        status, reason = "numeric_failure", f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - started
    blocks = policy.stats.blocks
    if blocks:
        np.savez_compressed(output / "raw_data.npz", x=np.stack([b.x for b in blocks]),
                            u=np.stack([b.u for b in blocks]), x_next=np.stack([b.x_next for b in blocks]),
                            action=np.asarray([b.action for b in blocks]),
                            block_id=np.asarray([b.block_id for b in blocks]))
    stopped = policy.first_stop_B is not None
    summary = {**config, "status": status, "reason": reason,
               "tau_blocks": policy.first_stop_B if stopped else None,
               "label": policy.first_label if stopped else None,
               "blocks_collected": policy.B, "N": policy.tracking.N,
               "d": model.state_dim, "p": model.param_dim, "K": model.num_actions, "H": model.H,
               "initialization_blocks": model.initialization_blocks,
               "wall_seconds": elapsed, "module_wall_seconds": policy.timers,
               "fallback_blocks": sum(r["allocation_source"] == "uniform" for r in policy.rows),
               "versions": {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__}}
    write_json(output / "run_summary.json", summary)
    write_json(output / "evaluation.json", {
        "theta_star": truth.theta, "Q_star": truth.Q, "h_star": truth.label,
        "correct": bool(policy.first_label == truth.label) if stopped else None})
    return jsonable(summary)
