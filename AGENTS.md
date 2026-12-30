# AGENTS.md

Guidance for AI agents working in this repository.

## What this is

A fork of the authors' code for *Compute-optimal data scaling for neural surrogates via multi-fidelity training* (Setinek et al., NeurIPS 2026, [arXiv:2610.17221](https://arxiv.org/abs/2610.17221)). We did not write `grid/` or `mesh/`.

Our goals, in order:

1. **Reproduce:** rerun the authors' experiments and compare with their published results.
2. **Improve:** find weaknesses in the methodology and test changes against the reproduced baseline.

The paper's question: given a fixed simulation budget B, which mix of cheap low-fidelity (LF) and expensive high-fidelity (HF) samples gives the lowest test error on HF data? The mix is p(ξ) ∝ exp(λξ), where ξ ∈ [0, 1] is the normalized fidelity. λ → +∞ means HF only, λ = 0 is uniform, λ → −∞ means cheapest only. λ* is the best λ at a given budget. B~ = B / (cost of one HF sample).

## Whose code is whose

| path | origin | notes |
|---|---|---|
| `grid/` | authors | Poisson 1D/2D/3D, FNO and U-Net, **JAX**, `uv`. See `grid/README.md` |
| `mesh/` | authors | elasticity, hyperelasticity, airfoil RANS; Transolver and AB-UPT, **PyTorch**, conda + pip. See `mesh/README.md` and `mesh/AGENTS.md` (code layout and conventions) |
| `notebooks/` | ours | Colab: `download-data.ipynb` (airfoil data to Drive), `airfoil-experiment.ipynb` (retrain and compare with the paper) |
| `prepare_airfrans_pairs.py`, `test_airfrans_loader.py` | ours | builds LF/HF airfoil pairs on a common mesh, following the authors' earlier 2025 paper. The authors' training code does not use it |

The last upstream commit is `f5a5f77`. To see everything we changed in the authors' code: `git diff f5a5f77 -- grid mesh`.

`grid/` and `mesh/` are independent projects with separate environments. Run commands from inside the folder they belong to.

## Commands

```bash
# grid/ (use JAX_PLATFORMS=cpu without a GPU)
uv sync
uv run pytest                                   # all tests
uv run pytest tests/test_fidelity.py            # one file
bash sweeps/smoke_test.sh                       # two tiny end-to-end runs
uv run python -m experiments.run axis=truncation_1d arch=unet lambd=0 budget=3000 seed=0

# mesh/ (no test suite)
pip install -e ".[dev]"
python main.py dataset=airfoil model=transolver_airfoil training=airfoil logging=local
ruff check .

# analysis of the published results, CPU only, no datasets needed
cd mesh/paper/extrapolation && python recipe.py

# our pair-building script, from the repo root
python -m unittest test_airfrans_loader
```

## Compute

Check for a GPU before proposing a run. Our training runs on Colab, not on the local machine. Approximate cost per run on an A100, from the paper and READMEs:

| experiment | time per run |
|---|---|
| Poisson 1D / 2D (MIG slice) | 3–6 min / 20–40 min |
| Poisson 3D | 1–6 h |
| elasticity, solver axis (Transolver) | 2–3 h |
| elasticity, discretization axis | 6–15 h |
| airfoil, Transolver / AB-UPT | 9–13 h / ~20 h |

The full study took over 12,000 GPU-hours, so we reproduce selected cells, not whole sweeps. The 1D/2D Poisson runs are the cheapest place to test a new idea. Start with the published CSVs: many questions about λ*, savings and seed variance need no training.

## Published results (the reference)

- `grid/data/results.csv`: all 9,317 Poisson runs. Filter `experiment == "main"` for the main study.
- `mesh/paper/results/*.csv`: one row per mesh run.

Never overwrite these files. `mesh/evaluate.py --out paper/results/...`, as shown in the authors' README, would do that; write our results somewhere else.

## Pitfalls

**Metrics**
- In `mesh/paper/results/*.csv`, columns named `val/...` are **test-set** metrics. The validation loss is `ckpt_val_loss`.
- For airfoil, do not use `val/rel_l2_loss_fields_avg` from the CSV. It averages over all nodes and is about 2.5 for every Transolver run. Use `val/volume_rel_l2_loss_fields_avg` and `val/surface_rel_l2_loss_fields_avg`. The metric with the same name logged during training is a different quantity (volume + surface sum).

**Seeds**
- In `mesh/`, `seed` changes only model initialization and training randomness. The splits and the fidelity mix are fixed by `dataset.composition_seed` (42), so the spread over seeds does not include data-sampling variance. In `grid/`, `seed` also redraws the training data.
- Seeds differ per experiment: airfoil 43–45, elasticity mostly 42–44, Poisson 0–5 (3D: 0–2).

**λ and budget**
- λ is not comparable between the two folders. `grid/` normalizes the raw fidelity value; `mesh/` normalizes the theoretical error (`_linearize_fidelities` in `mf_surrogates/data/base.py`).
- In `mesh/`, budgets are in raw cost units (`cost_column`), not B~. The conversion is in each dataset config.
- In `mesh/`, `lambd` takes precedence over `n_samples_target`. With `hf_only=true` (the default) both are ignored, so a multi-fidelity run needs `hf_only=false`.
- Each training case is used at one fidelity only, so the mix is limited by the number of cases (1,301 for airfoil, 8,000 for the discretization datasets). At large budgets this rules out very low λ.

**Running**
- `mesh/` logs to Weights & Biases by default, and `mesh/evaluate.py` finds runs only through it. With `logging=local`, call `evaluate_checkpoint` from `mf_surrogates/eval/evaluate.py` directly, as our notebook does.
- The `mesh/` trainer saves `last.pt` but cannot resume from it. Our notebook patches this in by exact string replacement, so edits to `mf_surrogates/train/trainer.py` can break the notebook.
- `airfoil-experiment.ipynb` clones the repo from GitHub at a pinned `COMMIT`. Local or newer changes have no effect there until they are pushed and the pin is updated.
- `grid/` skips a run if its `result.csv` exists. Settings outside the directory name (axis, arch, dim, λ, budget, seed) do not trigger a rerun, so give changed configurations their own output directory.
- `prepare_airfrans_pairs.py` makes its own random train/test split. Results on it are not comparable with the paper's airfoil test set.

## Working rules

- **Keep the baseline reproducible.** Put a method change behind a new config option that defaults to the authors' behaviour, or in a new file. Avoid unrelated refactoring or reformatting in `grid/` and `mesh/`.
- **If you find a bug in the authors' code**, report it with evidence and its likely effect on the results before fixing it. A fix can break comparability with the published numbers.
- **Change one thing at a time**, and compare at equal B~, model, training steps and seeds. Baselines are HF-only *and* the authors' best λ at that budget; beating HF-only alone is not an improvement over the paper.
- **Report mean ± std over seeds** and the number of seeds. Say so when a run differs from the paper's setup (fewer steps, one seed, resumed training).
- **Choose settings on validation data, not test data.** The paper's λ* and savings take the minimum *test* error over the λ grid, so state which rule a comparison uses.
- Don't commit datasets, checkpoints or run outputs. There is no root `.gitignore`; only `grid/` and `mesh/` have one.

## Where improvements could come from

The authors list these as limitations or future work (Section 6 and Appendix L.1). Check them against the paper before building on them:

- **Mixture family:** only the one-parameter exponential was studied in depth. On the hyperelasticity solver axis, a two-level (binary) mix was marginally better at its optimum.
- **Finding λ\*:** the rule λ* = a + b·log(B~) needs pilot runs and is weaker on some discretization settings. The authors suggest active learning or theory instead.
- **Using the fidelities:** they mix all samples from the start with scalar conditioning. Fidelity schedules, pretraining then fine-tuning, and dedicated fusion methods are untested.
- **Scope:** model size and training length are varied only in ablations, and all problems are steady-state.
