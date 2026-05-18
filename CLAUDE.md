# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code accompanying the paper [Learning to Generate Reviews and Discovering Sentiment](https://arxiv.org/abs/1704.01444) (Radford, Jozefowicz, Sutskever) — the "sentiment neuron" byte-level mLSTM. Only the inference / feature-extraction path is included; there is no training code.

The entire codebase is two modules plus pretrained weights:

- `encoder.py` — the `Model` class, the mLSTM graph, and the weight-loading machinery.
- `utils.py` — `HParams`, `preprocess`, `iter_data`.
- `model/0.npy` … `model/14.npy` — serialized pretrained parameters (~340 MB).

## Running

There is no build system, test suite, requirements file, or linter config. The only CI in history is a flake8-style "linting" PR, so keep new code flake8-clean.

```
python encoder.py            # runs the __main__ demo: Model().transform(['demo!'])
```

```
from encoder import Model
model = Model()
features = model.transform(['some text'])   # (n, 4096) sentence representations
```

Run from the repository root: `Model.__init__` loads weights from the **hardcoded relative path** `model/%d.npy`. (`HParams.load_path='model_params/params.jl'` is vestigial and unused — ignore it.)

## Legacy stack — read before editing

This code targets **TensorFlow ~0.11/0.12 (pre-1.0) and old scikit-learn**. It will not run unmodified on the container's modern Python/TF. API usages that pin the version and will need rewriting if the code is ever ported:

- `tf.split(1, 4, z)` / `tf.split(1, nsteps, words)` — old axis-first argument order.
- `tf.pack` / `tf.unpack` (renamed `tf.stack`/`tf.unstack` in TF 1.0).
- `tf.concat(1, hs)` — old axis-first order.
- `tf.initialize_all_variables()` (removed in TF 1.x).
- `from sklearn.externals import joblib` (removed in scikit-learn ≥ 0.23).

Do not "modernize" these casually: a TF2 port is a substantial rewrite, not a find-and-replace.

## Architecture and the one critical invariant

**Weights load by call order, not by name.** `load_params` is a *stateful* `tf.get_variable` initializer: each call returns `params[nloaded-1]` and increments a module-global counter. The order in which `tf.get_variable(...)` is invoked while building the graph must exactly match the order the parameters were serialized into `model/*.npy`.

Consequence: **adding, removing, or reordering any `tf.get_variable` call (or any `embd`/`fc`/`mlstm` invocation) silently shifts every subsequent weight and corrupts the model.** Treat the build order in `model()` → `embd` → `mlstm` → `fc` as load-bearing.

Related quirk in `Model.__init__`: `params[2]` is reconstructed by concatenating `params[2:6]` along axis 1, then slots `3:6` are deleted. The four mLSTM gate weight blocks are stored separately on disk and merged into one tensor at load time.

The model itself: byte-level (`nvocab=256`) multiplicative LSTM, 4096 hidden units, 64-dim embedding, weight-normalized RNN (`rnn_wn=True`), output layer not weight-normalized.

- `Model.transform(texts)` → `(n, 4096)` final-hidden-state vectors. Inputs are length-sorted, sliced into `nsteps=64` windows, run in `nbatch=128` batches, then unsorted back to input order.
- `Model.cell_transform(texts)` → per-timestep cell states, used to inspect individual units (the paper's sentiment unit is a single dimension of this).
- `utils.preprocess`: `html.unescape`, newlines → spaces, pad `'\n '` front and `' '` end, then `.encode()` to bytes (the model consumes raw bytes).
