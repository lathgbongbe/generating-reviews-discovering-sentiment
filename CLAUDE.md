# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Reference code from OpenAI's paper *"Learning to Generate Reviews and Discovering Sentiment"* (Radford, Jozefowicz, Sutskever, 2017 — https://arxiv.org/abs/1704.01444). It exposes the pretrained byte-level mLSTM language model as a feature extractor only — training code is not included.

## Running

The only entry point is `encoder.py`:

```python
from encoder import Model
model = Model()
features = model.transform(['demo!'])   # (n_examples, 4096) final hidden state
cells   = model.cell_transform(['demo!'])  # per-timestep cell states
```

`python encoder.py` runs the README demo end-to-end. There is no test suite, no lint config, no build step.

## Architecture

- `encoder.py` — defines the model and the public `Model` class. The TF graph is built once in `Model.__init__`; weights are loaded from `model/{0..14}.npy` via a global `nloaded` counter that hands the next array to every `tf.get_variable` `initializer=load_params` call, **so variable creation order in `model()` must match the saved param order**. Notably `params[2]` is built by concatenating `params[2:6]` along axis 1 (the four mLSTM gate matrices `i,f,o,u` packed into one tensor) before graph construction — do not reorder this.
- The recurrent core is an **mLSTM** (multiplicative LSTM): inside `mlstm()`, a multiplicative term `m = (x·wmx) * (h·wmh)` modulates the hidden state before the standard LSTM gates. Weight normalization (`wn=True`) is on for the RNN and embedding but off for the output projection.
- Hyperparameters are fixed and baked into the released weights: `nhidden=4096`, `nembd=64`, `nvocab=256` (byte-level), `nstates=2` (c, h). `nbatch` and `nsteps` are the only `Model()` constructor args and only affect chunking, not the weights.
- `Model.transform` sorts inputs by length, processes them in `nsteps`-wide windows across `nbatch` batches, carrying `(c, h)` between windows, then unsorts. `Model.cell_transform` runs full sequences (length must fit in `nsteps`) and returns cell trajectories, optionally sliced to `indexes` (used in the paper to extract the "sentiment neuron" at index 2388).
- `utils.preprocess` is the canonical text → bytes pipeline: HTML-unescape, replace newlines with spaces, strip, then pad with `'\n '` front / `' '` back before `.encode()`. Any new input path must go through this or feature comparisons will be off.

## Compatibility caveats

The code targets an old stack and **will not run on modern TensorFlow or scikit-learn out of the box**. When touching it, expect:

- TF 0.x / early 1.x APIs: `tf.split(1, 4, z)` uses the old positional `(axis, num, value)` order; `tf.pack` / `tf.unpack` (renamed to `stack`/`unstack`); `tf.initialize_all_variables`; `tf.get_variable(..., dim=0)` on `l2_normalize`. Do not "modernize" these in isolation — they all have to move together.
- `from sklearn.externals import joblib` is imported in `encoder.py` but not actually used; removing the import is safe.
- `load_path='model_params/params.jl'` in the `HParams` is a vestige — the real loader is the `np.load('model/%d.npy' % i)` line directly below. Don't chase the `.jl` path.

## Conventions

- The `params` and `hps` names are module-level **globals** mutated by `Model.__init__` and read by `load_params` / `embd` / `mlstm` / `fc`. This is intentional given how `tf.get_variable(initializer=...)` works here; instantiating `Model` twice in one process is not supported as written.
- `model/` holds the 15 pretrained weight arrays — these are the deliverable, do not regenerate or rename.

## Token optimization for assistants

The whole repo is small (two `.py` files, a README, weights). Read code aggressively, but don't burn context on the binary weights:

- **Never `Read` files under `model/`.** They are `.npy` arrays — `2.npy`–`7.npy` are ~64MB each. `ls -la model/` is enough to confirm presence and sizes; the indices and shapes you need are already documented in `encoder.py:136-138` and the `HParams` block.
- To inspect a weight, use `python -c "import numpy as np; a = np.load('model/2.npy'); print(a.shape, a.dtype)"` via Bash rather than dumping the array.
- `encoder.py` is ~210 lines and `utils.py` is ~45 — prefer reading them whole over multiple ranged reads; you'll need the full file to reason about the variable-creation order anyway (see Architecture).
