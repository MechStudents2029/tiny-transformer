# Development notes

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
pytest -q
```

Only `numpy` and `pytest` are allowed as dependencies. `matplotlib` is an
optional extra (`pip install -e ".[viz]"`) used only to draw PNG heatmaps;
nothing in the package or the tests imports it.

## Adding a layer

1. Subclass `Module`. Put trainable arrays in `self.params` and same-shaped
   arrays in `self.grads`. Composite layers return their sub-layers from
   `children()` so `named_parameters()` finds them.
2. `forward(x)` caches what `backward` needs. `backward(dout)` overwrites
   `self.grads` (it does not accumulate) and returns `dL/dx`.
3. Write the derivation in the README or `docs/` alongside the code.
4. Add a `check_module` test in float64 that requires relative error `< 1e-7`,
   and make it part of a full-model `check_model` test.
5. Keep constants as Python floats (`float(np.sqrt(...))`), not NumPy
   scalars. NumPy 2 promotes `np.float64 * float32 array` to float64, which
   silently slows float32 training down.

## Results in the README

Only numbers produced by a script in this repo, with the command, the date
and the environment. Raw logs and JSON go in `results/`.
