# Config instances

Python files, each exposing `get_config()` (a single experiment) or `get_sweep()` (a list of them).

```
data/          reusable DataConfig fragments, one per resolution/split combination
experiments/   one file per experiment; `_base.py` holds the shared defaults
sweeps/        get_sweep() files that expand a base config across an axis
generate/      data-generation recipes
```

Being python rather than YAML, a config can import a base and mutate it with
`dataclasses.replace`, compute derived values, and loop to build a sweep:

```python
def get_sweep():
  base = importlib.import_module("_base").get_config()
  return [
    dataclasses.replace(base, name=f"ablation/{m}", model=dataclasses.replace(base.model, ...))
    for m in ("none", "film", "adaln_zero")
  ]
```

Config files are loaded as standalone modules with their own directory on `sys.path`, so a
sibling is imported by plain name — `import res100_all_cn2`, not `from . import res100_all_cn2`.
That keeps a config runnable directly (`python configs/data/res100_all_cn2.py`) and keeps the
loader free of package machinery.

Every file here is exercised by `tests/test_shipped_configs.py`, which globs this directory and
parameterises over what it finds — so a new config is covered the moment it is added.

Values can be overridden on the command line, typed against the dataclass field:

```bash
csc-train --config configs/experiments/cnn_baseline.py --cfg.optim.schedule.peak=3e-4
```
