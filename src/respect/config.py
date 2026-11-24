"""YAML config loading and command-line overrides."""

import re

import yaml


# PyYAML's default float resolver requires a decimal point for scientific
# notation, so "1e-2" or "1e5" load as *strings* (only "1.0e-2" parses as
# float). This loader also matches dot-less forms like "1e-2", "1E5", "-3e+4".
class _SciFloatLoader(yaml.SafeLoader):
    pass


_SciFloatLoader.add_implicit_resolver(
    'tag:yaml.org,2002:float',
    re.compile(r'''^(?:
         [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
        |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
        |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$''', re.X),
    list('-+0123456789.'))


def load_config(path):
    """Load a YAML config file (with dot-less scientific notation as floats)."""
    with open(path, 'r') as f:
        return yaml.load(f, Loader=_SciFloatLoader)


def apply_overrides(cfg, overrides):
    """Apply command-line overrides to the config dict, in place.

    Overrides use dot notation: ``--section.key value``,
    e.g. ``--training.n_epochs 200 --optimizer.lr 0.0001``.
    """
    i = 0
    while i < len(overrides):
        key = overrides[i]
        if not key.startswith('--'):
            raise ValueError(f"Expected override key starting with '--', got: {key}")
        key = key[2:]

        if i + 1 >= len(overrides):
            raise ValueError(f"Override key '{key}' has no value")
        value = _cast_value(overrides[i + 1])

        keys = key.split('.')
        d = cfg
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value
        i += 2


def _cast_value(value):
    """Cast a command-line string to int, float, bool, or None when appropriate."""
    low = value.lower()
    if low == 'true':
        return True
    if low == 'false':
        return False
    if low == 'none':
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
