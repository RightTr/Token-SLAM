"""Load the YAML defaults and optional overrides for graph streaming."""
from pathlib import Path
from types import SimpleNamespace
from importlib.resources import files

import yaml

_DEFAULTS = Path(__file__).resolve().parent.parent / 'config' / 'base.yaml'
if not _DEFAULTS.is_file():
    _DEFAULTS = files('solv3r_config').joinpath('base.yaml')


def _read(path):
    with (Path(path) if isinstance(path, str) else path).open() as stream:
        data = yaml.safe_load(stream)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError('configuration section root must be a mapping')
    return data


def _merge(defaults, overrides, prefix=''):
    """Merge known YAML keys recursively, reporting misspelled options."""
    if not isinstance(overrides, dict):
        raise ValueError(f'configuration section {prefix or "root"} must be a mapping')
    for key, value in overrides.items():
        path = f'{prefix}.{key}' if prefix else key
        if key not in defaults:
            raise ValueError(f'unknown configuration option {path}')
        if isinstance(defaults[key], dict):
            _merge(defaults[key], value, path)
        else:
            defaults[key] = value
    return defaults


def _namespace(values):
    return SimpleNamespace(**{key: _namespace(value) if isinstance(value, dict) else value
                              for key, value in values.items()})


class Config:
    """Configuration with independent, mutable sections and attribute access."""
    def __init__(self, overrides=None):
        values = _merge(_read(_DEFAULTS), {} if overrides is None else overrides)
        self.__dict__.update(vars(_namespace(values)))

    def validate(self):
        s, g = self.solver, self.graph
        if self.keyframe.interval < 1 or self.keyframe.tracking_calls < 1:
            raise ValueError('keyframe interval and tracking calls must be positive')
        if not self.system.monocular or self.system.mode not in ('temporal', 'graph', 'uniform', 'graph-only'):
            raise ValueError('only monocular temporal, graph, uniform or graph-only mode is supported')
        if min(s.anchors, s.anchor_calls, s.calls, s.memory_stride, s.refresh.interval, self.mapping.depth_update_interval) < 1 or min(s.recent, s.memory) < 0:
            raise ValueError('invalid solver or mapping configuration')
        if g.temporal_radius < 0 or self.retrieval.top_k < 0 or self.retrieval.temporal_exclusion < 0 or s.max_scale_ratio <= 1:
            raise ValueError('invalid graph, retrieval or scale configuration')
        if not self.mapping.save_arrival_geometry:
            raise ValueError('arrival geometry is required for scale alignment and exports')
        if g.max_active < 1 or g.max_held < s.anchors or not g.keep_anchors:
            raise ValueError('graph must retain all anchors and at least one active frame')
        if not self.storage.preserve_hidden_states:
            raise ValueError('persistent hidden states are required')
        if self.system.mode == 'graph' and g.max_active < 2:
            raise ValueError('graph mode requires room for the previous and new frame')
        return self


def load_config(path=None):
    return Config(_read(path) if path else None).validate()
