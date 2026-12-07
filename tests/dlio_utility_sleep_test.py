"""
   Copyright (c) 2025, UChicago Argonne, LLC
   All Rights Reserved

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""
import importlib.util
import sys
import types

import numpy as np
import pytest

_MISSING = object()


@pytest.fixture(scope="module")
def utility():
    module_names = (
        "dftracer",
        "dftracer.python",
        "mpi4py",
        "dlio_benchmark.utils.utility",
    )
    original_modules = {
        name: sys.modules.get(name, _MISSING) for name in module_names
    }
    utils_package = sys.modules.get("dlio_benchmark.utils")
    original_utility_attribute = (
        utils_package.__dict__.get("utility", _MISSING)
        if utils_package is not None else _MISSING
    )

    try:
        # The sampler itself only needs NumPy; keep this focused test runnable
        # without the optional tracing and MPI runtime dependencies.
        if importlib.util.find_spec("dftracer") is None:
            dftracer_module = types.ModuleType("dftracer")
            dftracer_python_module = types.ModuleType("dftracer.python")
            dftracer_python_module.dftracer = None
            dftracer_python_module.dft_fn = None
            dftracer_python_module.ai = None
            dftracer_python_module.DFTRACER_ENABLE = False
            dftracer_module.python = dftracer_python_module
            sys.modules["dftracer"] = dftracer_module
            sys.modules["dftracer.python"] = dftracer_python_module
        if importlib.util.find_spec("mpi4py") is None:
            sys.modules["mpi4py"] = types.ModuleType("mpi4py")

        yield importlib.import_module("dlio_benchmark.utils.utility")
    finally:
        utils_package = sys.modules.get("dlio_benchmark.utils")
        if utils_package is not None:
            if original_utility_attribute is _MISSING:
                utils_package.__dict__.pop("utility", None)
            else:
                utils_package.utility = original_utility_attribute
        for name, original_module in original_modules.items():
            if original_module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original_module


@pytest.fixture(autouse=True)
def disable_real_sleep(monkeypatch, utility):
    monkeypatch.setattr(utility, "base_sleep", lambda seconds: None)


def test_lognormal_uses_log_space_parameters_and_max_bound(monkeypatch, utility):
    def fake_lognormal(mean, sigma):
        assert mean == -2.0
        assert sigma == 0.4
        return 0.25

    monkeypatch.setattr(np.random, "lognormal", fake_lognormal)
    value = utility.sleep({
        "type": "lognormal", "mean": -2.0, "sigma": 0.4, "max_bound": 0.1
    })
    assert value == pytest.approx(0.1)


def test_weibull_uses_scale_multiplier(monkeypatch, utility):
    monkeypatch.setattr(np.random, "weibull", lambda shape: 0.5)
    value = utility.sleep({"type": "weibull", "shape": 1.7, "scale": 0.3})
    assert value == pytest.approx(0.15)


def test_gaussian_mixture_selects_normalized_component(monkeypatch, utility):
    def fake_choice(count, p):
        assert count == 2
        assert p == pytest.approx([0.2, 0.8])
        return 1

    monkeypatch.setattr(np.random, "choice", fake_choice)
    monkeypatch.setattr(np.random, "normal", lambda mean, stdev: 0.25)
    value = utility.sleep({
        "type": "mixture",
        "n_components": 2,
        "components": [
            {"weight": 1.0, "params": {"type": "normal", "mean": 0.001, "stdev": 0.0001}},
            {"weight": 4.0, "params": {"type": "normal", "mean": 0.004, "stdev": 0.0002}},
        ],
        "max_bound": 0.2,
    })
    assert value == pytest.approx(0.2)


def test_negative_normal_keeps_legacy_absolute_value_without_bound(monkeypatch, utility):
    monkeypatch.setattr(np.random, "normal", lambda mean, stdev: -0.25)
    value = utility.sleep({"type": "normal", "mean": 0.0, "stdev": 1.0})
    assert value == pytest.approx(0.25)


def test_invalid_max_bound_is_rejected(monkeypatch, utility):
    with pytest.raises(ValueError, match="max_bound"):
        utility.sleep({"mean": 0.1, "max_bound": -1.0})
