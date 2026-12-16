"""Old unit-model module paths and names still resolve, with a DeprecationWarning.

The re-exports are kept for one release after the domain regrouping; delete this
file together with ``flexops/unit_models/_moved.py`` and the old modules.
"""

import importlib
import sys

import pytest

import flexops
from flexops import unit_models
from flexops.core.emit import unit_model_class_name

#: Old module path -> the module it moved to.
MOVED = {
    "flexops.unit_models._boundary": "flexops.unit_models.base._boundary",
    "flexops.unit_models._multiport": "flexops.unit_models.base._multiport",
    "flexops.unit_models.constant_intensity": (
        "flexops.unit_models.base.constant_intensity"
    ),
    "flexops.unit_models.exchanger": "flexops.unit_models.base.exchanger",
    "flexops.unit_models.feed": "flexops.unit_models.base.feed",
    "flexops.unit_models.mixer": "flexops.unit_models.base.mixer",
    "flexops.unit_models.product": "flexops.unit_models.base.product",
    "flexops.unit_models.splitter": "flexops.unit_models.base.splitter",
    "flexops.unit_models.pump": "flexops.unit_models.general.pump",
    "flexops.unit_models.grid_connection": (
        "flexops.unit_models.general.utility_connection"
    ),
    "flexops.unit_models.storage.battery": "flexops.unit_models.general.battery",
    "flexops.unit_models.storage.tank": "flexops.unit_models.general.tank",
    "flexops.unit_models.electrolyzer": (
        "flexops.unit_models.watertreatment.electrolyzer"
    ),
    "flexops.unit_models.reverseosmosis": (
        "flexops.unit_models.watertreatment.reverseosmosis"
    ),
    "flexops.unit_models.wastewater.digestor": (
        "flexops.unit_models.watertreatment.digester"
    ),
}


def _fresh_import(path):
    """Import ``path`` (and its old parent package) as if for the first time."""
    for name in [n for n in sys.modules if n == path or path.startswith(n + ".")]:
        if name in MOVED or name.endswith((".storage", ".wastewater")):
            del sys.modules[name]
    return importlib.import_module(path)


@pytest.mark.unit
@pytest.mark.parametrize("old, new", sorted(MOVED.items()))
def test_old_module_path_reexports_new_module_with_warning(old, new):
    with pytest.warns(DeprecationWarning, match=new.replace(".", r"\.")):
        shim = _fresh_import(old)
    module = importlib.import_module(new)
    public = [n for n in vars(module) if not n.startswith("__")]
    assert public
    for name in public:
        assert getattr(shim, name) is getattr(module, name)


@pytest.mark.unit
@pytest.mark.parametrize(
    "old, names",
    [
        (
            "flexops.unit_models.storage",
            {"BatteryModel": "BatteryModel", "Tank": "Tank"},
        ),
        ("flexops.unit_models.wastewater", {"Digestor": "Digester"}),
    ],
)
def test_old_packages_export_their_units_with_warning(old, names):
    with pytest.warns(DeprecationWarning, match="next release"):
        package = _fresh_import(old)
    assert package.__all__ == list(names)
    for old_name, new_name in names.items():
        assert getattr(package, old_name) is getattr(unit_models, new_name)


@pytest.mark.unit
def test_old_digestor_module_keeps_old_class_names():
    with pytest.warns(DeprecationWarning):
        shim = _fresh_import("flexops.unit_models.wastewater.digestor")
    assert shim.Digestor is unit_models.Digester
    assert shim.DigestorData is shim.DigesterData


@pytest.mark.unit
def test_digestor_name_resolves_to_digester_with_warning():
    """A saved spec naming ``"Digestor"`` still builds, and emits ``"Digester"``."""
    with pytest.warns(DeprecationWarning, match="renamed Digester"):
        assert unit_models.Digestor is unit_models.Digester
    with pytest.warns(DeprecationWarning, match="renamed Digester"):
        assert flexops.Digestor is flexops.Digester
    assert "Digestor" not in unit_models.__all__
    assert unit_model_class_name(unit_models.Digester) == "Digester"


@pytest.mark.unit
def test_unknown_attribute_still_raises():
    with pytest.raises(AttributeError):
        unit_models.NotAUnit  # noqa: B018
    with pytest.raises(AttributeError):
        flexops.NotAUnit  # noqa: B018
