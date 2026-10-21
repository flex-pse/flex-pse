"""Sphinx configuration for flex-pse."""

import sys
from importlib.metadata import version as _dist_version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

project = "flex-pse"
copyright = "2025, flex-pse contributors"
author = "flex-pse contributors"
release = _dist_version("flex-pse")
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "myst_parser",
    "flexdoc",
]

templates_path = ["_templates"]
autosummary_generate = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "pyomo": ("https://pyomo.readthedocs.io/en/stable/", None),
    "idaes": ("https://idaes-pse.readthedocs.io/en/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "pydantic": ("https://docs.pydantic.dev/latest/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

nitpicky = True
nitpick_ignore = [
    # Artifacts of the IDAES-generated ProcessBlock wrapper docstring.
    ("py:class", "function"),
    ("py:class", "class"),
    # Sphinx's default_role cross-reference resolves a bare exception name
    # (e.g. "FlexConfigError" in a Raises: block) against the current module,
    # not the class's own page, so it needs the fully-qualified name to
    # resolve -- most Raises: entries were written with the short name.
    ("py:exc", "FlexConfigError"),
    ("py:exc", "FlexSolverError"),
    # pydantic documents its validation error under pydantic_core, so the name
    # config-facing Raises: entries use has no intersphinx target.
    ("py:exc", "pydantic.ValidationError"),
    # pandas type hints (pd.DataFrame, etc.) resolve to internal pandas class
    # paths that are not present in the pandas intersphinx inventory.
    ("py:class", "pandas.core.frame.DataFrame"),
    ("py:class", "pandas.core.indexes.datetimes.DatetimeIndex"),
    ("py:class", "pandas.core.series.Series"),
    ("py:class", "pandas._libs.tslibs.timestamps.Timestamp"),
    ("py:class", "pandas._libs.tslibs.timedeltas.Timedelta"),
    # pydantic's NonNegativeFloat is Annotated[float, annotated_types.Ge(0)], and
    # Field(gt=..., min_length=...) adds Gt/MinLen; annotated_types has no target.
    ("py:class", "annotated_types.Ge"),
    ("py:class", "annotated_types.Gt"),
    ("py:class", "annotated_types.MinLen"),
    # Pyomo's TerminationCondition enum has no intersphinx target.
    ("py:class", "pyomo.opt.results.solver.TerminationCondition"),
    # A Field(pattern=...) renders its pydantic metadata, which has no target.
    ("py:class", "_PydanticGeneralMetadata"),
    ("py:class", "FieldInfo"),
    ("py:class", "NoneType"),
    # Strict/bounded Field metadata (strict=True, ge=, gt=, le=) on surrogate
    # config models renders by its bare annotated_types/pydantic class name.
    ("py:class", "Strict"),
    ("py:class", "Ge"),
    ("py:class", "Gt"),
    ("py:class", "Le"),
    # A recursive type alias (number or nested lists) is not a class target.
    ("py:class", "flexcore.config.schema.ParameterValue"),
]

# autodoc renders the subscripted generics in a pydantic model's constructor
# signature (e.g. ``dict[str, float]``) as a single xref target and splits it at
# the comma, producing an unresolvable ``dict[str`` fragment. The real types
# resolve fine; ignore only these signature-parsing fragments.
nitpick_ignore_regex = [
    ("py:class", r"dict\[.*"),
    # The same comma split of an Annotated[...] field type.
    ("py:obj", r"typing\.Annotated\[.*"),
    # pydantic Field constraints (ge=, gt=, min_length=) render as annotated_types
    # metadata classes, which have no intersphinx target.
    ("py:class", r"annotated_types\..*"),
    # Field(allow_inf_nan=False) renders as pydantic's AllowInfNan metadata
    # class (newer pydantic; older ones use a private class Sphinx skips),
    # which pydantic's docs don't publish as an intersphinx target.
    ("py:class", r"(pydantic\.(types|fields)\.)?AllowInfNan"),
    ("py:class", r"tuple\[.*"),
]   

html_theme = "furo"
html_static_path = ["_static"]
html_logo = "_static/logo/flex-pse-horizontal-light.png"


def _skip_deprecated_or_todo(app, what, name, obj, skip, options):
    """Drop members marked deprecated or TODO from the generated reference.

    A member is skipped when its docstring carries a Sphinx ``.. deprecated::``
    directive or begins with a ``TODO``/``DEPRECATED`` marker, so provisional
    or retired API never renders into the public docs. Returning ``None`` for
    everything else defers to autodoc's normal decision.
    """
    doc = (getattr(obj, "__doc__", None) or "").lstrip()
    if ".. deprecated::" in doc or doc.startswith(("TODO", "DEPRECATED")):
        return True
    return None


def setup(app):
    """Register the deprecated/TODO member filter."""
    app.connect("autodoc-skip-member", _skip_deprecated_or_todo)
