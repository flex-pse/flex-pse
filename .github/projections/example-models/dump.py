"""Print the structure of one flex-pse-examples model, built with this flex-pse.

Run by the `example-models` projection (projection.json beside this file) once
per example, after .github/projections/environment.json installs this flex-pse
and the pinned flex-pse-examples into .venv-projections. Usage:

    .venv-projections/bin/python .github/projections/example-models/dump.py \
        pump_scheduling

Builds the example's config.json with `build_model` (no solve) and prints one
line per Pyomo component: `<name>  <type>  [<size>]`, sorted by name, so the
Projections text diff shows which variables, constraints, ports, arcs and
blocks a PR adds, removes or resizes. Python warnings raised while building
(e.g. a spec migration) are printed first. A build error is printed instead of
the components and still exits 0, so the diff shows it rather than the
projection failing.
"""

import sys
import warnings

import pyomo.environ as pyo
from flex_pse_examples import example_dir
from pyomo.network import Arc, Port

from flexops.core.build import build_model

TYPES = (
    pyo.Block,
    pyo.Var,
    pyo.Constraint,
    pyo.Expression,
    pyo.Param,
    pyo.Objective,
    Port,
    Arc,
)


def main(name: str) -> None:
    folder = example_dir(name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = build_model(folder / "config.json")
        except Exception as exc:  # noqa: BLE001 -- any build error is the output
            model, error = None, f"{type(exc).__name__}: {exc}"

    def clean(text) -> str:
        """Drop the install path, which differs between runs, from a message."""
        return str(text).replace(str(folder), f"<{name}>")

    messages = {f"{w.category.__name__}: {clean(w.message)}" for w in caught}
    for message in sorted(messages):
        print(f"warning  {message}")
    if model is None:
        print(f"build failed  {clean(error)}")
        return
    lines = [
        f"{c.name}  {c.ctype.__name__}  [{len(c) if c.is_indexed() else 1}]"
        for c in model.component_objects(TYPES, descend_into=True)
    ]
    print("\n".join(sorted(lines)))


if __name__ == "__main__":
    main(sys.argv[1])
