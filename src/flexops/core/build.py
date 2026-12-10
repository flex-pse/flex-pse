"""build_model: construct a whole flex-pse model from one flat spec.

The config-driven entry point. A validated
:class:`~flexcore.config.spec.FlowsheetSpec` yields the whole model by running
the ordered stages in :mod:`flexops.core.stages`. A units-carrying quantity is
written as ``{"value": 15, "units": "min"}`` (or, for the time step, the string
``"15 min"``) and :func:`parse_quantity` turns it into a Pyomo expression.
"""

import pyomo.environ as pyo

from flexcore.config.io import load_spec
from flexops.core.stages import STAGES, BuildContext
from flexops.core.units import parse_quantity, parse_units

__all__ = ["build_model", "parse_quantity", "parse_units"]


def build_model(
    config, *, expand_arcs: bool = True, rtn: bool | None = None
) -> pyo.ConcreteModel:
    """Build the whole Pyomo model described by a flat spec.

    Args:
        config: Anything :func:`~flexcore.config.io.load_spec` accepts: a
            ``FlowsheetSpec``, a config folder, a ``.json`` or ``.zip`` path,
            or a mapping validated into one.
        expand_arcs: Whether to apply ``network.expand_arcs`` after the
            topology is built, so logic and extensions can use the expanded
            equalities.
        rtn: Whether to build a resource-task network: each task gets a port for
            every port of its units that reaches a resource
            (:func:`~flexops.core.resources.add_task_ports`), and the network is
            checked with :func:`~flexops.core.resources.validate_rtn`. ``None``
            (the default) takes the spec's ``rtn``.

    Returns:
        The constructed ``ConcreteModel``, carrying ``time_block``, the named
        property packages and costing blocks, the network, plant and unit
        tree, its logic and extensions, and the objective if the spec has one.

    Raises:
        FlexConfigError: If the config fails validation (the message names the
            offending field path) or does not fit the model it builds.
    """
    spec = load_spec(config)
    model = pyo.ConcreteModel(name=spec.name)
    ctx = BuildContext(
        base_dir=spec._base_dir,
        expand_arcs=expand_arcs,
        rtn=spec.rtn if rtn is None else rtn,
    )
    for stage in STAGES:
        stage(model, spec, ctx)
    model._flex_spec = spec  # the spec this model was built from
    return model
