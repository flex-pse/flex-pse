flexops.core
============

.. currentmodule:: flexops.core.time_block

.. autosummary::
   :toctree: generated
   :nosignatures:

   TimeBlock
   TimeBlockData
   TimeWindow

OpsBlock
--------

.. currentmodule:: flexops.core.ops_block

The base class of every flex-pse unit model (see
:doc:`../../explanation/relaxation_policies` for the relaxation config slot).
flex-pse never deletes model components. A built model gets updated in place via
:meth:`OpsBlockData.update_parameters`.

.. autosummary::
   :toctree: generated
   :nosignatures:

   OpsBlock
   OpsBlockData
   RelaxationPolicy

A unit's own relationships are swapped in place from a
:class:`~flexops.surrogates.base.Surrogate` via :meth:`OpsBlockData.swap_relation`.
Its energy draw is just one example. Any relationship the unit declared
swappable with :meth:`OpsBlockData.register_relation` qualifies (an RO skid's
recovery, a tank's geometry mapping level to volume). Conservation constraints are
never registered, so
they can never be swapped. The predefined surrogate classes themselves,
which one a :class:`~flexcore.config.schema.SurrogateSpec` names and how each
validates and builds its own data, are documented on
:doc:`surrogates`.

Composition: PlantBlock and NetworkBlock
----------------------------------------

There are two levels of composition. A ``PlantBlock`` is a
collection of **unit** blocks (one facility, holding the arcs between its
units), and a ``NetworkBlock`` is a composition of **plant** blocks. Both are
thin ``dynamic=False`` flowsheets whose time domain is the ``TimeBlock``'s
ordered integer set (see :doc:`../../explanation/time_and_dynamics`). Their
aggregation ``Expression``\ s (``total_electrical_power``,
``total_thermal_power``, ``total_product``, ``total_fuel_usage``,
``total_feed``) are deferred, since units are normally added after the plant
exists. ``FlexCosting.cost_process()`` builds them for every plant and network
on the model.

.. currentmodule:: flexops.core.plant_block

.. autosummary::
   :toctree: generated
   :nosignatures:

   PlantBlock
   PlantBlockData

.. currentmodule:: flexops.core.network_block

.. autosummary::
   :toctree: generated
   :nosignatures:

   NetworkBlock
   NetworkBlockData

Connecting ports
----------------

.. currentmodule:: flexops.core.connect

``port.connect_to(other)``, or ``fo.connect(port, other)``, builds the ``Arc``
between two ports, or between a port and a resource. It puts the arc on the
closest block holding both ends and names it the way a spec names that
connection (see :doc:`../../how_to/build_a_plant`). Every port on a flex-pse unit,
resource, or task is a :class:`FlexPort`, which is where ``connect_to`` comes
from. Pyomo's own ``Port`` is left alone. Given a slice such as
``p.train[:].outlet``, or an ``index`` and a ``rule``, ``fo.connect`` builds one
indexed arc. The spec build, :func:`~flexops.core.resources.connect_utilities` and
:func:`~flexops.core.resources.add_task_ports` build their arcs through it.

.. autofunction:: connect

.. autoclass:: FlexPort
   :members: connect_to

.. autoclass:: FlexPortsMixin

.. autofunction:: as_flex_port

.. autofunction:: index_template

Config-driven build
-------------------

.. currentmodule:: flexops.core.build

``build_model`` is the single config driven entry point. One validated
:class:`~flexcore.config.spec.FlowsheetSpec` yields the whole Pyomo model. See
:doc:`../../how_to/build_a_plant` for the imperative and config driven paths
side by side.

.. autofunction:: build_model

.. autofunction:: parse_quantity

.. autofunction:: parse_units

Emitting a spec
---------------

.. currentmodule:: flexops.core.emit

``emit_model`` is ``build_model`` in reverse: it reads the flat spec a live
model was, or could have been, built from (see
:doc:`../../explanation/config_schema`).

.. autofunction:: emit_model

.. autofunction:: unit_model_class_name

.. currentmodule:: flexops.core.serialize

.. autofunction:: to_jsonable

.. autofunction:: units_to_str

.. currentmodule:: flexops.core.compare

.. autofunction:: model_differences

.. autofunction:: assert_models_equivalent

Extensions
----------

.. currentmodule:: flexops.core.extensions

An extension is a user function that adds constraints or an objective. Decorate
it with :func:`extension` (exported as ``flexops.extension``) and calling it
records an ``extension`` element, so ``emit_model`` writes it back. The spec only
names the function, so it builds only where the defining package is installed.

.. autofunction:: extension

.. autofunction:: resolve_extension

Build stages
------------

.. currentmodule:: flexops.core.stages

``build_model`` runs the stages in :data:`STAGES` in order. Costing is last
because ``cost_process()`` aggregates only the terms registered when it runs.
The logic stage builds its kinds in :data:`LOGIC_ORDER`, status first and
cross-unit logic last. :func:`apply_spec` applies the mutable spec elements
(surrogates, dispatches, fixes and unfixes) to a model that already exists.

.. autodata:: STAGES
   :no-value:

.. autodata:: LOGIC_ORDER
   :no-value:

.. autoclass:: BuildContext

.. autofunction:: apply_spec

.. autofunction:: elements_of

.. autofunction:: apply_relation_spec

Fixing variables
----------------

.. currentmodule:: flexops.core.fixing

The state stage applies ``fix``, ``unfix`` and ``dispatch`` elements as one
batch: it plans every point, checks conflicts, bounds and domain, and only then
changes the model (see :doc:`../../explanation/config_schema`).

.. autofunction:: apply_state

.. autoclass:: FixReport

.. autoclass:: FixViolation

.. autofunction:: element_points

.. autofunction:: variable_points

.. autofunction:: time_of

.. autofunction:: element_label

Registration
------------

.. currentmodule:: flexops.core.registration

This registry holds the records that FlexParameterize and the docs generator consume.

.. autosummary::
   :toctree: generated
   :nosignatures:

   IORegistry
   IOVariableRecord
   ParameterRecord
   PowerRecord
   RelationRecord
   BoundaryRecord
   BoundaryKind
   RelaxDirection
   CoefficientRegistry

.. autofunction:: iter_io_registry

.. autofunction:: iter_swapped_relations

A boundary flow is registered with
:meth:`~flexops.core.ops_block.OpsBlockData.register_boundary_flow`, and the
enclosing plant discovers it from this registry rather than by importing the
:class:`~flexops.unit_models.base.feed.Feed`/
:class:`~flexops.unit_models.base.product.Product` classes. ``flexops.unit_models``
imports ``flexops.core``, so the reverse would be circular.

Resources
---------

.. currentmodule:: flexops.core.resources

:class:`Resource` adds a resource node to a model: a property block, ``inlet`` and
``outlet`` ports (one ``connection`` port on a utility) that Arcs reach, and a strict balance (what enters equals what
leaves). A resource holds nothing: storage is a task. A stream resource, on a property package, carries material between
tasks. A utility resource, on a ``SimpleResource`` named ``electricity`` or
``natural_gas``, carries that utility: units reach it through their
``utility_<name>`` ports, and a ``GridConnection`` or ``GasConnection`` is the
boundary task that trades it with the outside.
A ``resource`` element builds one. The functions around it:

- :func:`stream_flow_rule` conserves flow over arcs on every unit and resource port
  and checks each resource when arcs are expanded.
- :func:`check_shared_ports` checks a port with several arcs carries a flow they share.
- :func:`verify_resources` checks resources on demand.
- :func:`connect_utilities` connects each unconnected utility port to its plant's
  resource.
- :func:`resource_graph` returns the tasks, resources and :class:`ResourceEdge`
  edges under a block.
- :func:`task_problems` says why a unit or ``Task`` isn't a task.
- :func:`validate_rtn` checks a model is a pure resource-task network.
- :func:`direct_arcs` finds the direct arcs between tasks, grouped by the units they
  join.
- :func:`group_tasks` puts each such group's units into one ``Task``. It is a helper;
  ``build_model`` does not call it.
- :func:`add_task_ports` gives each ``Task`` a port for every member-unit port that
  reaches a resource, and moves the resource arcs onto them.

See :doc:`/explanation/resources`.

.. autoclass:: Resource

.. autoclass:: ResourceData
   :members: build

.. autofunction:: stream_flow_rule

.. autofunction:: conserve_flow

.. autofunction:: sums_over_arcs

.. autofunction:: check_shared_ports

.. autofunction:: verify_resources

.. autofunction:: check_stream_arcs

.. autofunction:: check_draws_accounted

.. autofunction:: utility_resources

.. autofunction:: connect_utilities

.. autoclass:: ErrorType
   :members:

.. autofunction:: resource_graph

.. autoclass:: ResourceGraph
   :members: connections

.. autoclass:: GraphResource

.. autoclass:: ResourceEdge

.. autofunction:: task_problems

.. autofunction:: validate_rtn

.. autofunction:: direct_arcs

.. autofunction:: group_tasks

.. autofunction:: add_task_ports

.. autoclass:: ResourceKind
   :members:

Tasks
-----

.. currentmodule:: flexops.core.task_block

:class:`Task` is a unit-model block that names units of one plant that act and swap as
one task, and can carry task ports (see :func:`~flexops.core.resources.add_task_ports`);
the units keep their names, and :func:`task_of` returns a unit's task. See
:doc:`/explanation/resources`.

.. autoclass:: Task

.. autoclass:: TaskData
   :members: build

.. autofunction:: task_of

Constants
---------

.. automodule:: flexops.core.constants

Physical constants shared by unit models: ``KELVIN_OFFSET`` (K, a plain float),
``FARADAY`` (CODATA, C/mol), ``ELECTRONS_PER_ALUMINUM``, ``MOLAR_MASS_ALUMINUM`` and
``MOLAR_MASS_ALUMINA`` (g/mol).
