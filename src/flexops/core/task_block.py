"""Task: units grouped behind their resource connections, to treat and swap as one."""

from idaes.core import UnitModelBlockData, declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import Block

from flexcore.exceptions import FlexConfigError
from flexops.core.connect import FlexPortsMixin
from flexops.core.plant_block import PlantBlockData


def _plant_of(block):
    """Return the plant ``block`` sits in, or ``None``."""
    while block is not None and not isinstance(block, PlantBlockData):
        block = block.parent_block()
    return block


@declare_process_block_class("Task")
class TaskData(FlexPortsMixin, UnitModelBlockData):
    """A group of units that act as one task in a resource-task network.

    A task gets its units listed (``units=``), which stay where they are so their
    names don't change, or built on it (``p.task.pump = Pump(...)``), named
    ``plant.task.pump``; one task may use both. Arcs between a task's own units
    are the task's, and may join the units directly. Every other arc of a
    resource-task network joins a task and a resource. A unit that is in no task
    is a task by itself.

    With :func:`~flexops.core.resources.add_task_ports` (a spec task's ``ports``),
    the task also gets a port for each of its units' ports that connects to a
    resource, named ``<unit>_<port>``: the resource connects to the task port,
    and the task port to the unit's port. The ports add only linear equalities,
    so the solved model is the same; they make each task's resource boundary
    explicit.

    Example:
        >>> p.treatment = fo.Task(units=[p.pump, p.tank])  # doctest: +SKIP
        >>> p.drying = fo.Task()  # doctest: +SKIP
        >>> p.drying.pump = fo.Pump(property_package=m.properties)  # doctest: +SKIP
    """

    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.get("dynamic").set_default_value(False)
    CONFIG.get("has_holdup").set_default_value(False)
    CONFIG.declare(
        "units",
        ConfigValue(
            default=(),
            description="The units in the task: unit blocks on the task's plant, "
            "each in at most one task.",
        ),
    )

    def build(self) -> None:
        """Record the task on each unit it lists.

        Raises:
            FlexConfigError: If the task isn't directly on a plant, or a listed
                unit fails ``add_units``.
        """
        super().build()
        parent = self.parent_block()
        if not isinstance(parent, PlantBlockData):
            raise FlexConfigError(
                f"Task {self.name!r} must be built directly on a PlantBlock.",
                field="parent",
                value=None if parent is None else parent.name,
            )
        self.port_units = {}  # task port name -> the unit port it reaches
        self._listed = []
        self.add_units(self.config.units)

    @property
    def units(self) -> list:
        """The units listed on the task, then those built on it."""
        built = [
            block
            for block in self.component_data_objects(Block, descend_into=False)
            if getattr(block, "_io_registry", None) is not None
        ]
        return [*self._listed, *built]

    def add_units(self, units) -> None:
        """Add existing units to the task.

        Args:
            units: Unit blocks on the task's plant, each in at most one task.

        Raises:
            FlexConfigError: If something isn't a unit (like a resource), a unit
                isn't on the task's plant, or a unit is already in another task.
        """
        parent = self.parent_block()
        for unit in units:
            if getattr(unit, "_io_registry", None) is None:
                raise FlexConfigError(
                    f"Task {self.name!r} lists {unit.name!r}, which isn't a unit; "
                    "a task groups units, and a resource is never in one.",
                    field="units",
                    value=unit.name,
                )
            if _plant_of(unit) is not parent:
                raise FlexConfigError(
                    f"Task {self.name!r} is on {parent.name!r}, but its unit "
                    f"{unit.name!r} isn't.",
                    field="units",
                    value=unit.name,
                )
            other = task_of(unit)
            if isinstance(other, TaskData) and other is not self:
                raise FlexConfigError(
                    f"{unit.name!r} is already in the task {other.name!r}.",
                    field="units",
                    value=unit.name,
                )
            join(unit, self)
            self._listed.append(unit)


def join(unit, task) -> None:
    """Record that ``unit`` is in ``task``.

    A Pyomo block takes any block assigned to its attributes as a child, so the
    link is set past that.
    """
    object.__setattr__(unit, "_flex_task", task)


def task_of(block):
    """Return the task a block belongs to.

    Args:
        block: A unit or any block inside one.

    Returns:
        The :class:`Task` that lists or holds the unit, or ``block`` itself if
        there is none.
    """
    candidate = block
    while candidate is not None:
        task = getattr(candidate, "_flex_task", None)
        if task is not None:
            return task
        if isinstance(candidate, TaskData) and candidate is not block:
            return candidate
        candidate = candidate.parent_block()
    return block
