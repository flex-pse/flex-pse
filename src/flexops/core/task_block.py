"""Task: units grouped behind their resource connections, to treat and swap as one."""

from idaes.core import UnitModelBlockData, declare_process_block_class
from pyomo.common.config import ConfigValue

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

    The task names its units; they stay where they are, so their names don't
    change. Arcs between a task's own units are the task's, and may join the units
    directly. Every other arc of a resource-task network joins a task and a
    resource. A unit that is in no task is a task by itself.

    Built as a resource-task network (a spec's ``rtn``, or
    :func:`~flexops.core.resources.add_task_ports`), the task also gets a port for
    each of its units' ports that connects to a resource, named
    ``<unit>_<port>``: the resource connects to the task port, and the task port
    to the unit's port. The ports add only linear equalities, so the solved model
    is the same; they make each task's resource boundary explicit.

    Example:
        >>> p.treatment = fo.Task(units=[p.pump, p.tank])  # doctest: +SKIP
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
        """Record the task on each of its units.

        Raises:
            FlexConfigError: If the task isn't directly on a plant, lists something
                that isn't a unit (like a resource), a unit isn't on that plant,
                or a unit is already in another task.
        """
        super().build()
        parent = self.parent_block()
        if not isinstance(parent, PlantBlockData):
            raise FlexConfigError(
                f"Task {self.name!r} must be built directly on a PlantBlock.",
                field="parent",
                value=None if parent is None else parent.name,
            )
        self.units = list(self.config.units)
        self.port_units = {}  # task port name -> the unit port it reaches
        for unit in self.units:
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
            other = getattr(unit, "_flex_task", None)
            if other is not None and other is not self:
                raise FlexConfigError(
                    f"{unit.name!r} is already in the task {other.name!r}.",
                    field="units",
                    value=unit.name,
                )
            join(unit, self)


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
        The :class:`Task` that names the unit, or ``block`` itself if there is
        none.
    """
    candidate = block
    while candidate is not None:
        task = getattr(candidate, "_flex_task", None)
        if task is not None:
            return task
        candidate = candidate.parent_block()
    return block
