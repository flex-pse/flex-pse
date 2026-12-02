"""Re-exports for unit-model modules that moved in the domain regrouping.

Each old module path (``flexops.unit_models.pump``,
``flexops.unit_models.storage.battery``, ...) is a thin module that calls
:func:`reexport` with its new home. Importing one emits a
``DeprecationWarning`` naming the new path and copies the new module's
namespace, so existing deep imports keep working for one release. The
re-exports are removed in the next release.
"""

import importlib
import warnings


def reexport(namespace: dict, new_path: str, **aliases: str) -> None:
    """Warn that a module moved and copy its new module's names into it.

    Args:
        namespace: The old module's ``globals()``.
        new_path: Dotted path of the module the old one moved to.
        **aliases: Old names to keep, mapped to the new name each refers to
            (``Digestor="Digester"``).
    """
    old_path = namespace["__name__"]
    warnings.warn(
        f"{old_path} moved to {new_path}; import from {new_path}, or from "
        f"flexops.unit_models. The old path will be removed in the next release.",
        DeprecationWarning,
        stacklevel=3,
    )
    module = importlib.import_module(new_path)
    namespace.update({k: v for k, v in vars(module).items() if not k.startswith("__")})
    for old, new in aliases.items():
        namespace[old] = getattr(module, new)
    if hasattr(module, "__all__"):
        namespace["__all__"] = [*module.__all__, *aliases]
