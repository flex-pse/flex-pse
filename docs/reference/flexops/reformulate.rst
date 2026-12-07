flexops.reformulate
===================

The reformulator rewrites a clone of a model before it is solved and maps the
solution back. Only eligible constraints are changed; conservation laws are
protected. See :doc:`/explanation/reformulation` for how it decides. Every
name below is re-exported from ``flexops.reformulate`` itself.

Analysis
--------

.. currentmodule:: flexops.reformulate.analysis

.. autofunction:: analyze

.. autoclass:: Analysis
   :members:

.. autoclass:: ConstraintInfo
   :members:

.. autoclass:: TermKind
   :members:

Planning
--------

.. currentmodule:: flexops.reformulate.plan

.. autofunction:: plan

.. autofunction:: explain

.. autoclass:: Plan
   :members:

.. currentmodule:: flexops.reformulate._base

.. autoclass:: Preset
   :members:

.. autoclass:: Exactness
   :members:

.. autoclass:: Action

Solving
-------

.. currentmodule:: flexops.reformulate.solve

.. autofunction:: solve

.. autofunction:: reformulate

.. autofunction:: verify

.. autoclass:: Reformulation
   :members:

.. autoclass:: ReformulationResult

.. autoclass:: Verification
   :members:

Steps
-----

.. currentmodule:: flexops.reformulate.transformations

.. autoclass:: EliminateDefinitionalProducts

.. autoclass:: RelaxEqualities

.. autofunction:: curvature

.. autoclass:: DiscretizeFactor

.. autoclass:: PiecewiseLinearize

.. autofunction:: steps

.. currentmodule:: flexops.reformulate._base

.. autoclass:: Transformation
