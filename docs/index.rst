flex-pse
========

flex-pse is an open-source Pyomo/IDAES platform. Use it to design and
schedule flexible industrial energy operations.

.. code-block:: bash

   pip install "flex-pse[solvers]"

See :doc:`getting_started/installation` for the IPOPT solver setup.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Get started
      :link: getting_started/ten_minutes
      :link-type: doc

      Build a facility with a tank, a treatment plant and a battery, and
      schedule it against a time-of-use tariff, in ten minutes.

   .. grid-item-card:: How-to guides
      :link: how_to/build_a_plant
      :link-type: doc

      Build a plant, parameterize it from data, fit a surrogate, round-trip a
      model and run a design study.

   .. grid-item-card:: Concepts
      :link: explanation/time_and_dynamics
      :link-type: doc

      How time, blocks, resources, relaxations and solve strategies work, and
      how costs are reported.

   .. grid-item-card:: Unit models
      :link: reference/flexops/unit_models/index
      :link-type: doc

      Every unit model in one table: pumps, tanks, batteries, boilers,
      electrolyzers, servers and more.

   .. grid-item-card:: API reference
      :link: reference/flexops/index
      :link-type: doc

      Classes and functions in flexcore, flexops, flexparameterize and
      flexdesign.

   .. grid-item-card:: Examples
      :link: examples/index
      :link-type: doc

      Runnable flowsheets for desalination and pump scheduling, with
      pre-solved results.

Packages
--------

.. list-table::
   :widths: 25 75

   * - :doc:`flexcore <reference/flexcore/index>`
     - Configuration, schemas, solvers and logging.
   * - :doc:`flexops <reference/flexops/index>`
     - Unit models and plant composition.
   * - :doc:`flexparameterize <reference/flexparameterize/index>`
     - Fitting unit parameters and surrogates from data.
   * - :doc:`flexdesign <reference/flexdesign/index>`
     - Design and sizing studies.

.. toctree::
   :hidden:
   :caption: Getting started

   getting_started/installation
   getting_started/ten_minutes

.. toctree::
   :hidden:
   :caption: How-to

   how_to/build_a_plant
   how_to/round_trip_a_model
   how_to/parameterize_from_data
   how_to/fit_a_surrogate_from_a_sweep
   how_to/run_a_design_study

.. toctree::
   :hidden:
   :caption: Concepts

   explanation/time_and_dynamics
   explanation/time_alignment
   explanation/model_and_block_structure
   explanation/resources
   explanation/energy_nomenclature
   explanation/config_schema
   explanation/pass_through_and_bypass
   explanation/relaxation_policies
   explanation/solve_strategies
   explanation/reformulation

.. toctree::
   :hidden:
   :caption: Costs

   explanation/reported_cost
   explanation/demand_response
   explanation/degradation
   explanation/design_annualization

.. toctree::
   :hidden:
   :caption: Unit model notes

   explanation/boiler
   explanation/electrolyzer_model
   explanation/datacenter_model
   explanation/aluminum_smelter_model

.. toctree::
   :hidden:
   :caption: Examples

   examples/index

.. toctree::
   :hidden:
   :caption: Reference

   reference/flexcore/index
   reference/flexops/index
   reference/flexparameterize/index
   reference/flexdesign/index
   reference/glossary

.. toctree::
   :hidden:
   :caption: Release notes

   changelog
