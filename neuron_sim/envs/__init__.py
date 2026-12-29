"""Batched environment interfaces built on Sim.

Three entry modules, each over one Sim with the environment axis first:

- ``gym_batch``: ``GymBatch``, reinforcement-learning ``reset``/``step`` with observation and action
  spaces, autoreset, seeded reset noise or a reset policy, decimation and the diverged and bad-control rows in
  ``info``. It accepts a model source, an ``ns.Scene`` or a Sim.
- ``joint_backend``: ``JointBackend``, joint snapshots and staged control batches.
- ``scene``: an older per-top-level-body view of one Sim. Its ``Scene`` and ``Entity`` are not ``ns.Scene``
  and ``ns.Entity``; to compose a scene from robot files and shapes and get entity handles, use
  ``ns.Scene`` and ``sim.entity(name)`` instead.

The other modules here are building blocks of these three.
"""
