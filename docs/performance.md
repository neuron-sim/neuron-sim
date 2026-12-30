# Measured performance

These are the numbers of one measurement session on Trainium2, with how they were taken. Speed settings and how
to run the benchmark yourself: [speed settings and benchmarking](guide/speed.md).

## Session

- Hardware: one `trn2.48xlarge` (16 Trainium2 chips, 8 NeuronCores each, 192 vCPUs), AWS us-east-2, 2026-12-30.
- Software: neuron-sim 0.2.0 (commit `377fe0b7`) for the 16-chip table and the chip tests, and `1a7612ea`
  (2026-12-28) for the one-hour runs; the Neuron SDK of the instance's Deep Learning AMI.
- Settings: `ns.fused()`, `ns.matrix_engine_hessian()`, 50 steps per call, 8,192 environments per chip
  (`--nenv 8192`), `envs_per_partition` 1 or 2 (G).
- Timing: 10 s warm-up, then 30 s recorded; one benchmark process per chip, all 16 at the same time; the
  16-chip figure is the sum of the 16 processes.
- Check: for every scene, a separate simulation of 4 environments steps 50 steps next to MuJoCo 4.1.0 (float64,
  the same states and actions) and records the largest `qpos` and `qvel` difference. It is not the timed batch.
  The differences below are the same on every chip and with G = 1 or 2.

## Environment steps per second

| Scene | 16 chips, G = 1 | 16 chips, G = 2 | per chip, G = 2 | MuJoCo on the CPU, 192 threads | largest qpos / qvel difference |
|---|---:|---:|---:|---:|---|
| `humanoid_training` | 3,437,604 (15 chips, see below) | 5,690,759 | 355,672 | 1,569,636 | 6.5e-06 / 4.4e-04 |
| `humanoid_native` | 4,587,295 | 7,873,014 | 492,063 | 1,834,169 | 2.7e-04 / 1.8e-02 |
| `quadruped` | 5,604,073 | 8,759,720 | 547,482 | 2,745,803 | 4.7e-05 / 2.2e-03 |
| `arm` | 2,221,978 | 3,458,783 | 216,174 | not measured | 7.2e-07 / 1.3e-04 |
| `boxstack` | 906,985 | 1,386,066 | 86,629 | not measured | 1.7e-07 / 7.0e-06 |

The CPU column is MuJoCo 4.1.0 on all 192 vCPUs of the same instance type, measured on 2026-12-26 with the
benchmark's `--device cpu` baseline at its best environment count; it was not re-measured on the day of the chip
numbers. On that baseline 16 chips run `humanoid_training` 3.6 times, `humanoid_native` 4.3 times and `quadruped`
3.2 times as fast.

One of the 160 benchmark processes failed to start: on one chip, `humanoid_training` with G = 1 could not open
its NeuronCores, which another process had released a moment before. That cell is the sum of 15 chips; the same
chip ran the other nine scene and G settings normally.

## One hour without a stop

Each scene stepped for 50 minutes on one chip with 16,384 environments (`1a7612ea`, 2026-12-28), while the other
chips ran tests. The rate held for the whole run, and the 50-step check against MuJoCo gave the same differences
as above.

| Scene | G = 1 | G = 2 |
|---|---:|---:|
| `humanoid_training` | 227,314 | 362,665 |
| `humanoid_native` | 291,269 | 500,118 |
| `quadruped` | 354,096 | 565,793 |
| `arm` | 141,134 | 221,837 |
| `boxstack` | 56,971 | 86,906 |

## Tests on the chip

The whole chip test suite ran on Trainium2 three times at `377fe0b7`, the 0.2.0 commit. All three runs gave
18,244 passed and none failed. Cases that belong to another level, such as compile-only or NumPy reference
cases, are skipped on the chip: 8,812 of them. Each release publishes its own results (see the
[release process](release-process.md)).
