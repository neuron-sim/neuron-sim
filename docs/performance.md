# Measured performance

These are the numbers of one measurement session on Trainium2, with how they were taken. Speed settings and how
to run the benchmark yourself: [speed settings and benchmarking](guide/speed.md).

## Session

- Hardware: one `trn2.48xlarge` (16 Trainium2 chips, 8 NeuronCores each, 192 vCPUs), AWS us-east-2, 2026-12-28.
- Software: neuron-sim main at commit `09e9ab27` (16 chips) and `1a7612ea` (one-hour runs); the Neuron SDK of
  the instance's Deep Learning AMI.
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
| `humanoid_training` | 3,470,502 | 5,666,397 | 354,150 | 1,569,636 | 6.5e-06 / 4.4e-04 |
| `humanoid_native` | 4,615,696 | 7,803,745 | 487,734 | 1,834,169 | 2.7e-04 / 1.8e-02 |
| `quadruped` | 5,594,071 | 8,810,671 | 550,667 | 2,745,803 | 4.7e-05 / 2.2e-03 |
| `arm` | 2,241,168 | 3,493,058 | 218,316 | not measured | 7.2e-07 / 1.3e-04 |
| `boxstack` | 907,558 | 1,383,765 | 86,485 | not measured | 1.7e-07 / 7.0e-06 |

The CPU column is MuJoCo 4.1.0 on all 192 vCPUs of the same instance type, measured on 2026-12-26 with the
benchmark's `--device cpu` baseline at its best environment count; it was not re-measured on the day of the chip
numbers. On that baseline 16 chips run `humanoid_training` 3.6 times, `humanoid_native` 4.3 times and `quadruped`
3.2 times as fast.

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

The whole chip test suite ran on Trainium2 in the same session. At `003c7f5c`, 17,129 tests passed and none
failed. At `252bc9ed` it ran twice, and both runs gave 16,689 passed, none failed. Cases that belong to another
level, such as compile-only or NumPy reference cases, are skipped on the chip: 8,591 and 8,312 of them. The
simulator tier passed in full at `1a7612ea`. Each release publishes its own results (see the
[release process](release-process.md)).
