# PDC Assignment 4 — Programming Using the Message-Passing Paradigm (23F-0628)

End-to-end implementation, verification, and parallel performance study for **PDC Assignment 4 (Chapter 6)**, covering MPI point-to-point communication (Question 1), MPI collective operations (Question 2), and an automated serial vs. multiprocessing parallel performance analyzer and visualization suite (Question 3).

## Assignment Overview

- **Question 1 — Ring Communication & Deadlock-Safe MPI (`src/mpi/q1*.c`):** Point-to-point message chain (`q1a_message_chain.c`), deadlock-safe parity-ordered blocking ring and non-blocking `MPI_Isend`/`MPI_Irecv`/`MPI_Waitall` ring (`q1b_ring_blocking.c`, `q1b_ring_nonblocking.c`), and bidirectional all-to-all exchange using ordered `MPI_Send`/`MPI_Recv` (`q1c_all_to_all.c`).
- **Question 2 — MPI Collective Operations (`src/mpi/q2*.c`):** Parallel array summation with `MPI_Scatter`, `MPI_Reduce`, and `MPI_Wtime()` (`q2a_array_sum.c`), distributed prime counter in `[a, b]` using packed `MPI_Bcast` and `MPI_Gather` (`q2b_prime_counter.c`), and `8x8` matrix-vector multiplication using `MPI_Bcast`, `MPI_Scatter`, and `MPI_Gather` (`q2c_matvec.c`).
- **Question 3 — Parallel Performance Analyzer (`src/main.py`, `src/workload.py`, `src/metrics.py`, `src/plot.py`):** Automated benchmark runner, performance metrics engine with empirical isoefficiency estimation, automated Matplotlib plot suite, and scalability analysis.

## Chosen Workload

- **Selected Option:** Option 3: Monte-Carlo estimation of π
- **Method:** Draws `n` uniform random points `(x, y)` in `[0, 1)^2` partitioned into fixed blocks of `BLOCK_SIZE = 125_000` samples and counts hits satisfying `x^2 + y^2 <= 1`, estimating π as `4 * hits / n`. Block `k` is seeded deterministically via `numpy.random.SeedSequence(230628, spawn_key=(k,))` so parallel execution reproduces exact serial hit counts (`785309` at `n = 1,000,000`; `7852367` at `n = 10,000,000`; `78542907` at `n = 100,000,000`). Single-threaded BLAS/OpenMP execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`) is enforced before importing NumPy.
- **Reason for Choice:** Quarter-circle Monte Carlo sampling is compute-dominated and free of inter-sample data dependencies, allowing clean isolation of Python `multiprocessing` runtime overheads (process `fork`, IPC, task pickling, scheduling, memory bandwidth contention, and SMT oversubscription) across process counts `p in {1, 2, 4, 8}` and problem sizes `n in {10^6, 10^7, 10^8}`.
- **Kernel Selection & Stated Limitation:** Three single-threaded pure-NumPy kernels were benchmarked at `n = 10,000,000` (5 runs, median, recorded in `docs/evidence/T03A/kernel_selection.txt`):
  - Candidate A (`PCG64`, `float64`, `count_nonzero`): median `0.135599s` (`err = 0.000053`)
  - **Candidate B (`SFC64`, `float32`, preallocated in-place buffers) — selected:** median **`0.047370s`** (`err = 0.000646`)
  - Candidate C (`SFC64`, `uint64` 31-bit coordinate split): median `0.085636s` (`err = 0.000464`)
  - **Stated Limitation:** `float32` coordinates provide 24-bit significand precision (~`1.19e-7` resolution) rather than 53-bit `float64`, and `SFC64` prioritizes generation speed over cryptographic properties. For `10^6`–`10^8` Monte Carlo samples (statistical standard error `>= 1e-4`), boundary rounding variance is tiny compared to sampling variance and identical across serial and parallel runs.

## Machine Specifications

Recorded automatically from the execution environment via `scripts/collect_specs.py` into `docs/evidence/environment.json`:

| Component | WSL2 Execution Environment | Windows Physical Host |
|---|---|---|
| Operating System | Ubuntu 24.04.5 LTS | Microsoft Windows 11 Pro (10.0.26300) |
| Kernel / Platform | `6.18.33.2-microsoft-standard-WSL2` (`x86_64`, `virtualization_wsl: true`) | — |
| CPU Model | `11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz` | `11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz` |
| Physical Cores | 2 | 2 |
| Logical Threads | 4 | 4 |
| Total RAM | 7.58 GiB (`8141778944` bytes) | 15.65 GiB (`16805142528` bytes) |
| Toolchain / Runtime | Python 3.12.3, NumPy 2.5.5, Matplotlib 3.11.2, `mpirun (Open MPI) 4.1.6`, start method `fork` | — |

## Installation

Install system build/MPI packages (Ubuntu 24.04 / WSL2) and create the pinned Python virtual environment:

```bash
sudo apt-get update
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev python3 python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pinned Python packages (`requirements.txt`): `numpy==2.5.5`, `matplotlib==3.11.2`, `pytest==9.2.0`, `reportlab==5.1.2`, `pypdf==7.2.0`.

## Quick Start (One-Command Pipeline)

After the one-time installation above (`pip install -r requirements.txt && python src/main.py` on a clean environment), run the entire Q3 pipeline end-to-end — serial/parallel Monte Carlo benchmark (`results/raw_timings.csv`), performance metrics + isoefficiency estimation (`results/metrics.csv`), terminal summary table, and all five figures (`figures/*.png`) — with one command from the repository root:

```bash
python src/main.py
```

For quick non-destructive experiments, custom flags (`--sizes`, `--procs`, `--runs`, `--output-dir`, `--figures-dir`) are supported; non-default configurations refuse to overwrite repository `results/` or `figures/`.

## MPI Programs (Questions 1 & 2)

Build all seven C11 MPI programs (`-std=c11 -Wall -Wextra -Wpedantic -Werror -O2` via `src/mpi/Makefile`) into `build/`:

```bash
make -C src/mpi all
```

Because WSL2 lacked terminal GUI screen capture, visual captures under `docs/screenshots/*_rendered.png` were rendered directly from captured execution logs per `TESTING_AND_EVALUATION.md` §7. On Open MPI with oversubscription (`2` physical cores), pass `--oversubscribe`.

| Program | Binary & Required Run Command(s) | Verified Output Summary | Screenshot |
|---|---|---|---|
| **1A** Message Chain | `mpirun --oversubscribe -np 4 build/q1a_message_chain` | `P0` sends `42` -> `P1` sends `84` -> `P2` sends `94` -> `P3` prints `final value = 94` | [q1a_p4_rendered.png](docs/screenshots/q1a_p4_rendered.png) |
| **1B (V1)** Blocking Ring | `mpirun --oversubscribe -np 4 build/q1b_ring_blocking`; `mpirun --oversubscribe -np 6 build/q1b_ring_blocking` | Parity-ordered sends/recvs; each rank sends `rank` to `(rank+1)%p` and receives `(rank-1+p)%p` without deadlock | [p4 blocking](docs/screenshots/q1b_p4_blocking_rendered.png), [p6 blocking](docs/screenshots/q1b_p6_blocking_rendered.png) |
| **1B (V2)** Non-Blocking Ring | `mpirun --oversubscribe -np 4 build/q1b_ring_nonblocking`; `mpirun --oversubscribe -np 6 build/q1b_ring_nonblocking` | `MPI_Irecv` + `MPI_Isend` + `MPI_Waitall`; identical output format to blocking version | [p4 nonblocking](docs/screenshots/q1b_p4_nonblocking_rendered.png), [p6 nonblocking](docs/screenshots/q1b_p6_nonblocking_rendered.png) |
| **1C** All-to-All Exchange | `mpirun --oversubscribe -np 3 build/q1c_all_to_all` | `Process 0: [0, 10, 20]`, `Process 1: [1, 11, 21]`, `Process 2: [2, 12, 22]` | [q1c_p3_rendered.png](docs/screenshots/q1c_p3_rendered.png) |
| **2A** Parallel Array Sum | `mpirun --oversubscribe -np 1 build/q2a_array_sum`; `mpirun --oversubscribe -np 2 build/q2a_array_sum`; `mpirun --oversubscribe -np 4 build/q2a_array_sum` | `Global sum: 500000500000`, `Expected sum: 500000500000`, `Verification: PASS`; `MPI_Wtime`: `0.002990s` (`p=1`), `0.001558s` (`p=2`), `0.001526s` (`p=4`) | [p1](docs/screenshots/q2a_p1_rendered.png), [p2](docs/screenshots/q2a_p2_rendered.png), [p4](docs/screenshots/q2a_p4_rendered.png) |
| **2B** Prime Counter | `mpirun --oversubscribe -np 4 build/q2b_prime_counter 2 100000` | Local counts `2762, 2371, 2260, 2199`; `Total primes between 2 and 100000: 9592` | [q2b_p4_rendered.png](docs/screenshots/q2b_p4_rendered.png) |
| **2C** Matrix-Vector Multiply | `mpirun --oversubscribe -np 2 build/q2c_matvec`; `mpirun --oversubscribe -np 4 build/q2c_matvec` | `y = [168, 204, 240, 276, 312, 348, 384, 420]`, `Verification: PASS` against serial `A*x` | [p2](docs/screenshots/q2c_p2_rendered.png), [p4](docs/screenshots/q2c_p4_rendered.png) |

## Benchmark Method

- **Repetitions & Aggregation:** Each configuration `(n, p)` is measured across `5` independent runs after one unrecorded warm-up (`n = 1,000,000` serial and `p = 2` parallel). Runs execute in interleaved order (`for run 1..5 -> for n -> pi_serial, then pi_parallel for p in 1, 2, 4, 8`) to distribute thermal or OS drift evenly across configurations, and `median` time (`statistics.median`) is reported per `(workload, n, p)` to reject single-run outliers.
- **Timed Region:** High-resolution wall-clock timing uses `time.perf_counter()`. Serial timing wraps `workload.serial_hits(n)`; parallel timing wraps the complete `multiprocessing` lifecycle from before `ctx.Pool(processes=p)` creation through `starmap`, `close()`, `join()`, and hit summation, with no console or file I/O inside the timed section.
- **Start Method & Seed:** Executed on Linux/WSL2 with explicit `multiprocessing.get_context("fork")` (`spawn` on non-Linux hosts). Block RNG seeds (`SeedSequence(230628, spawn_key=(k,))`) guarantee exact deterministic equality between serial and parallel hits (`pi_est` errors: `0.000357`, `0.000646`, `0.000124`).

## Results Table

Copied byte for byte from `docs/evidence/final_run.log`:

```text
=== PERFORMANCE METRICS ===
        n | p |  T_S (s) |  T_P (s) | Speedup | Efficiency | Cost (s) | Overhead (s) | Serial frac f
----------+---+----------+----------+---------+------------+----------+--------------+--------------
  1000000 | 1 | 0.005012 | 0.010905 |  0.4596 |     0.4596 | 0.010905 |     0.005893 |           N/A
  1000000 | 2 | 0.005012 | 0.010345 |  0.4845 |     0.2422 | 0.020690 |     0.015678 |        3.1281
  1000000 | 4 | 0.005012 | 0.014342 |  0.3495 |     0.0874 | 0.057368 |     0.052356 |        3.4820
  1000000 | 8 | 0.005012 | 0.024455 |  0.2049 |     0.0256 | 0.195640 |     0.190628 |        5.4335

 10000000 | 1 | 0.045624 | 0.049047 |  0.9302 |     0.9302 | 0.049047 |     0.003423 |           N/A
 10000000 | 2 | 0.045624 | 0.033576 |  1.3588 |     0.6794 | 0.067152 |     0.021528 |        0.4719
 10000000 | 4 | 0.045624 | 0.036251 |  1.2586 |     0.3146 | 0.145004 |     0.099380 |        0.7261
 10000000 | 8 | 0.045624 | 0.043855 |  1.0403 |     0.1300 | 0.350840 |     0.305216 |        0.9557

100000000 | 1 | 0.447997 | 0.475843 |  0.9415 |     0.9415 | 0.475843 |     0.027846 |           N/A
100000000 | 2 | 0.447997 | 0.339447 |  1.3198 |     0.6599 | 0.678894 |     0.230897 |        0.5154
100000000 | 4 | 0.447997 | 0.272340 |  1.6450 |     0.4112 | 1.089360 |     0.641363 |        0.4772
100000000 | 8 | 0.447997 | 0.261995 |  1.7099 |     0.2137 | 2.095960 |     1.647963 |        0.5255

Notes:
- Amdahl serial fraction f is undefined at p = 1 (shown as N/A).
- Unclamped rows with overhead/noise anomalies: (n=1000000, p=1: S < 1); (n=1000000, p=2: S < 1, f > 1);
  (n=1000000, p=4: S < 1, f > 1); (n=1000000, p=8: S < 1, f > 1); (n=10000000, p=1: S < 1); (n=100000000,
  p=1: S < 1). These arise when pool startup/IPC dominates small n, or from cache/OS jitter.

Bonus -- Isoefficiency estimate for E >= 0.60:
  p=1: n* = ~1,987,595 (interpolated)
  p=2: n* = ~6,581,821 (interpolated)
  p=4: n* = not attainable under fitted model
  p=8: n* = not attainable under fitted model
  Doubling growth n(2p)/n(p): 1->2: 3.31x, 2->4: n/a, 4->8: n/a
  Empirical estimate from 3 measured problem sizes on one machine.
=== END METRICS ===
```

## Figures

All plots were generated directly from `results/metrics.csv` by `src/plot.py`:

![Execution Time vs Number of Processes](figures/execution_time_vs_p.png)
![Speedup vs Number of Processes](figures/speedup_vs_p.png)
![Efficiency vs Number of Processes](figures/efficiency_vs_p.png)
![Total Overhead vs Number of Processes](figures/overhead_vs_p.png)
![Parallel Performance Dashboard](figures/dashboard.png)

## Analysis

The benchmark demonstrates how strong scaling, parallel efficiency, and overhead depend critically on problem granularity relative to fixed process-management costs and hardware core count. At the smallest size (`n = 1,000,000`), serial computation takes only `T_S = 0.005012 s`, so every parallel configuration suffers net slowdown (`S = 0.4596` at `p = 1`, peaking at `0.4845` at `p = 2`, then dropping to `0.3495` at `p = 4` and `0.2049` at `p = 8`). At `n = 10,000,000` (`T_S = 0.045624 s`), computation outweighs pool startup and speedup peaks at `p = 2` (`S = 1.3588`, `T_P = 0.033576 s`), before declining to `1.2586` (`p = 4`) and `1.0403` (`p = 8`). Only at `n = 100,000,000` (`T_S = 0.447997 s`) does speedup increase monotonically across `p`, reaching `1.3198` (`p = 2`), `1.6450` (`p = 4`), and `1.7099` (`p = 8`, `T_P = 0.261995 s`), still far below ideal linear scaling (`S = p`).

Efficiency decreases with `p` for every problem size—for `n = 100,000,000`, dropping from `0.9415` (`p = 1`) to `0.6599` (`p = 2`), `0.4112` (`p = 4`), and `0.2137` (`p = 8`)—while rising strongly with `n` for fixed `p` (`E` at `p = 4` increases from `0.0874` to `0.3146` to `0.4112`, and at `p = 8` from `0.0256` to `0.1300` to `0.2137`). A slight inversion between `n = 10,000,000` (`E = 0.6794`) and `n = 100,000,000` (`E = 0.6599`) at `p = 2` reflects measured run-to-run scheduling variance (spread `max/min = 2.080` at `n = 100,000,000, p = 2`). Because `BLOCK_SIZE = 125_000` divides each problem size into `8`, `80`, and `800` identical blocks evenly across `p in {1, 2, 4, 8}`, algorithmic load balance is exact (`0%` sample imbalance), isolating parallel losses strictly to runtime and hardware overhead.

Observed total overhead `T_o = p * T_P - T_S` rises sharply with `p`: from `0.005893 s` to `0.190628 s` (`n = 10^6`), `0.003423 s` to `0.305216 s` (`n = 10^7`), and `0.027846 s` to `1.647963 s` (`n = 10^8`). Overhead stems directly from creating `multiprocessing` `Pool` workers inside the timed section (`fork` on WSL2 Linux, copy-on-write page faults, worker Python state setup—visible at `p = 1` where `T_o` is already `0.003423 s`–`0.027846 s`), pickling `(n, start, stop)` task tuples over IPC pipes, `join()` barrier synchronization, shared memory-bus traffic across NumPy vector streams, and CPU contention above hardware concurrency. On this `2`-core / `4`-thread processor (`i3-1115G4`), `p = 4` forces processes onto shared Hyper-Threading pipelines and `p = 8` creates `2x` logical oversubscription and preemption. Transient Windows/WSL2 host background scheduling and turbo thermal throttling may also elevate `T_P` at higher concurrency, though neither was directly instrumented here (marked as hypotheses). Parallel cost `C = p * T_P` grows from `T_S = 0.447997 s` to `2.095960 s` (`4.68x` serial work at `n = 10^8, p = 8`), so execution ceases to be cost-optimal past `p = 2`.

The Karp-Flatt serial fraction `f = (1/S - 1/p)/(1 - 1/p)` cleanly diagnoses scalability limits. For `n = 10,000,000`, `f` rises steadily from `0.4719` (`p = 2`, implied parallel fraction `1 - f = 0.5281`) to `0.7261` (`p = 4`, `1 - f = 0.2739`) and `0.9557` (`p = 8`, `1 - f = 0.0443`). Because a true fixed serial code section would yield constant `f`, this growth demonstrates increasing runtime/contention overhead with `p`. At `n = 100,000,000`, `f` holds near `0.5` (`0.5154`, `0.4772`, `0.5255`; implied parallel fraction `0.4745`–`0.5228`), implying an effective Amdahl speedup ceiling `1/f` of `1.90`–`2.10` that closely matches the `2`-physical-core throughput limit and measured peak speedup `1.7099`. Empirically, maintaining `E >= 0.60` requires `n* ≈ 1,987,595` at `p = 1` and `n* ≈ 6,581,821` at `p = 2` (`3.31x` problem-size growth), while `p = 4` and `p = 8` are not attainable under the fitted three-point linear overhead model (`T_o` grows too rapidly across measured sizes). Conversely, Gustafson-style scaling of `n` by `100x` at fixed `p = 4` improves `S` from `0.3495` to `1.6450` (`E` from `0.0874` to `0.4112`), confirming that larger problem sizes amortize fixed pool costs even when strong scaling saturates.

## Repository Structure

```text
PDC-A4-23F-0628/
├── src/
│   ├── main.py                 # End-to-end benchmark -> metrics -> plots driver
│   ├── metrics.py              # Performance metrics engine and isoefficiency report
│   ├── plot.py                 # Automated Matplotlib figure & dashboard generator
│   ├── workload.py             # Serial and multiprocessing SFC64 Monte Carlo pi kernel
│   └── mpi/
│       ├── Makefile            # C11 strict build rules (-Wall -Wextra -Wpedantic -Werror)
│       ├── mpi_check.h         # MPI error-checking macro
│       ├── q1a_message_chain.c
│       ├── q1b_ring_blocking.c
│       ├── q1b_ring_nonblocking.c
│       ├── q1c_all_to_all.c
│       ├── q2a_array_sum.c
│       ├── q2b_prime_counter.c
│       └── q2c_matvec.c
├── results/
│   ├── raw_timings.csv         # 75 measured runs (pi_serial + pi_parallel)
│   └── metrics.csv             # 12 aggregated (n, p) performance metric rows
├── figures/                    # Generated PNG plots and 2x2 dashboard (5 PNGs)
├── tests/                      # pytest suite, PMPI shim, MPI helpers, docs checks
├── scripts/                    # Output capture, environment collector, git history check
├── docs/
│   ├── evidence/               # Environment JSON, task verification logs, final_run.log
│   └── screenshots/            # Rendered MPI program output images
├── README.md
├── requirements.txt
├── .gitignore
└── pytest.ini
```

## Testing

Run the full verification suite (including MPI compilation/execution/PMPI trace/deadlock checks, Q3 workload/metrics/plot unit and integration tests, and README verification checks):

```bash
python -m pytest -q -m "not final"
```

Run README verification tests only, or inspect Git commit history:

```bash
python -m pytest -q tests/test_readme.py
python scripts/check_history.py
```

## Limitations

- **Hardware Concurrency & Virtualization:** Benchmarks ran inside WSL2 (`Ubuntu 24.04.5 LTS`) on a `2`-core / `4`-thread laptop CPU (`i3-1115G4`); `p = 4` relies on SMT threads sharing execution pipelines, and `p = 8` oversubscribes logical threads `2x`. Multi-socket or higher-core clusters would exhibit higher physical speedup before saturation.
- **OS Jitter Under Virtualization:** `final_run.log` records `spread max/min > 1.5` warnings caused by Windows/WSL scheduling variance across repetitions; per T03A §7, an initial noisy run was archived in `docs/evidence/T03D/final_run_attempt1.log` and the single allowed clean rerun was kept in `docs/evidence/final_run.log` (using medians to mitigate outliers).
- **Rendered MPI Screenshots:** Because WSL2 ran headless without interactive X11/GUI window capture, MPI terminal screenshots in `docs/screenshots/` are high-DPI rendered captures of captured outputs labeled `RENDERED FROM CAPTURED OUTPUT — NOT A SCREEN CAPTURE` per project policy.
- **Session Timing Override:** All commits so far occurred within one extended session per explicit user instruction overriding session pauses; see `scripts/check_history.py` output.
