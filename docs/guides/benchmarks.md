<span class="argos-kicker">USER GUIDE <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">PERFORMANCE &amp; MEMORY</span></span>

# Benchmarks & Performance Architecture

ARGOS is designed to support long-duration, multi-rate 6-DOF spacecraft simulations and Monte Carlo studies without exhausting memory or suffering from pure-Python integration bottlenecks. This page summarizes the key quantitative benchmarks behind two core architectural choices:

1. **Chunked NPZ `SimulationHistory` memory architecture** vs. monolithic in-memory history storage.
2. **Native adaptive RK45 solver** vs. `scipy.integrate.solve_ivp` (`RK45`) and per-module runtime profiling, which motivated the **C++17 (`argos._cpp`)** acceleration layer.

---

## 1. Memory Architecture: Monolithic vs. Chunked NPZ History

Early versions of ARGOS accumulated all spacecraft telemetry arrays in RAM for the full duration of a simulation (**OLD**). The current architecture (**NEW**) buffers fixed-size chunks in memory, periodically flushes compressed `.npz` chunks to disk, and merges or streams them on finalization.

### SFM Mission Benchmark (3-Run Average)

| Metric | Monolithic (OLD) | Chunked NPZ (NEW) | Reduction | Improvement Factor |
| :--- | ---: | ---: | ---: | ---: |
| **Wall-Clock Execution Time** | 141.62 s | **58.20 s** | 58.90% | **2.43× faster** |
| **CPU Time** | 144.62 s | **59.51 s** | 58.85% | **2.43× less CPU** |
| **Initial RAM (Baseline)** | 111.01 MB | 110.95 MB | N/A | Identical baseline |
| **Peak RAM** | 978.60 MB | **128.78 MB** | 86.84% | **7.60× less peak RAM** |
| **Final RAM (Post-Run)** | 566.87 MB | **121.63 MB** | 78.54% | **4.66× less retained RAM** |
| **Runtime RAM Growth** | +868 MB | **+18 MB** | 97.9% | **~48× lower growth** |
| **Run-to-Run Timing Spread** | 11.85 s (~8.36%) | **0.86 s (~1.47%)** | 92.8% | Much higher stability |

### Key Takeaways

- **Bounded memory footprint:** Peak RAM growth during a 150,000+ step simulation drops from **+868 MB** to **+18 MB**, enabling multi-day cislunar propagations and high-rate GNC loops on standard laptops.
- **Faster execution & lower GC overhead:** Avoiding repeated array reallocations and large in-memory copies cut both wall-clock and CPU time by **~59%** (**2.43× faster**), saving ~2.3 hours across a 100-run Monte Carlo campaign.
- **Deterministic timing:** Run-to-run variability dropped from **8.36%** to **1.47%**.

---

## 2. Solver Comparison: SciPy RK45 vs. Native Python RK45 vs. C++17 RK45

To eliminate per-step Python call overhead in short-horizon step-by-step propagation (where the ODE solver is invoked at every simulation tick `dt`), ARGOS provides three adaptive RK45 integrators:

- **`SCIPY_RK45`**: `scipy.integrate.solve_ivp(..., method="RK45")`
- **`NATIVE_RK45`**: built-in pure-Python Dormand-Prince RK45
- **`CPP_RK45`** *(default)*: built-in compiled C++17 Dormand-Prince RK45 (`argos._cpp`)

### Wall-Clock Comparison Across Benchmark Scenarios

All five scenarios below were executed back-to-back on the same `v0.1.0` runtime using [`scripts/benchmark_solvers.py`](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/scripts/benchmark_solvers.py) (`verbose=False`, `auto_save_csv=False`), varying only `integration_method`:

| Scenario | Simulated Time | Total Ticks | SciPy RK45 [s] | Native Py RK45 [s] | C++17 RK45 [s] | C++ vs SciPy | C++ vs Native Py |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Example 1** (Attitude GNC) | 300 s | 30,001 | 77.12 s | 52.12 s | **1.74 s** | **44.4×** | **30.0×** |
| **Example 2** (Multi-SC 2-Body) | 10,800 s | 3,240 | 4.60 s | 1.78 s | **0.30 s** | **15.4×** | **6.0×** |
| **Example 3** (CR3BP NRHO) | 5,707,062 s | 30,381 | 74.27 s | 25.03 s | **3.39 s** | **21.9×** | **7.4×** |
| **Example 4** (Mission Phases) | 900 s | 90,001 | 98.98 s | 67.24 s | **5.60 s** | **17.7×** | **12.0×** |
| **Example 5** (6-DOF Faults & Burn) | 360 s | 36,001 | 109.05 s | 55.46 s | **2.60 s** | **41.9×** | **21.3×** |

!!! tip "Reproduce Locally"
    Run the exact three-way benchmark on your own machine with:
    ```bash
    python scripts/benchmark_solvers.py
    ```

### Per-Module Runtime Breakdown (SFM 6-DOF Mission, Native Python RK45)

Profiling the full 152,979-tick SFM mission revealed where simulation time is spent:

| Subsystem | Calls | Total Time [s] | Avg [ms/call] | Share of Total |
| :--- | ---: | ---: | ---: | ---: |
| `translation_propagation` | 152,979 | 24.26 s | 0.159 ms | **46.33%** |
| `rotation_propagation` | 152,979 | 8.09 s | 0.053 ms | **15.44%** |
| `actuation` (RCS PWM bank) | 152,979 | 6.51 s | 0.043 ms | **12.43%** |
| `mission_manager` | 152,979 | 3.40 s | 0.022 ms | **6.50%** |
| `sensors` | 152,979 | 3.28 s | 0.021 ms | **6.27%** |
| `control` | 152,979 | 2.99 s | 0.020 ms | **5.70%** |
| `history_recording` | 152,979 | 1.47 s | 0.010 ms | **2.81%** |
| `guidance` | 152,979 | 1.06 s | 0.007 ms | **2.02%** |
| `navigation` | 152,979 | 0.21 s | 0.001 ms | **0.40%** |

---

## 3. Why C++17 Acceleration (`argos._cpp`) Matters

As shown in the module breakdown above, **over 80% of runtime** in pure-Python 6-DOF simulations was concentrated in four hot paths:

1. **Translational & rotational propagation** (~62% combined)
2. **RCS thruster bank PWM actuation & fault evaluation** (~12%)
3. **Mission manager transition evaluation** (~6.5%)
4. **Sensor error pipelines & built-in GNC laws** (~14% combined)

In `v0.1.0`, all four of these hot paths are accelerated transparently in compiled **C++17** via `argos._cpp` (`CPP_RK45`, `RCSThrusterBank`, `SensorBank`, `CppMissionManager`, and compiled built-in GNC laws), while preserving bit-compatible interfaces with pure-Python custom components.

For details on how to switch between Python and C++ backends or compile your own custom C++17 GNC plugins, see **[Using Python & C++](python_and_cpp.md)** and **[C++ GNC & Custom Algorithms](cpp_gnc.md)**.
