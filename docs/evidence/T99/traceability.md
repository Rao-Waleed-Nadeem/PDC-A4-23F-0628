# Requirement Traceability Verification (`T99`)

Verified on commit base `42d97859042089719b5286c17745036f51ed4890` (`98 passed` under `python -m pytest -q -m "not final"` both locally and in a fresh GitHub clone at `docs/evidence/T99/fresh_clone_verify.log`).

## Global (Q1 and Q2)

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-G-01 | T01A–T02C | `src/mpi/*.c` | `test_compile` and `test_source_rules` in `test_q1a..test_q2c.py` | PASS | `docs/evidence/T03D/regression.log`, `docs/evidence/T99/fresh_clone_verify.log` |
| R-G-02 | T00–T02C | `src/mpi/mpi_check.h`, `src/mpi/*.c` | `test_source_rules` in `test_q1a..test_q2c.py` | PASS | `docs/evidence/T01A..T02C/pytest_q*.log` |
| R-G-03 | T02A–T02C | `src/mpi/q2*.c` | `test_trace`, `test_source_rules` in `test_q2{a,b,c}.py` | PASS | `docs/evidence/T02{A,B,C}/pytest_q2*.log` |

## Q1A — Message Chain

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-1A-01 | T01A | `src/mpi/q1a_message_chain.c` | `tests/test_q1a.py::test_wrong_process_count` | PASS | `docs/evidence/T01A/pytest_q1a.log` |
| R-1A-02 | T01A | `src/mpi/q1a_message_chain.c` | `tests/test_q1a.py::test_trace_sequence` | PASS | `docs/evidence/T01A/pytest_q1a.log` |
| R-1A-03 | T01A | `src/mpi/q1a_message_chain.c` | `tests/test_q1a.py::test_trace_sequence` | PASS | `docs/evidence/T01A/pytest_q1a.log` |
| R-1A-04 | T01A | `src/mpi/q1a_message_chain.c` | `tests/test_q1a.py::test_output_np4` | PASS | `docs/evidence/T01A/q1a_p4.log`, `docs/screenshots/q1a_p4_rendered.png` |
| R-1A-05 | T01A | `src/mpi/q1a_message_chain.c` | `tests/test_q1a.py::test_no_deadlock_repeated`, `test_synchronous_mode` | PASS | `docs/evidence/T01A/pytest_q1a.log` |

## Q1B — Ring

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-1B-01 | T01B | `src/mpi/q1b_ring_blocking.c`, `src/mpi/q1b_ring_nonblocking.c` | `tests/test_q1b.py::test_ring_output[blocking,nonblocking]` | PASS | `docs/evidence/T01B/pytest_q1b.log` |
| R-1B-02 | T01B | `src/mpi/q1b_ring_blocking.c` | `tests/test_q1b.py::test_synchronous_mode[blocking]`, `test_trace[blocking]` | PASS | `docs/evidence/T01B/pytest_q1b.log` |
| R-1B-03 | T01B | `src/mpi/q1b_ring_nonblocking.c` | `tests/test_q1b.py::test_trace[nonblocking]`, `test_source_rules[nonblocking]` | PASS | `docs/evidence/T01B/pytest_q1b.log` |
| R-1B-04 | T01B | `src/mpi/q1b_ring_blocking.c`, `src/mpi/q1b_ring_nonblocking.c` | `tests/test_q1b.py::test_versions_identical` | PASS | `docs/evidence/T01B/pytest_q1b.log` |
| R-1B-05 | T01B | `docs/screenshots/q1b_p{4,6}_{blocking,nonblocking}_rendered.png` | `tests/test_q1b.py::test_ring_output`, T99 screenshot inspection | PASS (open item: `_rendered`) | `docs/evidence/T99/screenshots_check.log` |

## Q1C — All-to-All

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-1C-01 | T01C | `src/mpi/q1c_all_to_all.c` | `tests/test_q1c.py::test_trace` | PASS | `docs/evidence/T01C/pytest_q1c.log` |
| R-1C-02 | T01C | `src/mpi/q1c_all_to_all.c` | `tests/test_q1c.py::test_trace`, `test_formula` | PASS | `docs/evidence/T01C/pytest_q1c.log` |
| R-1C-03 | T01C | `src/mpi/q1c_all_to_all.c` | `tests/test_q1c.py::test_source_rules` | PASS | `docs/evidence/T01C/pytest_q1c.log` |
| R-1C-04 | T01C | `src/mpi/q1c_all_to_all.c` | `tests/test_q1c.py::test_synchronous_mode`, `test_source_rules` | PASS | `docs/evidence/T01C/pytest_q1c.log` |
| R-1C-05 | T01C | `src/mpi/q1c_all_to_all.c` | `tests/test_q1c.py::test_p3_exact` | PASS | `docs/evidence/T01C/q1c_p3.log` |
| R-1C-06 | T01C | `src/mpi/q1c_all_to_all.c` | `tests/test_q1c.py::test_p3_exact`, T99 screenshot inspection | PASS (open item: `_rendered`) | `docs/screenshots/q1c_p3_rendered.png` |

## Q2A — Array Sum

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-2A-01 | T02A | `src/mpi/q2a_array_sum.c` | `tests/test_q2a.py::test_oracle` | PASS | `docs/evidence/T02A/pytest_q2a.log` |
| R-2A-02 | T02A | `src/mpi/q2a_array_sum.c` | `tests/test_q2a.py::test_trace`, `test_indivisible_p` | PASS | `docs/evidence/T02A/pytest_q2a.log` |
| R-2A-03 | T02A | `src/mpi/q2a_array_sum.c` | `tests/test_q2a.py::test_trace`, `test_required_p` | PASS | `docs/evidence/T02A/pytest_q2a.log` |
| R-2A-04 | T02A | `src/mpi/q2a_array_sum.c` | `tests/test_q2a.py::test_required_p`, `test_fail_path` | PASS | `docs/evidence/T02A/pytest_q2a.log` |
| R-2A-05 | T02A | `src/mpi/q2a_array_sum.c` | `tests/test_q2a.py::test_required_p`, `test_source_rules` | PASS | `docs/evidence/T02A/q2a_p{1,2,4}.log` |
| R-2A-06 | T02A | `docs/screenshots/q2a_p{1,2,4}_rendered.png` | `tests/test_q2a.py::test_required_p`, T99 screenshot inspection | PASS (open item: `_rendered`) | `docs/evidence/T99/screenshots_check.log` |

## Q2B — Primes

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-2B-01 | T02B | `src/mpi/q2b_prime_counter.c` | `tests/test_q2b.py::test_bad_arguments` | PASS | `docs/evidence/T02B/pytest_q2b.log` |
| R-2B-02 | T02B | `src/mpi/q2b_prime_counter.c` | `tests/test_q2b.py::test_trace`, `test_source_rules` | PASS | `docs/evidence/T02B/pytest_q2b.log` |
| R-2B-03 | T02B | `src/mpi/q2b_prime_counter.c` | `tests/test_q2b.py::test_coverage`, `test_reference_table` | PASS | `docs/evidence/T02B/pytest_q2b.log` |
| R-2B-04 | T02B | `src/mpi/q2b_prime_counter.c` | `tests/test_q2b.py::test_oracle_sieve` | PASS | `docs/evidence/T02B/pytest_q2b.log` |
| R-2B-05 | T02B | `src/mpi/q2b_prime_counter.c` | `tests/test_q2b.py::test_trace`, `test_reference_table` | PASS | `docs/evidence/T02B/pytest_q2b.log` |
| R-2B-06 | T02B | `src/mpi/q2b_prime_counter.c` | `tests/test_q2b.py::test_reference_table` | PASS | `docs/evidence/T02B/q2b_p4.log`, `docs/screenshots/q2b_p4_rendered.png` |

## Q2C — Matrix-Vector

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-2C-01 | T02C | `src/mpi/q2c_matvec.c` | `tests/test_q2c.py::test_all_eight_independent` | PASS | `docs/evidence/T02C/pytest_q2c.log` |
| R-2C-02 | T02C | `src/mpi/q2c_matvec.c` | `tests/test_q2c.py::test_trace` | PASS | `docs/evidence/T02C/pytest_q2c.log` |
| R-2C-03 | T02C | `src/mpi/q2c_matvec.c` | `tests/test_q2c.py::test_all_eight_independent` | PASS | `docs/evidence/T02C/pytest_q2c.log` |
| R-2C-04 | T02C | `src/mpi/q2c_matvec.c` | `tests/test_q2c.py::test_trace`, `test_required_p` | PASS | `docs/evidence/T02C/q2c_p{2,4}.log` |
| R-2C-05 | T02C | `src/mpi/q2c_matvec.c` | `tests/test_q2c.py::test_required_p`, T99 screenshot inspection | PASS (open item: `_rendered`) | `docs/screenshots/q2c_p{2,4}_rendered.png` |

## Q3A — Benchmark

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-3A-01 | T03A | `src/workload.py` | `tests/test_workload.py::test_pi_accuracy` | PASS | `docs/evidence/T03A/pytest_t03a.log`, `docs/evidence/final_run.log` |
| R-3A-02 | T03A | `src/workload.py` | `tests/test_workload.py::test_kernel_against_reference` | PASS | `docs/evidence/T03A/kernel_selection.txt` |
| R-3A-03 | T03A | `src/workload.py` | `tests/test_workload.py::test_parallel_equals_serial` | PASS | `docs/evidence/T03A/pytest_t03a.log` |
| R-3A-04 | T03A | `src/main.py` | `tests/test_benchmark.py::test_committed_csv` | PASS | `docs/evidence/final_run.log`, `results/raw_timings.csv` |
| R-3A-05 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_median` | PASS | `docs/evidence/T03B/pytest_t03b.log` |
| R-3A-06 | T03A | `results/raw_timings.csv` | `tests/test_benchmark.py::test_committed_csv` | PASS | `results/raw_timings.csv` (75 rows) |
| R-3A-07 | T03A–T03D | `src/main.py` | `tests/test_benchmark.py::test_cli_quick_run`, T99 clean-clone `python src/main.py` | PASS | `docs/evidence/T99/fresh_clone_verify.log` |

## Q3B — Metrics

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-3B-01 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_integration` | PASS | `docs/evidence/T03B/pytest_t03b.log` |
| R-3B-02 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_formulas_known` | PASS | `docs/evidence/T03B/pytest_t03b.log` |
| R-3B-03 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_formulas_known` | PASS | `docs/evidence/T03B/pytest_t03b.log` |
| R-3B-04 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_formulas_known` | PASS | `docs/evidence/T03B/pytest_t03b.log` |
| R-3B-05 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_formulas_known` | PASS | `docs/evidence/T03B/pytest_t03b.log` |
| R-3B-06 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_formulas_known`, `test_p1` | PASS | `docs/evidence/T03B/pytest_t03b.log` |
| R-3B-07 | T03B | `results/metrics.csv` | `tests/test_metrics.py::test_committed_metrics` | PASS | `results/metrics.csv` (12 rows) |
| R-3B-08 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_table_format` | PASS | `docs/evidence/final_run.log` |
| R-3B-09 | T03B | `src/metrics.py` | `tests/test_metrics.py::test_model_estimate`, `test_interpolation` | PASS | `docs/evidence/final_run.log` |

## Q3C — Plots

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-3C-01 | T03C | `src/plot.py` | `tests/test_plot.py::test_line_data` | PASS | `figures/execution_time_vs_p.png` |
| R-3C-02 | T03C | `src/plot.py` | `tests/test_plot.py::test_ideal_line` | PASS | `figures/speedup_vs_p.png` |
| R-3C-03 | T03C | `src/plot.py` | `tests/test_plot.py::test_line_data` | PASS | `figures/efficiency_vs_p.png` |
| R-3C-04 | T03C | `src/plot.py` | `tests/test_plot.py::test_line_data` | PASS | `figures/overhead_vs_p.png` |
| R-3C-05 | T03C | `src/plot.py` | `tests/test_plot.py::test_dashboard` | PASS | `figures/dashboard.png` |
| R-3C-06 | T03C | `src/plot.py` | `tests/test_plot.py::test_five_files`, `test_titles_labels_legends` | PASS | `docs/evidence/T03C/pytest_t03c.log` |
| R-3C-07 | T03C | `src/plot.py`, `src/main.py` | `tests/test_plot.py::test_regeneration`, `test_pipeline_quick` | PASS | `docs/evidence/T03C/pytest_t03c.log`, `docs/evidence/final_run.log` |

## Q3D — Repository, README, History, Deliverables

| Req | Task | Source | Automated test / check verified | Status | Evidence |
|---|---|---|---|---|---|
| R-3D-01 | T00, T03D | repository | `tests/test_readme.py::test_required_layout`, `ls-remote` | PASS | `docs/evidence/T03D/ls_remote.log`, `docs/evidence/T03D/pytest_t03d.log` |
| R-3D-02 | T03D | `README.md` | `tests/test_readme.py::test_sections` | PASS | `docs/evidence/T03D/pytest_t03d.log` |
| R-3D-03 | T03D | `README.md` | `tests/test_readme.py::test_specs_match` | PASS | `docs/evidence/T03D/pytest_t03d.log`, `docs/evidence/environment.json` |
| R-3D-04 | T03D | `README.md` | `tests/test_readme.py::test_sections`, T99 clean clone + fresh venv | PASS | `docs/evidence/T99/fresh_clone_verify.log`, `docs/evidence/T03D/venv_install.log` |
| R-3D-05 | T03D | `README.md` | `tests/test_readme.py::test_results_table_verbatim`, `test_table_matches_csv` | PASS | `docs/evidence/T03D/pytest_t03d.log` |
| R-3D-06 | T03D | `README.md` | `tests/test_readme.py::test_figures_embedded` | PASS | `docs/evidence/T03D/pytest_t03d.log` |
| R-3D-07 | T03D | `README.md` | `tests/test_readme.py::test_analysis_length`, `test_analysis_terms` | PASS | `docs/evidence/T03D/analysis_verification.log` (674 words) |
| R-3D-08 | all, T99 | Git history | `tests/test_submission.py::test_history_final` (`check_history.py --final`) | BLOCKED (1 session < 3; commit count >= 10 and span > 1h pass) | `docs/evidence/T99/screenshots_check.log`, `scripts/check_history.py` |
| R-D-01 | T99 | `scripts/build_submission.py` | `tests/test_submission.py::test_pdf_link_first`, `test_pdf_images` | Built & verified in Step 6/7 | `<workspace>/submission/PDC-A4-23F-0628_Submission.pdf` |
| R-D-02 | T99 | `scripts/build_submission.py` | `tests/test_submission.py::test_zip_name_and_git`, `test_zip_integrity`, `test_zip_clean` | Built & verified in Step 6/7 | `<workspace>/submission/PDCA4-23F-0628.zip` |
| R-D-03 | Human | — | Post repository link, PDF, and ZIP on Google Classroom | HUMAN ACTION | — |
