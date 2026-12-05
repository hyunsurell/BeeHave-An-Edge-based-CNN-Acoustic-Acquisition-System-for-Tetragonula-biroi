# Final Raspberry Pi Deployment-Candidate Benchmark

**BeeHave acoustic classification system**  
**Verified run:** `20261008T151522Z`  
**Final decision:** retain **Keras 128×128 float32 TFLite/LiteRT-XNNPACK** for deployment.

## Scope

This is a practical comparison of complete independently tuned edge pipelines, not a framework-only
or resolution-only causal experiment. Both models were benchmarked in compiled edge formats on the
same Raspberry Pi using FP32, batch size 1, one CPU/thread, 50 warmups, 10 alternating fresh-process
rounds, and 200 fixed validation recordings per round. The locked test was not accessed during this
runtime benchmark.

## Raspberry Pi results

| Measurement | Keras TFLite | PyTorch ExecuTorch |
|---|---:|---:|
| Mean preprocessing | 18.027 ms | 14.490 ms |
| Mean inference | 19.389 ms | 16.293 ms |
| Mean end-to-end | 37.667 ms | 30.971 ms |
| Incremental runtime/model RSS | 15.00 MiB | 323.37 MiB |
| Peak process RSS | 137.59 MiB | 449.67 MiB |
| Runtime import | 14.59 ms | 13.60 s |
| Compiled artifact | 333.59 KiB | 134.25 KiB |
| Parameters | 84,497 | 32,449 |

PyTorch was 17.78% faster end-to-end and its model file was
59.75% smaller. However, it required 21.56×
more incremental runtime/model RAM. The 6.70 ms speed difference is negligible within a 3,000 ms
window, while an additional 308.37 MiB directly reduces capacity for concurrent IoT services.

## Locked-test performance

| Metric | Keras 128×128 | PyTorch 128×94 |
|---|---:|---:|
| Accuracy | 99.6404% | 99.5506% |
| Balanced accuracy | 99.6619% | 99.5716% |
| Precision | 100.0000% | 99.9149% |
| Recall/sensitivity | 99.3238% | 99.2392% |
| Specificity | 100.0000% | 99.9040% |
| F1 | 99.6607% | 99.5759% |
| MCC | 0.992809 | 0.991005 |
| Errors | 8 | 10 |

The benchmark subset accuracy was 100% for both models, but this is only a controlled compatibility
check on validation data. It must not be reported as independent test or field accuracy.

## Verification

- All 20 fresh-process rounds passed.
- All 4,000 timed rows were retrieved.
- Desktop-to-Pi class agreement was 100% for both candidates.
- Maximum feature and probability differences stayed within the conversion limits.
- Every throttle record was `throttled=0x0`.
- Maximum sampled CPU temperature was 71.088 °C.
- `beehave-continuous.service` was restored to `active`; benchmark exit code was 0.

## Final recommendation

Keep the Keras 128×128 TFLite model as the operational Raspberry Pi model. Preserve native
PyTorch/ExecuTorch as an experimental alternative. Reconsider it only after implementing and fairly
benchmarking a minimal C++ runtime that materially reduces its measured memory footprint.

## Limitations

- The Pi runtime subset is validation data and contains only one bee source group.
- The two candidates differ in architecture, resolution, threshold, and parameter count.
- Python ExecuTorch memory includes its Python/PyTorch bridge.
- Field performance remains sensitive to microphone, placement, distance, noise, recording level,
  sampling characteristics, and natural versus speaker-replayed audio.

## Source files

- `E:\BeeHave\raspberry_pi_resolution_candidate_benchmark_20261008\retrieved_pi_results\20261008T151522Z\candidate_benchmark_summary.json`
- `E:\BeeHave\raspberry_pi_resolution_candidate_benchmark_20261008\retrieved_pi_results\20261008T151522Z\service_restoration_status.txt`
- `E:\BeeHave\raspberry_pi_resolution_candidate_benchmark_20261008\retrieved_pi_results\20261008T151522Z\raw_rounds`
- `E:\BeeHave\results\input_resolution_full_experiment_20261007\paired_resolution_comparison\resolution_metrics_comparison.csv`
