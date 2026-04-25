# H3-C Dynamic Shape Validation

## Scope boundary

H3-A prepared the dynamic artifacts.
H3-B enabled TensorRT runtime support for dynamic shape execution.
H3-C does not change runtime behavior.
It only consolidates validation into reproducible configs, comparison tooling, and documentation.

## Validation contract

The dynamic TensorRT profile remains:

- min: `320`
- opt: `640`
- max: `1280`

Batch size stays fixed at `1`.

This phase does not add batching, async execution, or INT8.

## Correctness baseline

The static 640 TensorRT engine remains the baseline reference.
The dynamic 640 correctness flow should stay close to the static 640 COCO correctness flow.

The correctness configuration is kept separate from benchmark configuration so validation remains reproducible and the mainline benchmark contract stays untouched.

## Benchmark consolidation

The dynamic benchmark trend should follow the expected direction:

- 320 faster than 640
- 640 faster than 1280

The comparison script reads the benchmark JSON summaries directly and generates the Markdown report.
No plotted figures or extra dependencies are introduced.

## Phase boundary

H3-C is only result consolidation.
If a later phase needs runtime policy changes, those should be justified by this stage's validation data rather than by assumption.
