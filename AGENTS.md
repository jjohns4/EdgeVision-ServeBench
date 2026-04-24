# AGENTS.md

## Project Identity
Project name: **EdgeVision-SDK**
Goal: build a GitHub-grade C++ vision inference SDK centered on **C++17 + CMake + TensorRT + ONNX Runtime C++ API + OpenCV**.

This is a **developer-product-style SDK project**, not a notebook demo, not a Python-first repo, and not a research training repo.

---

## Frozen Scope
You must strictly obey the following frozen constraints.

### Environment
- OS: Ubuntu 22.04
- Hardware: NVIDIA GPU
- Main language: C++17
- Build system: CMake

### Core stack
- TensorRT = primary backend
- ONNX Runtime C++ API = comparison backend
- OpenCV = image/video I/O and visualization
- yaml-cpp = YAML config parsing
- Python = export/eval/helper scripts only, not the main SDK delivery form

### Model / dataset
- V1 only model: **YOLO11s**
- Official dataset for correctness / backend consistency / benchmark: **COCO val2017**
- Video input is only a demo/input scenario, not the official benchmark basis

### Main deliverables
- C++ SDK main library
- CLI example programs
- YAML configs
- benchmark / profiling tools
- README / architecture diagram / result tables

---

## Phase Boundaries

### Phase 1
Only do:
- project skeleton
- dependency integration
- directory structure
- config schema
- minimal public API
- synchronous single-image inference closed loop

Do NOT do:
- async pipeline implementation
- benchmark system
- large README narrative
- TensorRT final optimization work
- COCO full correctness report

### Phase 2
Only do:
- ONNX/TensorRT model path
- COCO correctness
- backend consistency
- evaluation helper chain

### Phase 3
Only do:
- video demo
- benchmark/profiling tools
- README/GitHub presentation materials

### Phase 4
Only after previous phases are stable:
- async-pipeline-ready hooks
- necessary extensibility points for V1.5

Do NOT prematurely implement a full async system.

---

## Architecture Principles
Design the system in a **stage-based, pipeline-friendly** way from the beginning, but keep execution simple in early stages.

Expected stage boundaries:
- source
- preprocess
- infer
- postprocess
- sink

However:
- In early stages these stages are synchronous and simple
- Do not force multithreading early
- Do not over-engineer for the future

Must preserve future evolution path:
- SyncRunner -> AsyncRunner
- unified packet/result structures
- internal profiling hooks
- clean insertion points for queueing later

---

## Must Ask Before Any of These
Stop and ask the user before doing any of the following:
- major directory restructuring
- public API changes
- core data structure changes
- adding third-party dependencies
- benchmark definition changes
- model export path changes
- changing sync/async runner milestone timing
- changing README narrative direction

If uncertain, do not assume. Stop and ask.

---

## Allowed Dependencies
Allowed project dependencies:
- OpenCV
- TensorRT
- ONNX Runtime C++ API
- yaml-cpp

Do NOT add:
- spdlog
- fmt
- cxxopts
- gtest
- pybind11
- plugin frameworks
- web frameworks
- tracking libraries
- ROS / ROS2
- service frameworks

---

## Repository Structure
Treat this structure as fixed unless the user explicitly approves a change.

- include/edgevision/
- src/core/
- src/preprocess/
- src/postprocess/
- src/runners/
- src/backends/onnxruntime/
- src/backends/tensorrt/
- apps/
- configs/
- tools/
- scripts/
- docs/
- artifacts/
- data/

---

## Coding Priorities
Always prioritize:
1. protecting the project mainline
2. the smallest correct closed loop
3. decisions that will not be overturned later
4. clean internal boundaries
5. explicit reasoning on why a change is safe for future phases

Do not chase feature completeness early.

---

## Public API Discipline
Keep public API thin and stable.
Do not leak TensorRT or ONNX Runtime implementation details into public headers.

Prefer stable public concepts such as:
- RuntimeConfig
- ModelConfig
- InputFrame
- Detection
- FrameResult
- Status
- SyncRunner

Async-related abstractions should be internal or reserved until the right phase.

---

## Codex Output Contract
For every non-trivial task, first state:
1. current phase goal
2. directories/files to change
3. why the change will not break later phases
4. whether user confirmation is required

Then provide code changes.

When generating code:
- keep changes minimal
- avoid speculative refactors
- do not expand scope
- do not rewrite unrelated files

---

## Step 0 Status
Step 0 is environment/repo/data/agent preparation only.
During Step 0:
- do not implement SDK logic
- do not implement inference backends
- do not create async structures
- do not write benchmark code

---

## Step 1 Entry Condition
Only begin Step 1 after all of these are ready:
- repo root initialized
- system deps installed
- TensorRT installed
- ONNX Runtime C++ package installed
- conda helper env created
- COCO val2017 downloaded
- AGENTS.md in place
- .gitignore in place