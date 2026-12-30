# Conversion Log Template — Capstone

**Instructions.** Keep this log while you compile; it is the reproducibility record
for the ONNX → `.cvimodel` path. Replace `<...>`. Record failures and workarounds as
well as the final run. The reference values are from the verified Week 9 host run,
not a board measurement.

---

# Conversion Log: <project / model name>

**Date:** <YYYY-MM-DD> · **Owner:** <name> · **Toolchain:** TPU-MLIR <version> ·
**Container / environment:** <e.g. sophgo/tpuc_dev:v3.4> · **Host:** <machine/OS>

## 1. Source model

| Field | Value |
|---|---|
| Training framework | <PyTorch version / other> |
| Checkpoint | <file, sha256> |
| Architecture | <name, parameters, input/output> |
| Labels | <classes, order, count> |
| ONNX file | `models/model.onnx` — <bytes> B, sha256 <hash> |
| Opset / IR | <17 / <ir_version>> |
| Input | name `<input>`, shape `<1,C,H,W>`, dtype `<float32>` |
| Output | name `<logits>` (or `<…>`), shape `<1,N>`, dtype `<float32>` |
| Export settings | `torch.onnx.export(..., dynamo=False, opset_version=17)` after `.eval()`; batch 1 |
| Validation | `onnx.checker.check_model` <pass/fail>; PyTorch vs ONNX Runtime max abs diff <value> |
| Operators | <list or counts: Conv ×n, Relu ×n, …>; risky/unsupported ops: <…> |
| License | <model/weights license> |

## 2. Preprocessing contract

| Field | Value |
|---|---|
| Resize / crop | <interpolation, size, aspect handling> |
| Channel order / pixel format | <gray / RGB / BGR / YUV; planarity> |
| Normalization | <mean, std> on <0–1 or 0–255> pixels |
| TPU-MLIR form | `y = (x − mean) × scale`; mean <…>, scale <…> |
| Parity check | pipeline vs reference max abs diff <…> (≤1e-5); negative control <value, rejected> |
| Input quantization (if any) | <input tensor fmt, qscale, zero_point; how the board input is filled> |

## 3. Model transform (ONNX → MLIR)

```bash
model_transform.py --model_name <name> --model_def models/model.onnx \
  --input_shapes [[1,<C>,<H>,<W>]] --mean <...> --scale <...> \
  --pixel_format <gray|rgb> --test_input <image> --test_result <top.npz> \
  --mlir <name>.mlir
```

- Result: <PASS/FAIL; layers compared; min similarity; notes>
- Output MLIR: `<name>.mlir` — <bytes> B, sha256 <hash>
- Notes: <quantization semantics, warnings, unsupported ops listed by the tool>

## 4. Calibration

- Calibration record: `calibration-record.md` (count <n>, training split, seed
  <…>, class counts <…>).
- Command:

```bash
run_calibration.py <name>.mlir --dataset <calib_folder> --input_num <n> -o <name>_cali_table
```

- Output: `<name>_cali_table` — <bytes> B, sha256 <hash>.
- Notes: <issues, retries, parameter changes>.

## 5. Deploy / compile

```bash
model_deploy.py --mlir <name>.mlir --quantize INT8 \
  --calibration_table <name>_cali_table --processor cv181x \
  --test_input <name>_in_f32.npz --test_reference <name>_top.npz \
  --tolerance <0.85,0.45> --model models/model.cvimodel
```

| Field | Value |
|---|---|
| Quantization | <INT8 / BF16> |
| Processor | `cv181x` (SG2002/CV18xx path) |
| Tolerance | <cosine, euclidean> |
| Result | <PASS/FAIL per stage: import, calibrate, assign, codegen, model compare> |
| `.cvimodel` | `models/model.cvimodel` — **<bytes> B**, sha256 <hash> |
| BF16 comparison (optional) | <bytes, hash, simulator accuracy> |
| Build string | <model build string from tool output> |

## 6. Tensor information

<Paste the tool's tensor-info table or the relevant lines. The Week 9 TinyCNN
reference reported the input tensor as int8 `1×1×28×28` with qscale 0.022216 and the
final output as fp32 `logits_Gemm_f32` `1×10`.>

| Tensor | Name | Shape | Format | qscale | zero_point | Notes |
|---|---|---|---|---|---|---|
| Input | <…> | <…> | <int8/fp32/…> | <…> | <…> | <how to fill on board> |
| Output | <…> | <…> | <fp32> | <…> | <…> | <postprocess> |

## 7. Simulator check (host, not board)

| Model | Split / images | Correct | Accuracy | Delta vs FP32 |
|---|---|---:|---:|---:|
| FP32 baseline | <split, n> | <…> | <…%> | — |
| INT8 `.cvimodel` (TPU simulator) | <same, n> | <…> | <…%> | <±… pp> |

- Simulator is **not** on-board hardware; it does not give board latency, memory, or
  temperature.
- Label: `SIMULATOR (not board)`.

## 8. Problems and workarounds

| Attempt | Command / change | Result / error | Resolution |
|---|---|---|---|
| <#1> | <…> | <…> | <…> |
| <#2> | <…> | <…> | <…> |

## 9. Board verification (if available)

- Board revision / core / runtime version: <…>
- Model hash matched on board: <yes/no>
- `.cvimodel` loads with `cviruntime`: <yes/no; tensor info printed>
- First board inference result: <…>; evidence label: `BOARD-VERIFIED`
- Notes: <differences from simulator, input fill, camera path>

## 10. Checklist

- [ ] ONNX size/hash, opset, input/output names and shapes recorded.
- [ ] Calibration count, split, seed, preprocessing, and command recorded.
- [ ] `--processor cv181x`, quantization type, tolerance, and result recorded.
- [ ] `.cvimodel` bytes and hash recorded; BF16 optional.
- [ ] Tensor info (formats, qscale/zero_point) copied.
- [ ] Simulator accuracy (if run) labelled `SIMULATOR (not board)`.
- [ ] Failures and workarounds recorded.
- [ ] Board verification labelled `BOARD-VERIFIED` only if measured on the board.
