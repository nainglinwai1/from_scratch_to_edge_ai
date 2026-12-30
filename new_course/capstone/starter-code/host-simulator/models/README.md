# Model in the Host Simulator

`tinycnn_fp32.onnx` is a copy of the Week 8 reference artifact for `TinyCNN`
(105,866 parameters, MNIST 28×28 grayscale, 10 classes).

| Property | Value |
|---|---|
| File | `tinycnn_fp32.onnx` |
| Size | 425,503 bytes |
| Format | ONNX, opset 17, FP32 |
| Input | `input`, shape `(1, 1, 28, 28)`, float32 |
| Output | `logits`, shape `(1, 10)`, float32 |
| Preprocessing | resize 28×28 → `/255` → `(x - 0.1307) / 0.3081` → NCHW |

The same ONNX graph was compiled by TPU-MLIR in the verified Week 9 host run
(Docker `sophgo/tpuc_dev:v3.4`, TPU-MLIR v1.28.1) to
`tinycnn_cv181x_int8.cvimodel` (**111,984 bytes**), with a 120-image
calibration folder and `--processor cv181x`. In the TPU simulator, that INT8
`.cvimodel` scored **97.75%** (1,955/2,000) on the first 2,000 MNIST test
images versus **97.80%** (1,956/2,000) for the PyTorch FP32 baseline — a delta
of **−0.05 percentage points**. Neither value is an on-board measurement.

This starter ships **only the FP32 ONNX** so the host simulator can run on any
laptop. To produce your own board evidence, compile your ONNX with TPU-MLIR
(Weeks 9 and 11) and load the resulting `.cvimodel` with `cviruntime` on the
LicheeRV Nano.
