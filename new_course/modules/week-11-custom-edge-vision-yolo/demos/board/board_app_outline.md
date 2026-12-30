# Board app outline — camera → SG2002 NPU → YOLO11n postprocess → display

**Status: board-only outline, not executed in this build.** The host-toolchain
compilation and simulator validation are in `README.md`; this document describes how
to adapt the Week 10 `cviruntime` runner on the LicheeRV Nano. Command names and
API symbols are verified against the vendor repositories; the Python/C structure is
a course skeleton, not a tested binary. Follow the Week 10 module's runner, build
scripts, and measurement procedure for a working board setup.

## 1. Pipeline

```text
camera frame (e.g. 640x480 or 640x640 RGB)
  -> letterbox to 320x320 (stride 32, pad 0), RGB, float32 /255, NCHW
  -> cviruntime: input tensor (1,3,320,320) float32
  -> .cvimodel (raw-head INT8): two output tensors
       boxes  [1,4,2100]  (cx, cy, w, h in 320x320 input pixels)
       logits [1,2,2100]  (class logits)
  -> CPU postprocess:
       scores = sigmoid(logits)              # per class, 0..1
       filter scores >= conf                 # conf tuned on deployment data
       convert cx,cy,w,h -> x1,y1,x2,y2; class = argmax(scores)
       class-aware NMS at iou                # e.g. 0.5, tuned
       map boxes from 320 letterbox back to original frame coordinates
  -> overlay + display / alert / log
```

Why raw heads? On this toolchain the plain `output0` INT8 model collapses class
scores to zero (measured), and `--add_postprocess yolov11` aborts on the CV181x
simulator. The raw-head model keeps boxes and logits separate so the single final
sigmoid and NMS run in float on the CPU. This is the same split used by the reCamera
YOLO11n guide.

## 2. cviruntime loading (API names verified from sophgo/cviruntime)

Week 10's runner wraps these C calls. The names below come from `cviruntime.h` and
the CV18xx appendix; adapt signatures and error handling from the Week 10 code.

```c
CVI_MODEL_HANDLE model;
CVI_NN_RegisterModel("yolo11n_raw_cv181x_int8.cvimodel", &model);

CVI_TENSOR *inputs, *outputs;
int32_t input_num, output_num;
CVI_NN_GetInputOutputTensors(model, &inputs, &input_num, &outputs, &output_num);

// inputs[0]:  [1, 3, 320, 320] float32 (NCHW), values 0..1 RGB
// outputs[0]: boxes  [1, 4, 2100] (check order in the generated cvimodel!)
// outputs[1]: logits [1, 2, 2100]
// Confirm tensor order/names with model_tool --info or Week 10's tensor dump.

CVI_NN_Forward(model, inputs, input_num, outputs, output_num);
// copy/read outputs, postprocess on CPU, draw overlay
CVI_NN_CleanupModel(model);
```

Notes:

- Tensor order in `CVI_NN_GetInputOutputTensors` follows the graph outputs
  (`/model.23/Mul_2_output_0`, then `/model.23/Concat_1_output_0`). In the simulator
  the output keys were `/model.23/Mul_2_output_0_Mul_f32` and
  `/model.23/Concat_1_output_0_Concat_f32`; verify on the board and fail loudly if
  the shapes are not `(4, 2100)` and `(2, 2100)`.
- The verified host input contract is **already-preprocessed float32 NCHW 0–1**
  (TPU-MLIR `--mean 0 --scale 0.0039216 --pixel_format rgb --keep_aspect_ratio`
  embeds the same transform for image inputs). If the Week 10 runner uses a
  different input layout (e.g. uint8 NHWC with `--fuse_preprocess`), re-verify the
  preprocessing and tensor shape before trusting boxes.
- Apply the inverse letterbox: `x_orig = (x_320 - pad_x) / scale`, same for `y`,
  then clamp to frame bounds.

## 3. Reference postprocess (same mathematics as host Demo 2/3)

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def xywh_to_xyxy(b):
    out = np.empty_like(b)
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out

def box_iou(a, b):
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)

def nms(boxes, scores, classes, iou_thr):
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        order = idx[np.argsort(-scores[idx])]
        while order.size:
            i = int(order[0]); keep.append(i)
            if order.size == 1:
                break
            order = order[1:][box_iou(boxes[i], boxes[order[1:]]) <= iou_thr]
    return np.array(sorted(keep), dtype=int)

def postprocess(boxes_cxcywh, logits, conf=0.25, iou=0.5, nc=2):
    # boxes_cxcywh: (4, N); logits: (2, N) -> detections
    scores_all = sigmoid(logits)                 # (nc, N)
    cls = scores_all.argmax(axis=0)
    score = scores_all.max(axis=0)
    keep = score >= conf
    if not keep.any():
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)
    boxes = xywh_to_xyxy(boxes_cxcywh.T[keep])
    score, cls = score[keep], cls[keep]
    sel = nms(boxes, score, cls, iou)
    return boxes[sel], score[sel], cls[sel]
```

This is a teaching reference, not optimised code; several detections per frame and
NMS over 2,100 anchors runs comfortably in Python/NumPy on a laptop, but measure
postprocess time on the SG2002's 1 GHz CPU — it may dominate the 320 input's NPU
time and should be ported to C or vectorised on the RISC-V core if needed.

## 4. Measurement checklist (board-only, hand-in for Session 2 / Week 12)

Warm up ≥ 20 frames, then time ≥ 200 frames (or 30 s of video) at batch 1. Record:

| Quantity | How |
|---|---|
| Preprocess time | Timestamp before capture/letterbox and after tensor is ready |
| NPU inference time | Around `CVI_NN_Forward` only (median, p95) |
| Postprocess time | Sigmoid + filter + NMS + coordinate mapping (median, p95) |
| End-to-end frame time / FPS | Capture start → overlay ready; FPS = 1000 / median ms |
| Memory | Peak RSS of the app process + `.cvimodel` weight/ION footprint; compare with 256 MiB shared with Linux |
| Accuracy | P/R/F1 or mAP at the stated `conf`/`iou` on ≥ 20–30 held-out board frames; compare with host ONNX (accuracy delta in percentage points) |
| Thermal / stability | 30-minute continuous run; note throttling, dropped frames, or resets |
| Threshold sensitivity | Sweep `conf` (e.g. 0.25, 0.40, 0.60, 0.75) and `iou` (0.4, 0.5) on board frames; report the operating point and why |

Report all numbers with the resolution, threshold pair, calibration source, model
file, board revision (beta rev 70405 is limited to 0.5 TOPS), and runtime version.
Do not report host ORT latency as board latency, or simulator output as FPS.

## 5. Acceptance and fallbacks

| Symptom on board | First response |
|---|---|
| No detections at conf 0.25 | Check tensor order/reshape, input scale (0–1 vs 0–255), RGB vs BGR, and whether sigmoid was applied. Compare a single frame's raw outputs with the host ONNX on the same preprocessed input. |
| Too many false positives | Re-sweep `conf`/`iou` on board frames; confirm `scratch` class precision; INT8 shifted scores in our simulator run (P 0.594 vs 0.655 at 0.25). |
| Small defects missed | Quantify object heights in pixels at 320; consider 480 input (2.25× FLOPs of 320) or closer camera / tiling before accepting the loss. |
| Latency too high | Measure stage breakdown first; postprocess/letterbox are CPU-bound. Try the vendor fused-preprocess path only after verifying it; do not assume it matches our host contract. |
| Accuracy drop > target | More deployment-domain calibration images; re-tune thresholds; then consider BF16 fallback with measured speed, or quantization-aware fine-tuning (beyond Week 11). |

## 6. Week 12 handoff

The capstone package should contain: the trained checkpoint or reproducible training
notebook, the exported ONNX, the raw-head ONNX, the conversion script and exact
TPU-MLIR log, the `.cvimodel`, calibration set + README, board app source, and a
results table with host vs board accuracy, median/p95 latency, FPS, memory, and
thermal notes. Everything in this folder is the starting point; replace synthetic
numbers with the student's own measurements.
