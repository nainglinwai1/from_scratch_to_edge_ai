# From Scratch to Edge AI — Course Syllabus

**Version:** 1.0 (approved curriculum)
**Duration:** 12 weeks · 2 sessions/week · 90–120 min/session (plans use 105 min; ≈42 contact hours)
**Audience:** University students and hobbyists; beginner-friendly, no prior coding assumed
**Language:** English
**Final project:** Edge vision application on the LicheeRV Nano (SG2002: 1 TOPS INT8 NPU, 256 MiB SiP memory — vendor label "256 MB")

---

## 1. Course description

From Scratch to Edge AI takes learners from their first line of Python to a deployed
edge-AI application. Weeks 1–6 build foundations: Python programming, data analysis,
classical machine learning, neural networks from scratch, PyTorch, and convolutional
neural networks for image classification. Weeks 7–9 move to the edge: why edge AI
exists, how NPUs and memory constraints shape design, how to optimize a model
(pruning, distillation, resolution scaling, quantization), and how to compile an ONNX
model to INT8 `.cvimodel` format with TPU-MLIR for the SG2002 NPU. Weeks 10–12 put it
together on the LicheeRV Nano: on-device inference, camera pipeline, a custom dataset
workflow (Label Studio + Ultralytics YOLO), and a final capstone project.

Every week follows the same two-session rhythm:

- **Session A** — concepts, worked examples, guided demonstrations, checkpoints.
- **Session B** — hands-on lab, exercises, benchmarking, assignment briefing.

## 2. Course outcomes

By the end of the course, students can:

| # | Outcome |
|---|---|
| CO1 | Write Python programs and analyze data with NumPy, Pandas, and Matplotlib |
| CO2 | Prepare data and train/evaluate classical ML models with scikit-learn |
| CO3 | Explain neural networks and implement them from scratch in NumPy and in PyTorch |
| CO4 | Build, train, and evaluate CNNs for image classification |
| CO5 | Explain edge AI constraints, NPU architecture, and optimization techniques |
| CO6 | Export a PyTorch model to ONNX and compile it to INT8 `.cvimodel` with TPU-MLIR |
| CO7 | Deploy and benchmark an INT8 model on the LicheeRV Nano with camera input and output |
| CO8 | Plan, build, document, and present an end-to-end edge AI capstone project |

## 3. Prerequisites

None. Students should be comfortable using a computer and installing software (help is
provided in Week 1). Weeks 5, 6, and 11 train models; a Google Colab account with a free
GPU is recommended for students without a local NVIDIA GPU.

## 4. Tools and platform

| Purpose | Tools |
|---|---|
| Programming and notebooks | Python 3.10+, JupyterLab / Jupyter Notebook, Google Colab |
| Data and visualization | NumPy, Pandas, Matplotlib |
| Classical ML | scikit-learn |
| Deep learning | PyTorch, torchvision |
| Model exchange and optimization | ONNX, ONNX Runtime (`onnxruntime.quantization`) |
| Edge compiler and runtime | TPU-MLIR (Docker), `cviruntime` on the LicheeRV Nano |
| Edge application | LicheeRV Nano (SG2002), camera module, OpenCV |
| Data labeling and detection | Label Studio, Ultralytics YOLO |
| Course deliverables | Markdown, Marp slides, Jupyter notebooks |

## 5. 12-week schedule

| Week | Session 1 | Session 2 | Production status (2026-12-30) |
|---|---|---|---|
| **1. Python Foundations** | Python basics: running code, syntax, variables, data types, numbers, casting, operators, strings | Lists, dictionaries, conditions, loops, functions; sensor-reading mini-project | Complete — independently reviewed (revised & split from existing Week 1) |
| **2. Data Analysis** | NumPy arrays; Pandas DataFrames: loading, inspecting, cleaning, filtering | Matplotlib visualization; end-to-end sensor data mini-project | Complete — independently reviewed (revised & split from existing Week 2) |
| **3. Classical Machine Learning** | ML concepts, features/labels, data prep, train/test split, logistic regression, KNN, decision tree, linear regression | Evaluation metrics (accuracy, precision, recall, confusion matrix, MAE, MSE, R²), over/underfitting, ML project | Complete — independently reviewed (revised & split from existing Week 3) |
| **4. Neural Networks from Scratch** | Neurons, weights/bias, activation functions, forward propagation, shape tracing | Loss functions, backpropagation, gradient descent; train a NumPy neural network | Complete — independently reviewed (revised & split from existing Week 4) |
| **5. Deep Learning with PyTorch** | Tensors, CPU/GPU, reshaping, autograd, `nn.Module` | Data loaders, loss/optimizer, training and evaluation loop, MNIST classifier, save/load | Complete — independently reviewed (revised & split from existing Week 5) |
| **6. Computer Vision & CNNs** | Images as arrays, channels, convolution, stride/padding, pooling, CNN architecture, output-size math | Build/train/evaluate a CIFAR-10 CNN, confusion matrix, error analysis, feature maps, export-ready checkpoint | Complete — independently reviewed (revised & split from existing Week 6) |
| **7. Edge AI & Hardware Foundations** | Cloud vs edge AI; latency/bandwidth/privacy/power; CPU vs GPU vs NPU; SG2002 and LicheeRV Nano architecture | Deployment pipeline overview; model size, FLOPs, latency math; benchmark plan; capstone brief and kit check | Complete — independently reviewed (revised from Week 07 PDF) |
| **8. Model Optimization in Practice** | Measuring before optimizing; optimization toolbox (pruning, distillation, resolution, quantization); quantization math; dynamic vs static PTQ vs QAT | Lab: PyTorch → ONNX export & validation; dynamic/static INT8 quantization; full-test accuracy and latency benchmark; assignment briefing | Complete — **approved pilot module** |
| **9. Compiling for the SG2002 NPU with TPU-MLIR** | ONNX → MLIR → INT8 → `.cvimodel`; operator compatibility and CPU fallback; calibration; toolchain setup | Lab: compile the Week 8 model with a calibration set; validate outputs; diagnose unsupported ops and accuracy drops | Complete — independently reviewed (new) |
| **10. Running Inference on the LicheeRV Nano** | Board bring-up (OS image, SSH/network), runtime setup, first NPU inference, latency/FPS/memory measurement | Camera → NPU pipeline: capture, preprocessing parity, postprocessing, display/output; profiling | Complete — independently reviewed (new) |
| **11. Custom Edge Vision App: Data → YOLO → NPU** | Problem framing, data collection, annotation with Label Studio, splits, fine-tuning a small Ultralytics YOLO model, evaluation | Deployment sprint: ONNX export → TPU-MLIR → INT8 `.cvimodel`; camera app on LicheeRV Nano; tune resolution/thresholds; trade-off report | Complete — independently reviewed (new) |
| **12. Final Project & Showcase** | Capstone studio: integrate camera + NPU + output; benchmark, document, rehearse demo; instructor clinic | Live demos, peer review, rubric assessment, course reflection, next-step roadmap | Complete — independently reviewed (new; capstone package included) |

## 6. Weekly plan template (105 minutes)

| Segment | Time | Purpose |
|---|---|---|
| Welcome & roadmap | 5–8 min | Connect to last session, state today's goal |
| Concept blocks with worked examples | 25–35 min | Explain, derive, demonstrate, check understanding |
| Break | 10 min | — |
| Guided lab / practice | 30–40 min | Students run and modify code, solve checkpoints |
| Wrap-up & assignment | 5–10 min | Summarize, assign homework, preview next session |

## 7. Assessment overview

| Component | Weight | Notes |
|---|---:|---|
| Quizzes (weekly) | 10% | 30-point quiz per module; answer keys released after the due date |
| Exercises & participation | 10% | Session checkpoints, exercise notebooks, exit tickets |
| Module assignments | 30% | Applied deliverables, e.g., Week 8 Optimization Readiness Package (rubric-based) |
| Final capstone (LicheeRV Nano) | 50% | Proposal/checkpoints 10%, working artifact & benchmark 20%, report 10%, demo & presentation 10% |

Full details and policies: [`assessment-plan.md`](assessment-plan.md).

## 8. Final capstone project

**Brief:** Design, build, and benchmark a small edge vision application that runs on
the LicheeRV Nano: camera input → preprocessing → INT8 `.cvimodel` on the SG2002 NPU →
postprocessing → meaningful output (classification label, detection overlay, alert,
or actuation signal). Deliverables: proposal, dataset card, calibration set, model
conversion log, on-device benchmark (accuracy, latency/FPS, memory), source code,
technical report, and live demo. Detailed brief in
[`../capstone/README.md`](../capstone/README.md) (complete and reviewed with Week 12).

## 9. Revision notes for existing Weeks 1–7

- Split each 4-hour week into two 105-minute sessions with a clear Session A/B boundary.
- Add missing deliverables: video scripts, Marp slides, real-world example, quiz +
  answer key, assignment + rubric, references.
- Re-time notebooks/exercises; keep existing datasets and worked examples.
- Week 6 ends with an export-ready saved model (fixed input shape, metadata).
- Week 7 PDF becomes editable lessons/slides; verify hardware claims against
  Sipeed/Sophgo documentation; replace "zero latency" phrasing with "ultra-low latency"
  and fix the related quiz answer during revision.
- Standardize module folders per [`style-guide.md`](style-guide.md).

## 10. Change control

Curriculum changes after approval are recorded here with date and rationale.
Nothing is published or deployed without explicit approval from the Course Director.

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-12-30 | Initial 12-week curriculum approved; Week 8 selected as pilot |
| 1.1 | 2026-12-30 | Production statuses updated: all 12 modules, the capstone package, and the review reports are complete; no curriculum changes |
