# LinkedIn article — From Scratch to Edge AI

**Publishing notes (not part of the article):**

- **Title:** From Scratch to Edge AI: a 12-week course from your first Python program to a 1 TOPS NPU
- **Subtitle:** Why I built a complete course around a real edge-AI toolchain — and what's inside.
- **Cover image:** `banner.png` (upload as the article cover)
- **Inline image:** `portal-preview.png` (place after "What's public, and how to use it")
- Paste the article body below into LinkedIn's article editor; headings are shown as `##`.

---

## From Scratch to Edge AI: a 12-week course from your first Python program to a 1 TOPS NPU

### Why I built a complete course around a real edge-AI toolchain — and what's inside.

Most AI courses stop where the hard part begins.

You train a model, get good accuracy on a laptop, and the course ends. But the moment you try to put that model on a small embedded board — 256 MiB of shared memory, a 1 TOPS INT8 accelerator, no cloud connection — everything changes. The model has to be exported, quantized, compiled, calibrated, validated, and benchmarked. The data has to be labeled with rules two people can apply the same way. And the accuracy you report on a laptop may not survive the trip to the device.

**From Scratch to Edge AI** is a 12-week course I built to teach that whole path in one coherent sequence. It is written for university students and hobbyists, assumes no prior coding, and uses the LicheeRV Nano (SG2002: a 1 TOPS INT8 NPU with BF16 support and 256 MiB DDR3) as the final target.

All materials are public: https://nainglinwai1.github.io/from_scratch_to_edge_ai/

## The 12-week path

The course is 24 sessions of 105 minutes each (about 42 contact hours), organized in four phases:

**Weeks 1–3 · Foundations.** Python fundamentals; NumPy, Pandas and Matplotlib; classical machine learning with scikit-learn — including the split-first discipline that prevents leakage.

**Weeks 4–6 · Deep learning.** Neural networks from scratch in NumPy; tensors, autograd and training loops in PyTorch; convolutional neural networks on CIFAR-10, with error analysis and an evaluation you can defend.

**Weeks 7–9 · Edge AI.** Embedded constraints and the SG2002/LicheeRV Nano architecture; the optimization toolbox (pruning, distillation, resolution scaling, quantization); ONNX export and dynamic vs static INT8; compiling a model with TPU-MLIR for CV181x and validating it in the simulator.

**Weeks 10–12 · Edge application and capstone.** Running inference on the board, camera preprocessing and latency measurement; a complete custom YOLO11n workflow from labeling to NPU trade-offs; then the final capstone — design, build, benchmark and present an edge-vision application, graded with a 50-point rubric.

## The same contract every week

Each of the 12 modules ships with:

- two written lessons and two timestamped video-recording scripts
- Marp slide decks (HTML for the browser, PPTX for editing)
- runnable demo notebooks with executed outputs
- three coding exercises with fully executed solutions
- a real-world case study with discussion questions
- a 30-point quiz with annotated answer key
- a 20-point assignment with rubric (the Week 12 assignment is the 50-point capstone)
- annotated, URL-checked references

That consistency is deliberate: a teacher can pick up any week and find the same pieces, and a self-learner always knows where to practise and how they will be assessed.

## The toolchain is real — and honest about hardware

I did not want a course that only talks about edge AI. The edge weeks were built around the actual tools:

- **ONNX and quantization.** TinyCNN (105,866 parameters, MNIST) is exported to ONNX (425,503 B) and quantized three ways — dynamic, static QDQ, and compiler-side INT8. On 2,000 test images: FP32 97.80%, INT8 97.75%.
- **TPU-MLIR.** The ONNX model is compiled for `cv181x` inside the official Docker image: `model_transform` → calibration → `model_deploy`. The INT8 `.cvimodel` is 111,984 B (BF16 is 217,624 B), and the CV181x simulator reproduces 97.75% on the same 2,000 images.
- **A custom detector.** Week 11 builds a synthetic two-class metal-defect dataset (80 images, 120 boxes), fine-tunes YOLO11n (15 epochs; val mAP@0.5 0.8544, mAP@0.5:0.95 0.6022), exports ONNX, and confronts three findings I did not expect: a plain `output0` INT8 compile passes the compiler's similarity check but produces zero detections because the class scores quantize to zero; the raw-head INT8 model works, but recall at `conf 0.60` falls from 0.947 to 0.737; and `--add_postprocess yolov11` compiles but aborts at runtime on CV181x because the runtime expects three YOLOv3/v4-style inputs.

One honest boundary: no physical LicheeRV Nano was attached while the course was produced. Board-only steps in Weeks 9–12 are clearly labelled, and the course is explicit about which numbers come from host runs, the simulator, or a board measurement. Everything host-verifiable — including the TPU-MLIR flow and the CV181x simulator — was actually executed, and its artifacts ship with the course.

## Review as part of the product

Every module went through an independent quality review by a separate reviewer process working from a fixed checklist — an independent AI reviewer, not the authoring session. The reviewer re-ran notebooks, recomputed quiz and rubric arithmetic, checked slide/script timestamps and exports, verified reference URLs, and logged findings; every finding was fixed and the closure recorded. All 12 review reports are public in the repository, and a structural checker verifies every module's deliverables.

I think this is the part that matters most for anyone who wants to reuse the material: you can see what was checked and what changed, not just the final slides.

## What's public, and how to use it

- **Course portal:** https://nainglinwai1.github.io/from_scratch_to_edge_ai/
- **GitHub repository:** https://github.com/nainglinwai1/from_scratch_to_edge_ai

Self-learners can start at Week 1 and follow the sequence. Instructors can reuse the syllabus, the assessment plan (quizzes 10%, exercises 10%, assignments 30%, capstone 50%), the weekly production contract, and the review reports. Every module README states its learning objectives, session plans, and where each objective is taught, practised and assessed.

If you have a LicheeRV Nano, the board-only steps in Weeks 10–12 are the natural place to extend the course — and I would love to hear what you measure.

## What I'd value feedback on

- Is the 12-week pacing right for beginners, especially the jump from NumPy to PyTorch in Week 5?
- Are the assignments demanding the right kind of evidence — artifacts and measurements rather than screenshots?
- For instructors: would you use the weekly contract as-is, and what would you change?

Comments, corrections and suggestions are welcome here or as issues on the repository.

**Links:** [Course portal](https://nainglinwai1.github.io/from_scratch_to_edge_ai/) · [GitHub repository](https://github.com/nainglinwai1/from_scratch_to_edge_ai)

---

*Publishing checklist: title and subtitle above; upload `banner.png` as cover; add `portal-preview.png` under "What's public"; include the two links; post and pin a short teaser using the LinkedIn post in `announcements.md` if desired.*
