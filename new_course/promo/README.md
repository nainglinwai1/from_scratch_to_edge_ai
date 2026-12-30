# Promotion kit — From Scratch to Edge AI

Ready-to-use launch copy for the published course. Everything here is local and
unposted; copy from `announcements.md` into whichever platform you choose.

## Links

- **Course portal:** https://nainglinwai1.github.io/from_scratch_to_edge_ai/
- **GitHub repository:** https://github.com/nainglinwai1/from_scratch_to_edge_ai
- **Portal page in repo:** `new_course/site/index.html`

## Files

| File | Use |
|---|---|
| `announcements.md` | One-liner, short blurb, LinkedIn post, X/Twitter thread, Mastodon/Bluesky post, community/Reddit post, student email, colleague email, hashtags |
| `linkedin-article.md` | Long-form LinkedIn article with title, subtitle, cover/inline image notes and publishing checklist |
| `banner.png` | 1280 × 640 social card / article cover (rendered from `banner.html`) |
| `banner.html` | Source of the social card; edit and re-render if wording changes |
| `portal-preview.png` | 1280 × 900 screenshot of the live course portal (inline image for the article) |
| `README.md` | This fact sheet and posting notes |

## Course at a glance

| Item | Detail |
|---|---|
| Audience | University students and hobbyists; beginner-friendly, no prior coding assumed |
| Duration | 12 weeks · 2 sessions/week · 105 min each (≈42 contact hours) |
| Language | English |
| Format | Live coding, short explanations, diagrams, guided labs, exercises, projects |
| Final project | Edge-vision application for the LicheeRV Nano (SG2002: 1 TOPS INT8 NPU with BF16 support, 256 MiB DDR3 SiP) |
| Stack | Python 3.12, NumPy, Pandas, Matplotlib, scikit-learn, PyTorch, OpenCV, Ultralytics YOLO11, ONNX / ONNX Runtime, TPU-MLIR, cviruntime, Docker |

## Weekly module map

| Week | Module |
|---:|---|
| 1 | Python Foundations |
| 2 | Data Analysis with NumPy, Pandas & Matplotlib |
| 3 | Classical Machine Learning with scikit-learn |
| 4 | Neural Networks from Scratch |
| 5 | Deep Learning with PyTorch |
| 6 | Computer Vision & CNNs |
| 7 | Edge AI & Hardware Foundations |
| 8 | Model Optimization in Practice |
| 9 | Compiling for the SG2002 NPU with TPU-MLIR |
| 10 | Running Inference on the LicheeRV Nano |
| 11 | Custom Edge Vision App: Data → YOLO → NPU |
| 12 | Final Project & Showcase |

## What makes it different (accurate claims)

- **Complete package per week:** two written lessons, timestamped video-recording
  scripts, Marp slides (HTML + PPTX), executed demo notebooks, three exercises with
  solutions, a real-world case study, a 30-point quiz with answer key, a 20-point
  assignment with rubric (Week 12: 50-point capstone), and annotated references.
- **Independent quality review:** each of the 12 modules was checked by a reviewer
  who did not author it; the 12 review reports are public in `new_course/review/`.
- **Real toolchain, not just slides:** ONNX export, static INT8 quantization,
  TPU-MLIR compilation for CV181x, simulator validation, and a custom YOLO11n
  workflow were actually executed on the host/Docker toolchain, with artifacts shipped.
- **Honest about hardware:** no physical LicheeRV Nano was attached during
  production. Board-only steps in Weeks 9–12 are clearly labelled, with host-side
  alternatives and simulator evidence where available. Please keep this framing in
  any repost.
- **Capstone-ready:** 50-point rubric, project brief, milestones, report/model/dataset
  cards, calibration and conversion logs, benchmark protocol, demo-day guide,
  peer-review form, and starter host-simulator and board-runner code.

## Verified numbers you can quote

- **TinyCNN on MNIST:** FP32 97.80% → INT8 97.75% on 2,000 test images; ONNX
  425,503 B → INT8 `.cvimodel` 111,984 B (BF16 217,624 B).
- **YOLO11n on synthetic `metal_defects`:** val mAP@0.5 0.8544, mAP@0.5:0.95 0.6022;
  ONNX 320 export ≈10.50 MB; raw-head INT8 `.cvimodel` 2,904,320 B; plain `output0`
  INT8 collapsed to 0 detections; `--add_postprocess yolov11` aborts on the CV181x
  runtime — a documented lab finding.
- **Structural QA:** all 12 modules pass `shared/tools/check_module.py` with
  7 ok / 0 warnings / 0 failures.

## Posting notes

- Nothing here is auto-posted. Copy text from `announcements.md` into the platform of
  your choice.
- The repository has **no LICENSE file yet**. If you want people to reuse or
  redistribute the materials, add a license first (for example, a Creative Commons
  license for text and MIT for code — choose what fits; this is not legal advice).
- **GitHub social preview:** upload `banner.png` under repository Settings → Social
  preview to replace the auto-generated preview card (this setting is web-UI only).
- **Suggested hashtags:** `#EdgeAI #TinyML #MachineLearning #DeepLearning #AIEducation
  #EmbeddedAI #PyTorch #ONNX #RISC-V #LicheeRVNano`
