# Setup Guide — Software and LicheeRV Nano Hardware

**Course:** From Scratch to Edge AI
**Version:** 1.0 (Weeks 1–8 verified; hardware and TPU-MLIR steps marked where they
will be finalized during Week 9–10 production)

---

## 1. Student computer requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| OS | Windows 10/11, macOS 12+, or Linux | Any 64-bit OS |
| RAM | 8 GB | 16 GB |
| Disk | 5 GB free | 10 GB free |
| Python | 3.10–3.12 | 3.12 |
| GPU | Not required | NVIDIA GPU or Google Colab (for Weeks 5, 6, 11) |

Students without a local NVIDIA GPU should create a free Google Colab account and
select a GPU runtime for the training weeks.

## 2. Python environment (Weeks 1–8)

Create one virtual environment for the course:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
```

Install the requirements for the week you are working on:

```bash
cd new_course/modules/week-08-model-optimization
python -m pip install -r requirements.txt
```

Pilot-tested stack (Week 8): Python 3.12, PyTorch 2.13.0, torchvision 0.28.0,
ONNX 1.17.0, ONNX Runtime 1.20.1, NumPy 1.26.4, Matplotlib 3.6+.

> **Important:** install `onnx` and `onnxruntime` in the **same** environment as the
> Jupyter kernel you use. A common error is running notebooks with a kernel that
> does not see the packages installed in the terminal environment.

### Verify the Week 8 environment

```python
import torch, torchvision, onnx, onnxruntime, numpy
print("torch", torch.__version__)
print("onnx", onnx.__version__)
print("onnxruntime", onnxruntime.__version__)
print("numpy", numpy.__version__)
from onnxruntime.quantization import quantize_static, quantize_dynamic, CalibrationDataReader
```

Expected: all imports succeed without error.

## 3. Jupyter / Google Colab

```bash
python -m pip install jupyterlab
jupyter lab
```

For Colab: upload the notebook (or open it from Drive) and run top to bottom. The
demo notebooks install nothing beyond the requirements file; if a package is missing
in Colab, run `!pip install onnx onnxruntime` in the first cell.

## 4. Dataset handling

- Weeks 1–4 use the CSV files shipped in each module.
- Weeks 5–6 use MNIST and CIFAR-10 via `torchvision` (downloaded automatically).
- Week 8 uses MNIST. The helper looks for `W08_MNIST_ROOT`, then a sibling
  `week5/data/MNIST`, then downloads to `demos/data/`. To reuse Week 5 files:

```bash
export W08_MNIST_ROOT=/path/to/week5/data
```

## 5. LicheeRV Nano hardware kit (needed from Week 10)

| Item | Notes |
|---|---|
| Sipeed LicheeRV Nano board | SG2002 SoC: 1 GHz RISC-V C906 or Arm Cortex-A53 big core (pin-selectable), 700 MHz C906 coprocessor, 1 TOPS INT8 NPU, 256 MiB DDR3 SiP memory (2 Gbit, labelled "256 MB" by the vendor) |
| microSD card | 16–32 GB recommended, Class 10 / A1 |
| USB-C cable | Data + power; check the board revision's power requirements |
| Camera module | MIPI CSI camera supported by the LicheeRV Nano; confirm the exact SKU and connector in the Sipeed wiki |
| Card reader | For writing the OS image |
| Optional | USB-to-serial adapter, enclosure, external power supply |

> **Board revision check:** the Sipeed wiki notes that beta PCB revision 70405 is
> limited to 0.5 TOPS. Confirm the 1 TOPS revision when purchasing.
>
> **To be finalized in Week 10 production:** exact OS image name/version, flashing
> tool, default credentials, camera SKU, and first-boot verification steps will be
> taken from the official Sipeed LicheeRV Nano wiki and verified on a real board
> before Week 10 materials are released.

## 6. TPU-MLIR toolchain (needed from Week 9)

Model conversion from ONNX to `.cvimodel` uses the Sophgo TPU-MLIR compiler, typically
via the vendor's Docker image. The TPU-MLIR CV18xx guidance covers the SG2002-class
flow (ONNX → MLIR → calibration → `.cvimodel`, with `cv181x` among the supported
`--processor` targets). The exact image tag, conversion commands, and calibration
flags will be verified against the official TPU-MLIR repository during Week 9
production. Preparation checklist:

- Install Docker Desktop (Windows/macOS) or Docker Engine (Linux).
- At least 20 GB free disk for the compiler image and models.
- Confirm whether your machine supports the required Docker architecture
  (x86_64 is the standard path; ARM hosts may need emulation).

## 7. Week 10–12 software on the board

- SSH client on the student computer (`ssh`, or PuTTY on Windows).
- `cviruntime` runtime library and examples provided with the Sipeed/Sophgo board
  image (confirmed in Week 10).
- Optional on laptop: OpenCV (`opencv-python`) for inspecting images/videos.
- Week 11: Label Studio (local Docker or cloud-free local install) for annotation and
  Ultralytics (`pip install ultralytics`) for YOLO training, using Colab GPU if needed.

## 8. Troubleshooting quick reference

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: onnxruntime` in a notebook | Select the kernel from the venv where you installed requirements |
| NumPy ABI error (`numpy.core.multiarray failed to import`) | Align NumPy and ONNX versions; tested with NumPy 1.26.x + ONNX 1.17 + ONNX Runtime 1.20 |
| Slow first run | Dataset download and first TensorFlow-free ORT session initialization; subsequent runs are faster |
| CUDA not available | Demo notebooks run on CPU; training weeks can use Colab GPU |
| Board not reachable over SSH (Week 10) | Verify power, SD image, and network configuration from the Sipeed wiki; use serial console for first boot |

## 9. Cost and access summary

| Resource | Cost |
|---|---|
| Python packages | Free / open source |
| Google Colab free tier | Free (GPU availability varies) |
| LicheeRV Nano + camera + SD card | Hardware purchase required; check Sipeed resellers |
| Label Studio (self-hosted) | Free / open source |
| TPU-MLIR | Open source |

## 10. Safety notes

- Handle the LicheeRV Nano and camera ribbon cable carefully; disconnect power before
  connecting or removing the camera.
- Use a stable USB-C power source; under-voltage causes random reboots during NPU
  workloads.
- Do not run the board on flammable surfaces during long benchmarks; monitor
  temperature if using an enclosure.
