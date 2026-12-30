# Capstone Hardware Bill of Materials — LicheeRV Nano Kit

**Course:** From Scratch to Edge AI
**Purpose:** Minimum kit for the Week 12 capstone on the LicheeRV Nano (SG2002).
**Cost column:** prices change by region and reseller. Ranges are deliberately
marked **"check current reseller"**; no vendor price is quoted here.

---

## 1. Kit list

| # | Item | Qty | Why it is needed | Notes / what to confirm | Cost |
|---|---|---|---|---|---|
| 1 | LicheeRV Nano board (SG2002) with accessories | 1 | Target board: 1 TOPS INT8 NPU (BF16 supported), 256 MiB DDR3 SiP (vendor label "256 MB"), MIPI CSI camera interface, USB, microSD | Confirm the exact SKU/variant at purchase (base or WE version; WE adds an onboard Wi-Fi 6/BT 5.2 module and an Ethernet module per the Sipeed wiki). **Check the PCB revision: beta revision 70405 is documented as limited to 0.5 TOPS** — see §2. | check current reseller |
| 2 | MIPI CSI camera supported by the LicheeRV Nano | 1 | Camera input for the capstone pipeline | The Sipeed unboxing wiki names camera **model 3754** as an accessory and explains ribbon/standoff mounting. **Confirm the currently supported SKU and connector (22-pin CSI) in the Sipeed wiki and with the reseller before ordering.** A Raspberry Pi 15-pin camera needs the adapter ribbon if offered; confirm availability. | check current reseller |
| 3 | microSD card (or SD NAND) | 1 | Boot medium and storage for the board image, model, and app | Capacity and speed class must suit the image you flash; confirm the image's requirements with `LicheeRV-Nano-Build` / the Sipeed wiki. Keep a backup image. | check current reseller |
| 4 | USB-C power supply and USB-C data cable | 1 set | Power and serial/console or data connection | Use a supply and cable that meet the board documentation; a data-capable cable is required for console/transfer if you use USB. Power requirements depend on peripherals (camera, Wi-Fi). | check current reseller |
| 5 | microSD card reader / writer | 1 | Flash the board image from a laptop | Any reader compatible with your card and laptop; needed for image flashing and backups. | check current reseller |
| 6 | Optional: USB-to-UART serial adapter | 1 | Bring-up console when SSH/network is unavailable | Useful for boot logs and recovery. Check the board's UART header/pinout in the wiki before connecting; use 3.3 V logic. | check current reseller |
| 7 | Optional: enclosure, stand, or mount | 1 | Stable camera view and safe demo table | Any non-conductive mount; ensure ventilation for the board and camera cable strain relief. Do not block vents or short the board. | check current reseller |
| 8 | Optional: spare microSD + labelled storage bag | 1 | Recovery card and safe transport | Keep a known-good image and the demo files on a second card/USB stick. | check current reseller |

## 2. Board revision warning (important)

Sipeed's LicheeRV Nano wiki states that the NPU on **beta version hardware
(revision 70405) only supports operation at 0.5 TOPS**, and that running at 1.0 TOPS
does not guarantee board stability; it also notes that Wi-Fi on that beta revision
has not been fully optimized.

- **Check your board revision before the benchmark** (silkscreen or software; record
  how you identified it).
- Record the revision, core selection, and runtime in the benchmark log and report.
- **Do not generalize** 0.5 TOPS beta results to production 1 TOPS boards, or vice
  versa. If your kit contains a 70405 board, document the condition and keep the
  project within a realistic budget.

Board specs used in the course (from the Sipeed wiki and the SG2002 preliminary
datasheet):

| Property | Value |
|---|---|
| SoC | Sophgo SG2002 |
| CPU | 1 GHz RISC-V C906 or Arm Cortex-A53 big core (pin-selectable); 700 MHz RISC-V C906 coprocessor; low-power 8051 core |
| NPU | 1 TOPS INT8, BF16 supported; beta PCB 70405 limited to 0.5 TOPS |
| Memory | 2 Gbit (256 MiB) DDR3 SiP — vendor label "256 MB" |
| Camera/display | MIPI CSI camera, MIPI DSI display (2-lane), etc. |
| Storage | Bootable from TF card / SD NAND |

## 3. Minimum vs recommended kit

**Minimum for the capstone:** board (correct revision checked), supported camera,
microSD, USB-C power + data cable, card reader. With this kit you can flash the
image, run the camera pipeline, load the `.cvimodel`, and collect board-verified
benchmark evidence.

**Recommended additions for a smoother pilot:** USB-to-UART adapter for console
debugging, a second microSD for recovery, a simple enclosure/mount for a stable
camera view, and a USB stick or local folder with the fallback video and static
files for the demo.

## 4. Safety notes

- **Power:** use the documented USB-C supply; do not back-feed power or connect
  incompatible adapters. Check polarity and voltage before connecting a UART adapter
  (use 3.3 V logic; do not connect 5 V UART signals).
- **Handling:** keep the board on a non-conductive surface; avoid touching exposed
  pins/components while powered; use anti-static precautions when handling the
  board and SD card.
- **Soldering:** camera/WE mounting may require soldering standoffs or a ribbon
  connector. Solder in a ventilated area and avoid burns; the Sipeed wiki warns
  about soldering temperatures and camera mounting orientation.
- **Camera ribbon:** handle the FPC ribbon gently, check the connector orientation,
  and never force it. A poor connection can look like a "black frame" in software.
- **Battery:** a battery is not part of this kit; if you add one, use a circuit with
  proper protection and follow the vendor's guidance.
- **Data and privacy:** if you use real camera images of people, follow the consent,
  privacy, and approval rules in `project-brief.md`; never publish or deploy without
  approval.
- **Disposal:** follow local electronic-waste rules for the board, camera, and
  battery (if any).

## 5. Budget planning

Costs vary widely by region, shipping, and accessories. Use the reseller's live
price at purchase time and record the actual cost in your proposal if your
institution requires it. A reasonable planning approach is to compare:

1. board-only kit vs camera-bundled kit;
2. included accessories (camera ribbon, standoffs, screws, screwdriver) vs separate
   purchases;
3. shipping/import time — leave at least two weeks before the Week 10 milestone so a
   missing camera or wrong revision does not become a Week 12 blocker.

## 6. Sources

- Sipeed. *LicheeRV Nano — Introduction* (Sipeed Wiki). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/1_intro.html. Accessed 2026-12-30. — specifications, MIPI CSI interface, beta 70405 0.5 TOPS and Wi-Fi note.
- Sipeed. *LicheeRV Nano — Unboxing and Accessories* (Sipeed Wiki). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/2_unbox.html. Accessed 2026-12-30. — WE version, camera model 3754, camera/standoff installation.
- Sipeed. *LicheeRV Nano — Peripherals* (Sipeed Wiki). https://wiki.sipeed.com/hardware/en/lichee/RV_Nano/5_peripheral.html. Accessed 2026-12-30. — camera installation, Wi-Fi and peripheral notes.
- Sipeed. *LicheeRV-Nano-Build* (GitHub). https://github.com/sipeed/LicheeRV-Nano-Build. Accessed 2026-12-30. — board image and SDK.
- Sophgo. *SG2002 TRM v1.02* (GitHub release). https://github.com/sophgo/sophgo-doc/releases/tag/sg2002-trm-v1.02. Accessed 2026-12-30. — authoritative SG2002 documentation.
