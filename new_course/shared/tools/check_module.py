#!/usr/bin/env python3
"""Structural QA checker for a From Scratch to Edge AI weekly module.

Usage:
    python3 shared/tools/check_module.py modules/week-03-classical-machine-learning

Checks are advisory-but-strict structural gates (not a substitute for the independent
quality review). Exit code 0 if no FAIL items, 1 otherwise.
"""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

REQUIRED = [
    "README.md", "instructor-guide.md", "requirements.txt",
    "lessons/session-1.md", "lessons/session-2.md",
    "scripts/video-session-1.md", "scripts/video-session-2.md",
    "slides/session-1.md", "slides/session-2.md", "slides/README.md",
    "slides/export/session-1.html", "slides/export/session-1.pptx",
    "slides/export/session-2.html", "slides/export/session-2.pptx",
    "demos/README.md", "exercises/README.md",
    "examples/real-world-case-study.md", "quiz/quiz.md", "quiz/answer-key.md",
    "assignment/assignment.md", "assignment/rubric.md", "references.md",
]
REQUIRED_ANY = [  # at least one matching file
    ("demos notebook", "demos/*.ipynb"),
    ("student exercise notebook", "exercises/exercise_*.ipynb"),
    ("solution notebook", "exercises/solutions/*.ipynb"),
]

failures: list[str] = []
warnings: list[str] = []
oks: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)


def warn(msg: str) -> None:
    warnings.append(msg)


def ok(msg: str) -> None:
    oks.append(msg)


def check_exists(mod: Path) -> None:
    for rel in REQUIRED:
        if not (mod / rel).is_file():
            fail(f"missing required file: {rel}")
    for label, pattern in REQUIRED_ANY:
        if not list(mod.glob(pattern)):
            fail(f"missing {label} ({pattern})")
    if not failures:
        ok("all required deliverables present")


def parse_script_times(path: Path) -> dict[int, tuple[str, str]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(
        r"\*\*\[(\d+:\d+(?::\d+)?)[–-](\d+:\d+(?::\d+)?)\]\s*Slide\s+(\d+)\b"
    )
    out: dict[int, tuple[str, str]] = {}
    for a, b, n in pat.findall(text):
        out[int(n)] = (a, b)
    return out


def parse_slides(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    parts = text.split("\n---\n")
    if parts and parts[0].lstrip().startswith("---"):
        parts = parts[1:]
    return [p for p in parts if p.strip()]


def check_slide_script_alignment(mod: Path) -> None:
    for sess in (1, 2):
        deck = mod / f"slides/session-{sess}.md"
        script = mod / f"scripts/video-session-{sess}.md"
        if not (deck.is_file() and script.is_file()):
            continue
        slides = parse_slides(deck)
        times = parse_script_times(script)
        if not (18 <= len(slides) <= 30):
            fail(f"session {sess}: slide count {len(slides)} outside 18–30")
        if len(times) != len(slides):
            fail(f"session {sess}: script has {len(times)} slide headings vs {len(slides)} slides in deck")
        for i, sl in enumerate(slides, 1):
            if "Speaker notes" not in sl:
                fail(f"session {sess} slide {i}: no speaker notes")
                continue
            m = re.search(r"Speaker notes\s*\(([^)]+)\)", sl)
            if not m:
                fail(f"session {sess} slide {i}: speaker notes lack a (start–end) timestamp")
            elif i in times:
                want = f"{times[i][0]}–{times[i][1]}"
                if m.group(1) != want:
                    fail(f"session {sess} slide {i}: note timestamp {m.group(1)!r} != script {want!r}")
        if len(times) == len(slides) and not any(f"session {sess}" in f for f in failures):
            ok(f"session {sess}: {len(slides)} slides, notes/timestamps match script")


def check_exports(mod: Path) -> None:
    for sess in (1, 2):
        html = mod / f"slides/export/session-{sess}.html"
        pptx = mod / f"slides/export/session-{sess}.pptx"
        deck = mod / f"slides/session-{sess}.md"
        if not (html.is_file() and pptx.is_file() and deck.is_file()):
            continue
        if html.stat().st_mtime + 2 < deck.stat().st_mtime:
            fail(f"session {sess}: HTML export older than slide source")
        if pptx.stat().st_mtime + 2 < deck.stat().st_mtime:
            fail(f"session {sess}: PPTX export older than slide source")
        h = html.read_text(encoding="utf-8", errors="ignore")
        n_sections = len(re.findall(r"<section[ >]", h))
        n_slides = len(parse_slides(deck))
        if n_sections != n_slides:
            fail(f"session {sess}: HTML has {n_sections} sections vs {n_slides} source slides")
        try:
            z = zipfile.ZipFile(pptx)
            if z.testzip() is not None:
                fail(f"session {sess}: PPTX zip corrupt")
            n_pptx = len([n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)])
            n_notes = len([n for n in z.namelist() if re.match(r"ppt/notesSlides/notesSlide\d+\.xml$", n)])
            if n_pptx != n_slides:
                fail(f"session {sess}: PPTX slides {n_pptx} vs source {n_slides}")
            if n_notes != n_slides:
                fail(f"session {sess}: PPTX notes {n_notes} vs source {n_slides}")
        except Exception as exc:  # noqa: BLE001
            fail(f"session {sess}: cannot read PPTX ({exc})")
    if not any("export" in f for f in failures):
        ok("HTML/PPTX exports valid and newer than sources")


def check_notebooks(mod: Path) -> None:
    demos = sorted((mod / "demos").glob("*.ipynb"))
    students = sorted((mod / "exercises").glob("exercise_*.ipynb"))
    solutions = sorted((mod / "exercises/solutions").glob("*.ipynb"))
    for nb in demos + solutions:
        try:
            data = json.loads(nb.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            fail(f"cannot parse notebook {nb.relative_to(mod)}: {exc}")
            continue
        code = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        errors = sum(
            1 for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"
        )
        outputs = sum(len(c.get("outputs", [])) for c in code)
        if errors:
            fail(f"{nb.relative_to(mod)}: {errors} saved error output(s)")
        if outputs == 0 and not any(
            "train_baseline" in nb.name for nb in [nb]
        ):
            warn(f"{nb.relative_to(mod)}: saved notebook has no outputs (was it executed?)")
        blob = nb.read_text(encoding="utf-8", errors="ignore")
        if "/home/" in blob or "/tmp/" in blob:
            fail(f"{nb.relative_to(mod)}: contains absolute /home or /tmp path")
    for nb in students:
        data = json.loads(nb.read_text(encoding="utf-8"))
        code = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
        outputs = sum(len(c.get("outputs", [])) for c in code)
        if outputs:
            fail(f"{nb.relative_to(mod)}: student notebook has {outputs} saved output(s)")
        if not any(c.get("execution_count") is None for c in code):
            warn(f"{nb.relative_to(mod)}: student notebook execution_count fields not null")
        if "TODO" not in nb.read_text(encoding="utf-8", errors="ignore"):
            warn(f"{nb.relative_to(mod)}: no TODO marker found in student notebook")
    if len(students) < 3 and "week-12" not in str(mod):
        warn(f"expected 3 student exercise notebooks, found {len(students)}")
    if len(solutions) < 3 and "week-12" not in str(mod):
        warn(f"expected 3 solution notebooks, found {len(solutions)}")
    if not any("notebook" in f.lower() for f in failures):
        ok(f"notebooks: {len(demos)} demo, {len(students)} student, {len(solutions)} solution; hygiene OK")


def check_hygiene(mod: Path) -> None:
    bad_dirs = [p for p in mod.rglob("__pycache__")] + [p for p in mod.rglob(".ipynb_checkpoints")]
    if bad_dirs:
        fail(f"stray cache dirs: {[str(p.relative_to(mod)) for p in bad_dirs[:3]]}")
    stray = [p.name for p in mod.rglob("*") if p.suffix in {".tmp", ".bak"} or p.name.endswith("~")]
    if stray:
        warn(f"stray temp files: {stray[:5]}")
    # absolute paths in text deliverables
    hits = []
    for ext in ("*.md", "*.py", "*.json"):
        for p in mod.rglob(ext):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for line in txt.splitlines():
                if ("/home/" in line or "/tmp/" in line) and not re.search(
                    r"no absolute|absolute path|home-directory|such as", line, re.I
                ):
                    hits.append(f"{p.relative_to(mod)}: {line.strip()[:60]}")
                    break
    if hits:
        fail(f"absolute path found in: {hits[:5]}")
    # placeholder markers in prose (skip student notebooks which may say TODO)
    placeholders = []
    for p in list(mod.glob("*.md")) + list((mod / "lessons").glob("*.md")) + list((mod / "slides").glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for marker in ("[TODO", "Lorem ipsum", "TBD:", "PLACEHOLDER", "TO BE WRITTEN"):
            if marker in txt:
                placeholders.append(f"{p.relative_to(mod)}:{marker}")
    if placeholders:
        fail(f"placeholder markers: {placeholders[:5]}")
    if not any("path" in f or "cache" in f or "placeholder" in f for f in failures):
        ok("hygiene: no cache dirs, no absolute paths, no placeholders")


def check_quiz_assignment(mod: Path) -> None:
    quiz = mod / "quiz/quiz.md"
    key = mod / "quiz/answer-key.md"
    if quiz.is_file():
        q = quiz.read_text(encoding="utf-8", errors="ignore")
        for prefix, count in (("A", 10), ("B", 5), ("C", 2)):
            found = len(re.findall(rf"^\*\*{prefix}\d+[\s.—-]", q, re.M))
            # tolerate heading styles like "**A1.**"
            found2 = len(set(re.findall(rf"\*\*{prefix}(\d+)\b", q)))
            found = max(found, found2)
            if found != count:
                warn(f"quiz Part {prefix}: found {found} items (expected {count})")
        if "30" not in q:
            warn("quiz does not mention 30 points")
    if key.is_file():
        k = key.read_text(encoding="utf-8", errors="ignore")
        if "30" not in k:
            warn("answer key does not mention 30 points")
    rubric = mod / "assignment/rubric.md"
    if rubric.is_file():
        r = rubric.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"Total[^0-9]{0,20}(\d+)", r)
        if not m:
            warn("rubric total not detected")
        elif "week-12" not in str(mod) and int(m.group(1)) != 20:
            warn(f"rubric total detected = {m.group(1)} (expected 20 except Week 12)")
    if not any("quiz" in f or "rubric" in f for f in failures):
        ok("quiz/assignment totals structurally plausible")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    mod = Path(sys.argv[1]).resolve()
    if not mod.is_dir():
        print(f"not a directory: {mod}")
        return 2
    check_exists(mod)
    check_slide_script_alignment(mod)
    check_exports(mod)
    check_notebooks(mod)
    check_hygiene(mod)
    check_quiz_assignment(mod)
    print(f"\n=== {mod.name} ===")
    for o in oks:
        print(f"  OK    {o}")
    for w in warnings:
        print(f"  WARN  {w}")
    for f in failures:
        print(f"  FAIL  {f}")
    print(f"\n{len(oks)} ok, {len(warnings)} warnings, {len(failures)} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
