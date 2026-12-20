#!/usr/bin/env python3
"""Pre-submission check of figures and compiled PDFs (needs Pillow; pypdf or pdffonts).

    python check_figures.py figures/                       # every figure in the folder
    python check_figures.py figures/ --pdf manuscript/latex/main.pdf --pdf manuscript/docx/main.pdf

Checks
  Raster (TIFF/PNG/JPEG)  - stored dpi >= required dpi for its figure type
                          - pixel width >= print width x required dpi (the real test:
                            a dpi tag on a small image does not make it sharp)
                          - flags alpha channels in TIFF and JPEG used for line art
  Vector PDF / EPS / SVG  - every font embedded; no Type 3 (bitmap) fonts
                          - SVG text kept as text (editable) or converted to paths
  Manuscript PDFs         - every font embedded; no Type 3 fonts; page count reported
Requirements come from figures/FIGURE_SPECS.json (written by figure_export.save) or,
for files not listed there, from --publisher and --kind.

Exit code 1 if anything FAILs. Output: a Markdown report (stdout, and --out FILE).
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_export import PROFILES, MM_PER_IN  # noqa: E402

RASTER = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
VECTOR = (".pdf", ".eps", ".svg")


def pdf_fonts(path):
    """Return list of (name, type, embedded) for every font in the PDF."""
    if shutil.which("pdffonts"):
        r = subprocess.run(["pdffonts", path], capture_output=True, text=True)
        rows = []
        lines = r.stdout.splitlines()
        if len(lines) >= 2:
            header, rule = lines[0], lines[1]
            cols = [m.span() for m in re.finditer(r"-+", rule)]
            for ln in lines[2:]:
                cells = [ln[a:b].strip() for a, b in cols]
                if len(cells) >= 4:
                    rows.append((cells[0], cells[1], cells[3] == "yes"))
        return rows
    try:
        from pypdf import PdfReader
    except ImportError:
        raise SystemExit("Install pypdf (pip install pypdf) or poppler-utils (pdffonts).")
    rows, seen = [], set()

    def walk(res, depth=0):
        """Fonts of a resource dict, descending into Form XObjects (included figures)."""
        if not res or depth > 8:
            return
        res = res.get_object() if hasattr(res, "get_object") else res
        for ref in (res.get("/Font") or {}).values():
            f = ref.get_object()
            key = (getattr(ref, "idnum", None), str(f.get("/BaseFont", "")))
            if key in seen:
                continue
            seen.add(key)
            sub = str(f.get("/Subtype", ""))
            name = str(f.get("/BaseFont", "")) or "(unnamed)"
            desc = f.get("/FontDescriptor")
            if sub == "/Type0":
                desc = f["/DescendantFonts"][0].get_object().get("/FontDescriptor")
            desc = desc.get_object() if desc else {}
            emb = sub == "/Type3" or any(k in desc for k in ("/FontFile", "/FontFile2", "/FontFile3"))
            rows.append((name, sub.strip("/"), emb))
        for xo in (res.get("/XObject") or {}).values():
            x = xo.get_object()
            if x.get("/Subtype") == "/Form":
                walk(x.get("/Resources"), depth + 1)

    for page in PdfReader(path).pages:
        walk(page.get("/Resources"))
    return rows


def check_pdf_fonts(path):
    out = []
    fonts = pdf_fonts(path)
    t3 = [n for n, t, _ in fonts if "Type 3" in t or t == "Type3"]
    nonemb = [n for n, t, e in fonts if not e]
    if t3:
        out.append(("FAIL", f"Type 3 (bitmap) fonts: {', '.join(sorted(set(t3)))[:200]} - re-export with "
                            "pdf.fonttype=42 (figure_export.setup does this) or use the journal's LaTeX template fonts"))
    if nonemb:
        out.append(("FAIL", f"fonts not embedded: {', '.join(sorted(set(nonemb)))[:200]}"))
    if not t3 and not nonemb:
        out.append(("PASS", f"{len(fonts)} font(s), all embedded, no Type 3"))
    return out


def check_raster(path, spec):
    from PIL import Image
    out = []
    im = Image.open(path)
    w_px, h_px = im.size
    dpi = im.info.get("dpi", (None, None))[0]
    need, width_mm = spec["required_dpi"], spec.get("width_mm")
    if dpi is None:
        out.append(("WARN", "no dpi stored in the file"))
    elif round(dpi) < need:
        out.append(("FAIL", f"stored {round(dpi)} dpi < required {need} dpi ({spec['kind']})"))
    if width_mm:
        need_px = int(width_mm / MM_PER_IN * need * 0.99)
        if w_px < need_px:
            out.append(("FAIL", f"{w_px} px wide; {need_px} px needed for {width_mm} mm at {need} dpi"))
        else:
            out.append(("PASS", f"{w_px}x{h_px} px = {width_mm} mm at >= {need} dpi"))
    else:
        out.append(("WARN", "print width unknown; pixel-size test skipped (pass --width-mm)"))
    ext = os.path.splitext(path)[1].lower()
    if ext in (".tif", ".tiff") and im.mode in ("RGBA", "LA", "PA"):
        out.append(("WARN", "TIFF has an alpha channel; some publisher systems reject it"))
    if ext in (".jpg", ".jpeg") and spec["kind"] == "line":
        out.append(("FAIL", "JPEG used for line art (compression blurs lines and text); use TIFF/PNG/PDF"))
    return out


def check_svg(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        s = f.read()
    if "<text" in s:
        return [("PASS", "text kept as editable text")]
    return [("PASS", "text converted to paths (fine for submission; not editable)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="figures")
    ap.add_argument("--pdf", action="append", default=[], help="compiled manuscript PDF(s) to check")
    ap.add_argument("--publisher", default="generic", choices=sorted(PROFILES))
    ap.add_argument("--kind", default="line", choices=["line", "combination", "halftone"])
    ap.add_argument("--width-mm", type=float, help="print width for files not in FIGURE_SPECS.json")
    ap.add_argument("--out")
    a = ap.parse_args()

    specs = {}
    sp = os.path.join(a.folder, "FIGURE_SPECS.json")
    if os.path.exists(sp):
        with open(sp, encoding="utf-8") as f:
            specs = json.load(f)
    by_file = {os.path.normpath(p): dict(v, name=k) for k, v in specs.items() for p in v["files"]}
    default = {"kind": a.kind, "required_dpi": PROFILES[a.publisher]["dpi"][a.kind], "width_mm": a.width_mm}

    rows = []
    files = sorted(glob.glob(os.path.join(a.folder, "*")))
    for path in files:
        ext = os.path.splitext(path)[1].lower()
        if ext not in RASTER + VECTOR:
            continue
        spec = by_file.get(os.path.normpath(path))
        note = "" if spec else " (not in FIGURE_SPECS.json; defaults used)"
        spec = spec or default
        if ext in RASTER:
            res = check_raster(path, spec)
        elif ext == ".svg":
            res = check_svg(path)
        elif ext == ".eps":
            res = [("WARN", "EPS fonts not inspected; check the matching PDF")]
        else:
            res = check_pdf_fonts(path)
        for status, msg in res:
            rows.append((status, os.path.basename(path), msg + note))
    for pdf in a.pdf:
        if not os.path.exists(pdf):
            rows.append(("FAIL", pdf, "file not found"))
            continue
        for status, msg in check_pdf_fonts(pdf):
            rows.append((status, os.path.basename(pdf) + " (manuscript)", msg))
        try:
            from pypdf import PdfReader
            rows.append(("INFO", os.path.basename(pdf) + " (manuscript)", f"{len(PdfReader(pdf).pages)} pages"))
        except Exception:
            pass

    n_fail = sum(r[0] == "FAIL" for r in rows)
    n_warn = sum(r[0] == "WARN" for r in rows)
    lines = ["# Figure and PDF check", "",
             f"Folder: `{a.folder}` - {len(rows)} checks, {n_fail} FAIL, {n_warn} WARN", "",
             "| Status | File | Finding |", "|---|---|---|"]
    lines += [f"| {s} | {f} | {m.replace('|', '/')} |" for s, f, m in rows]
    lines += ["", "Specs source: " + ("; ".join(sorted({v.get('profile_source', '') for v in specs.values()}))
                                     or "command-line defaults"),
              "The target journal's Guide for Authors overrides these profiles."]
    text = "\n".join(lines)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    print(text)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
