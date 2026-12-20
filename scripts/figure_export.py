#!/usr/bin/env python3
"""Publisher-ready figure export for matplotlib (needs matplotlib and Pillow).

Use inside the plotting code (generate_paper_assets.py / visualization.py):

    import sys; sys.path.insert(0, "<skill>/scripts")
    from figure_export import setup, save
    fig, ax = setup("elsevier", width="single", aspect=0.75)
    ...plot...
    save(fig, "fig03_main_results", kind="line", out="figures")

What it does
  setup()  sets the figure size to the publisher's column width, font sizes at or
           above the publisher's minimum, line widths >= 0.5 pt, and TrueType font
           embedding (pdf.fonttype=42, ps.fonttype=42) so no Type 3 fonts reach the PDF.
  save()   writes vector PDF + SVG (+ EPS if asked) and raster TIFF (LZW) + PNG at the
           dpi required for the figure type, with the exact print width, and records
           every file in figures/FIGURE_SPECS.json for scripts/check_figures.py.

Figure types (kind)
  line         graphs, charts, diagrams: lines and text on a plain background
  combination  line art together with photo-like content (heatmaps with text,
               images with labels, saliency maps with annotations)
  halftone     photo-like content only (photographs, micrographs, plain heatmaps)

Profiles are copied from the publishers' own author pages (sources and check dates in
PROFILES). The target journal's Guide for Authors always wins: pass overrides
(dpi=..., width_mm=..., min_font_pt=...) when it differs, and record the source.
CLI:  python figure_export.py profiles     (prints the profiles and their sources)
"""
import json
import os
import sys

MM_PER_IN = 25.4

PROFILES = {
    "elsevier": {
        "dpi": {"line": 1000, "combination": 500, "halftone": 300},
        "widths_mm": {"single": 90, "1.5": 140, "double": 190},
        "min_font_pt": 7, "font_pt": 8, "min_line_pt": 0.25,
        "formats": ["pdf", "svg", "tiff", "png"],
        "source": "elsevier.com artwork-sizing, artwork-types and artwork FAQ pages, checked 2026-12-09",
    },
    "ieee": {
        # IEEE gives two raster tiers: >300 dpi colour/greyscale, >600 dpi B/W line art.
        # Combination art is not listed separately; the stricter tier is used.
        "dpi": {"line": 600, "combination": 600, "halftone": 300},
        "widths_mm": {"single": 88.9, "double": 182},
        "min_font_pt": 8, "font_pt": 9, "min_line_pt": 0.5,
        "formats": ["pdf", "eps", "tiff", "png"],
        "naming": "first five letters of the first author's surname + sequence: gonza1.tif; tables gonza.t1.tif",
        "source": "journals.ieeeauthorcenter.ieee.org resolution-and-size and file-formatting pages "
                  "(type about 9-10 pt at full size), checked 2026-12-09",
    },
    "cambridge": {
        "dpi": {"line": 1000, "combination": 600, "halftone": 300},
        "line_fine_dpi": 1200,
        "widths_mm": {},
        "min_font_pt": 7, "font_pt": 8, "min_line_pt": 0.25,
        "formats": ["pdf", "svg", "tiff", "png"],
        "source": "cambridge.org journals artwork guide (1200 dpi line art with very fine lines), "
                  "checked 2026-12-09; column widths: take from the journal's instructions",
    },
    "generic": {
        # Strictest of the verified profiles; use for any other publisher until its
        # Guide for Authors has been read, then switch or override.
        "dpi": {"line": 1000, "combination": 600, "halftone": 300},
        "widths_mm": {"single": 85, "double": 175},
        "min_font_pt": 7, "font_pt": 8, "min_line_pt": 0.25,
        "formats": ["pdf", "svg", "tiff", "png"],
        "source": "strictest verified values (Elsevier, Cambridge, IEEE); widths are a placeholder "
                  "to be replaced from the target journal's guide",
    },
}

_STATE = {}


def profile(name):
    try:
        return PROFILES[name.lower()]
    except KeyError:
        raise SystemExit(f"Unknown publisher profile '{name}'. Use one of: {', '.join(PROFILES)} "
                         "(use 'generic' and override values from the journal's guide).")


def setup(publisher="generic", width="single", aspect=0.75, width_mm=None, font_pt=None,
          nrows=1, ncols=1, **subplot_kw):
    """Configure matplotlib for this publisher and return (fig, axes)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = profile(publisher)
    if width_mm is None:
        if width not in p["widths_mm"]:
            raise SystemExit(f"Profile '{publisher}' has no '{width}' width; pass width_mm= from the "
                             f"journal's guide (known: {p['widths_mm'] or 'none'}).")
        width_mm = p["widths_mm"][width]
    fs = font_pt or p["font_pt"]
    if fs < p["min_font_pt"]:
        raise SystemExit(f"font_pt={fs} is below the publisher minimum {p['min_font_pt']} pt.")
    lw = max(0.5, p["min_line_pt"] * 2)
    matplotlib.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": fs, "axes.titlesize": fs + 1, "axes.labelsize": fs,
        "xtick.labelsize": fs - 0.5 if fs - 0.5 >= p["min_font_pt"] else fs,
        "ytick.labelsize": fs - 0.5 if fs - 0.5 >= p["min_font_pt"] else fs,
        "legend.fontsize": fs - 0.5 if fs - 0.5 >= p["min_font_pt"] else fs,
        "axes.linewidth": lw, "lines.linewidth": max(1.0, lw), "patch.linewidth": lw,
        "xtick.major.width": lw, "ytick.major.width": lw, "grid.linewidth": lw,
        "savefig.bbox": "standard", "savefig.pad_inches": 0.02,
        "figure.constrained_layout.use": True,
    })
    w_in = width_mm / MM_PER_IN
    fig, axes = plt.subplots(nrows, ncols, figsize=(w_in, w_in * aspect), **subplot_kw)
    _STATE.update(publisher=publisher.lower(), width_mm=width_mm, font_pt=fs)
    return fig, axes


def save(fig, name, kind="line", out="figures", publisher=None, dpi=None, formats=None,
         fine_lines=False, source_note=None):
    """Write the figure in every required format and record its specs."""
    from PIL import Image

    if kind not in ("line", "combination", "halftone"):
        raise SystemExit("kind must be 'line', 'combination' or 'halftone'.")
    pub = (publisher or _STATE.get("publisher") or "generic").lower()
    p = profile(pub)
    need = dpi or (p.get("line_fine_dpi") if fine_lines and kind == "line" and p.get("line_fine_dpi")
                   else p["dpi"][kind])
    formats = formats or p["formats"]
    os.makedirs(out, exist_ok=True)
    w_in, h_in = fig.get_size_inches()
    written = []
    for fmt in formats:
        path = os.path.join(out, f"{name}.{fmt}")
        if fmt in ("pdf", "svg", "eps"):
            fig.savefig(path, format=fmt)
        elif fmt == "png":
            fig.savefig(path, format="png", dpi=need)
        elif fmt in ("tif", "tiff"):
            tmp = path + ".tmp.png"
            fig.savefig(tmp, format="png", dpi=need)
            im = Image.open(tmp)
            im = im.convert("RGB")  # TIFF without alpha; publishers convert colour themselves
            im.save(path, format="TIFF", compression="tiff_lzw", dpi=(need, need))
            os.remove(tmp)
        else:
            raise SystemExit(f"Unsupported format '{fmt}'.")
        written.append(path)
    spec_path = os.path.join(out, "FIGURE_SPECS.json")
    specs = {}
    if os.path.exists(spec_path):
        with open(spec_path, encoding="utf-8") as f:
            specs = json.load(f)
    specs[name] = {
        "publisher": pub, "kind": kind, "required_dpi": need,
        "width_mm": round(w_in * MM_PER_IN, 2), "height_mm": round(h_in * MM_PER_IN, 2),
        "min_font_pt": p["min_font_pt"], "font_pt": _STATE.get("font_pt"),
        "files": written, "profile_source": source_note or p["source"],
    }
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2, ensure_ascii=False)
    return written


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "profiles":
        print(json.dumps(PROFILES, indent=2, ensure_ascii=False))
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
