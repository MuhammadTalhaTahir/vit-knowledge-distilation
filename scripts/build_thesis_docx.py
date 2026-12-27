"""Assemble the thesis (thesis/front_matter.md + thesis/chapters/*.md) into one .docx.

    python scripts/build_thesis_docx.py [--out thesis/thesis.docx]

* headings, paragraphs, bullet / numbered lists, pipe tables, code blocks, bold / italic / code
* ![caption](path) figures are embedded; "> [Figure ...]" placeholders become italic notes
* display math ($$...$$) is rendered to PNG with matplotlib mathtext (fallback: Unicode text);
  inline math ($...$) is converted to Unicode text
* pandoc-style citations [@a; @b] become numbered [1, 2] in order of first use, and a
  References chapter is generated from paper/references.bib
The .docx is meant for upload to Google Docs (Drive converts it to a native document).
"""
from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402,F401
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "thesis"

# ------------------------------------------------------------------ LaTeX -> Unicode
GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
         "kappa": "κ", "lambda": "λ", "mu": "μ", "sigma": "σ", "phi": "φ", "varphi": "φ", "psi": "ψ",
         "omega": "ω", "chi": "χ", "theta": "θ", "tau": "τ", "pi": "π", "rho": "ρ", "eta": "η",
         "Sigma": "Σ", "Phi": "Φ", "Omega": "Ω", "Delta": "Δ", "partial": "∂", "ell": "ℓ"}
SYMS = {"times": "×", "cdot": "·", "in": "∈", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥",
        "to": "→", "rightarrow": "→", "mapsto": "↦", "approx": "≈", "sim": "∼", "pm": "±",
        "gtrsim": "≳", "dots": "…", "ldots": "…", "cdots": "⋯", "sum": "Σ", "top": "ᵀ",
        "infty": "∞", "angle": "∠", "lfloor": "⌊", "rfloor": "⌋", "qquad": "  ", "quad": " ",
        "neq": "≠", "propto": "∝", "nabla": "∇", "|": "‖", "lVert": "‖", "rVert": "‖",
        "max": "max", "min": "min", "log": "log", "exp": "exp", "cos": "cos", "sin": "sin",
        "arg": "arg", "xrightarrow": "→", "textstyle": "", "displaystyle": "", "big": "", "Big": "",
        "bigg": "", "left": "", "right": "", ",": " ", ";": " ", "!": "", " ": " "}
CAL = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵"))
BB = {"R": "ℝ", "E": "𝔼", "N": "ℕ", "Z": "ℤ"}
SUP = dict(zip("0123456789+-=()nTiᵀ′'", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿᵀⁱᵀ′′"))
SUB = dict(zip("0123456789+-=()aeoxhijklmnprstuv", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕᵢⱼₖₗₘₙₚᵣₛₜᵤᵥ"))


def _group(s, i):
    """return (content, next_index) of a {...} group or single char at s[i]"""
    while i < len(s) and s[i] == " ":
        i += 1
    if i < len(s) and s[i] == "{":
        depth, j = 0, i
        while j < len(s):
            depth += s[j] == "{"
            depth -= s[j] == "}"
            if depth == 0:
                return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], len(s)
    if i < len(s) and s[i] == "\\":          # a single command such as ^\top
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        if m:
            return m.group(0), i + len(m.group(0))
    return (s[i], i + 1) if i < len(s) else ("", i)


def tex2uni(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            if m is None:          # trailing backslash
                i += 1; continue
            name = m.group(1); i += len(m.group(0))
            if name in ("frac", "tfrac", "dfrac", "binom"):
                a, i = _group(s, i); b, i = _group(s, i)
                a, b = tex2uni(a), tex2uni(b)
                wrap = lambda x: x if len(x) <= 2 else f"({x})"
                out.append(f"{wrap(a)}/{wrap(b)}" if name != "binom" else f"C({a},{b})")
            elif name == "sqrt":
                a, i = _group(s, i); out.append(f"√({tex2uni(a)})")
            elif name in ("mathcal",):
                a, i = _group(s, i); out.append("".join(CAL.get(ch, ch) for ch in a))
            elif name in ("mathbb",):
                a, i = _group(s, i); out.append("".join(BB.get(ch, ch) for ch in a))
            elif name in ("mathrm", "text", "operatorname", "mathbf", "textbf", "mathit", "textit", "texttt", "boldsymbol", "bm"):
                a, i = _group(s, i); out.append(tex2uni(a))
            elif name in ("hat", "widehat"):
                a, i = _group(s, i); out.append(tex2uni(a) + "\u0302")
            elif name == "tilde":
                a, i = _group(s, i); out.append(tex2uni(a) + "\u0303")
            elif name == "bar":
                a, i = _group(s, i); out.append(tex2uni(a) + "\u0304")
            elif name in GREEK:
                out.append(GREEK[name])
            elif name in SYMS:
                out.append(SYMS[name])
            elif name in ("{", "}", "_", "%", "&", "#", "$"):
                out.append(name)
            else:
                out.append(name)
        elif c in "^_":
            a, i = _group(s, i + 1)
            a = tex2uni(a)
            table = SUP if c == "^" else SUB
            if a and all(ch in table for ch in a):
                out.append("".join(table[ch] for ch in a))
            else:
                out.append(("^" if c == "^" else "_") + (a if len(a) == 1 or (a.startswith("(") and a.endswith(")")) else f"({a})"))
        elif c in "{}":
            i += 1
        elif c == "~":
            out.append(" "); i += 1
        else:
            out.append(c); i += 1
    return re.sub(r"[ ]{2,}", "  ", "".join(out))


# ------------------------------------------------------------------ display math -> PNG
def mathtext_prep(s: str) -> str:
    s = s.strip().rstrip(";,.")
    s = re.sub(r"\\(big|Big|bigg|Bigg)([lr]?)", "", s)
    s = re.sub(r"\\(left|right)", "", s)
    s = s.replace(r"\operatorname", r"\mathrm").replace(r"\text", r"\mathrm").replace(r"\textstyle", "")
    s = s.replace(r"\tfrac", r"\frac").replace(r"\dfrac", r"\frac").replace(r"\lVert", r"\|").replace(r"\rVert", r"\|")
    s = s.replace(r"\boldsymbol", r"\mathbf").replace(r"\bm", r"\mathbf").replace(r"\xrightarrow", r"\rightarrow")
    s = s.replace(r"\!", "").replace(r"\qquad", r"\quad\quad").replace(r"\gtrsim", r"\gtrapprox")
    s = s.replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "").replace("&", "")
    return s


def render_math(tex: str):
    lines = [l for l in re.split(r"\\\\", tex) if l.strip()]
    try:
        fig = plt.figure(figsize=(0.01, 0.01))
        for k, l in enumerate(lines):
            fig.text(0, -k * 0.45, f"${mathtext_prep(l)}$", fontsize=13)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=200, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        return buf
    except Exception:
        plt.close("all")
        return None


# ------------------------------------------------------------------ bibliography
def load_bib(path):
    txt = Path(path).read_text()
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,]+),(.*?)\n\}", txt, re.S):
        typ, key, body = m.group(1).lower(), m.group(2).strip(), m.group(3)
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\"[^\"]*\"|\d+)", body):
            v = fm.group(2).strip()
            v = v[1:-1] if v[0] in "{\"" else v
            fields[fm.group(1).lower()] = re.sub(r"[{}]", "", v)
        entries[key] = (typ, fields)
    return entries


def fmt_authors(a):
    names = [n.strip() for n in a.split(" and ")]
    out = []
    for n in names:
        if n.lower() == "others":
            out.append("et al."); continue
        if "," in n:
            last, first = [x.strip() for x in n.split(",", 1)]
        else:
            parts = n.split(); last, first = parts[-1], " ".join(parts[:-1])
        ini = " ".join(p[0] + "." for p in re.split(r"[\s\-]+", first) if p)
        out.append(f"{last}, {ini}".strip(", "))
    if len(out) > 6:
        out = out[:6] + ["et al."]
    return ", ".join(out)


def fmt_ref(typ, f):
    au = fmt_authors(f.get("author", f.get("editor", "")))
    title = tex2uni(f.get("title", ""))
    venue = f.get("booktitle") or f.get("journal") or f.get("publisher") or f.get("howpublished") or f.get("institution", "")
    venue = tex2uni(venue)
    vol = f" {f['volume']}" if "volume" in f else ""
    pages = f", pp. {f['pages'].replace('--', '–')}" if "pages" in f else ""
    year = f.get("year", "")
    s = f"{au}: {title}. {venue}{vol}{pages} ({year})".replace(" ()", "")
    return s + "."


# ------------------------------------------------------------------ markdown -> docx
CITE = re.compile(r"\[(@[^\]]+)\]")
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\$[^$]+\$)")


class Builder:
    def __init__(self, bib):
        self.doc = Document()
        st = self.doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Cm(2.5); s.top_margin = s.bottom_margin = Cm(2.5)
        self.bib, self.order = bib, []

    def cite(self, m):
        nums = []
        for k in re.findall(r"@([\w:-]+)", m.group(1)):
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        return "[" + ", ".join(map(str, nums)) + "]"

    def runs(self, par, text, base_bold=False, base_italic=False):
        text = CITE.sub(self.cite, text)
        text = text.replace("\\*", "\x00")
        for tok in INLINE.split(text):
            if not tok:
                continue
            bold, ital, mono, t = base_bold, base_italic, False, tok
            if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
                bold, t = True, tok[2:-2]
            elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
                ital, t = True, tok[1:-1]
            elif tok.startswith("`") and tok.endswith("`"):
                mono, t = True, tok[1:-1]
            elif tok.startswith("$") and tok.endswith("$"):
                ital, t = True, tex2uni(tok[1:-1])
            if not mono and not tok.startswith("$"):
                # nested italics inside bold etc.
                if "*" in t and (t.count("*") >= 2):
                    self.runs(par, t, bold, ital); continue
            r = par.add_run(t.replace("\x00", "*"))
            r.bold, r.italic = bold, ital
            if mono:
                r.font.name = "Courier New"; r.font.size = Pt(10)

    def table(self, rows):
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
        ncol = max(len(r) for r in cells)
        t = self.doc.add_table(rows=len(cells), cols=ncol)
        t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, r in enumerate(cells):
            for j in range(ncol):
                p = t.cell(i, j).paragraphs[0]
                self.runs(p, r[j] if j < len(r) else "", base_bold=(i == 0))
                for run in p.runs:
                    run.font.size = Pt(9)
        self.doc.add_paragraph()

    def image(self, cap, path, md_path):
        p = (md_path.parent / path).resolve()
        if p.exists():
            self.doc.add_picture(str(p), width=Cm(16))
            self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        par = self.doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        m = re.match(r"(Figure [\d.]+:?)(.*)", cap)
        if m:
            r = par.add_run(m.group(1).rstrip(":") + "."); r.bold = True
            self.runs(par, m.group(2))
        else:
            self.runs(par, cap)

    def math(self, tex):
        buf = render_math(tex)
        if buf is not None:
            self.doc.add_picture(buf)
            pic = self.doc.paragraphs[-1]; pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
            # keep equations modest in size
            shp = self.doc.inline_shapes[-1]
            maxw = Cm(15)
            if shp.width > maxw:
                ratio = maxw / shp.width; shp.width = int(shp.width * ratio); shp.height = int(shp.height * ratio)
            else:
                shp.width = int(shp.width * 0.75); shp.height = int(shp.height * 0.75)
        else:
            p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(tex2uni(tex)); r.italic = True

    def add_md(self, md_path: Path, page_break=True):
        lines = md_path.read_text().splitlines()
        if page_break and len(self.doc.paragraphs) > 1:
            self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        i, para = 0, []

        def flush():
            if para:
                p = self.doc.add_paragraph(); p.paragraph_format.space_after = Pt(6)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                self.runs(p, " ".join(para)); para.clear()

        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            if s.startswith("```"):
                flush(); j = i + 1; code = []
                while j < len(lines) and not lines[j].strip().startswith("```"):
                    code.append(lines[j]); j += 1
                p = self.doc.add_paragraph()
                r = p.add_run("\n".join(code)); r.font.name = "Courier New"; r.font.size = Pt(9)
                i = j + 1; continue
            if s.startswith("$$"):
                flush(); body = s[2:]
                if body.endswith("$$") and len(body) > 2:
                    self.math(body[:-2]); i += 1; continue
                j = i + 1; buf = [body] if body else []
                while j < len(lines) and not lines[j].strip().endswith("$$"):
                    buf.append(lines[j]); j += 1
                last = lines[j].strip()[:-2] if j < len(lines) else ""
                if last:
                    buf.append(last)
                self.math(" ".join(buf)); i = j + 1; continue
            m = re.match(r"^(#{1,4})\s+(.*)", s)
            if m:
                flush(); lvl = len(m.group(1))
                h = self.doc.add_heading(level=lvl); self.runs(h, m.group(2)); i += 1; continue
            if s == "---":
                flush(); self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE); i += 1; continue
            if s.startswith("|"):
                flush(); rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append(lines[i]); i += 1
                self.table(rows); continue
            m = re.match(r"^!\[(.*)\]\((.*)\)$", s)
            if m:
                flush(); self.image(m.group(1), m.group(2), md_path); i += 1; continue
            if s.startswith(">"):
                flush(); p = self.doc.add_paragraph(); self.runs(p, s.lstrip("> ").strip(), base_italic=True)
                i += 1; continue
            m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)", ln)
            if m:
                flush()
                style = "List Bullet" if m.group(2) in "-*" else "List Number"
                if len(m.group(1)) >= 2:
                    style += " 2"
                text = [m.group(3)]; j = i + 1
                while j < len(lines) and lines[j].startswith("   ") and lines[j].strip() and \
                        not re.match(r"^\s*([-*]|\d+\.)\s+", lines[j]):
                    text.append(lines[j].strip()); j += 1
                p = self.doc.add_paragraph(style=style); self.runs(p, " ".join(text)); i = j; continue
            if not s:
                flush(); i += 1; continue
            para.append(s); i += 1
        flush()

    def references(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        self.doc.add_heading("References", level=1)
        for n, k in enumerate(self.order, 1):
            typ, f = self.bib.get(k, ("misc", {"title": k}))
            p = self.doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.9); p.paragraph_format.first_line_indent = Cm(-0.9)
            p.add_run(f"[{n}] {fmt_ref(typ, f)}").font.size = Pt(10.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(THESIS / "thesis.docx"))
    a = ap.parse_args()
    b = Builder(load_bib(ROOT / "paper" / "references.bib"))
    b.add_md(THESIS / "front_matter.md", page_break=False)
    for ch in sorted((THESIS / "chapters").glob("*.md")):
        b.add_md(ch)
    b.references()
    b.doc.save(a.out)
    print(f"[thesis] {len(b.order)} references -> {a.out}")


if __name__ == "__main__":
    main()
