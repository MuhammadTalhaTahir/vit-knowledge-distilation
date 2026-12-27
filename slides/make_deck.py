"""Build the defence deck (PPTX, 16:9) from analysis outputs; upload to Google
Slides afterwards (Drive converts PPTX on import).

    python slides/make_deck.py   ->  slides/defence_deck.pptx
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "analysis" / "figures"
OUT = ROOT / "analysis" / "out"
NAVY, BLUE, ORANGE, GREEN, GREY, LIGHT = (RGBColor(0x14, 0x2B, 0x4C), RGBColor(0x00, 0x72, 0xB2),
                                         RGBColor(0xE6, 0x9F, 0x00), RGBColor(0x00, 0x9E, 0x73),
                                         RGBColor(0x55, 0x5B, 0x66), RGBColor(0xF3, 0xF5, 0xF8))
W, H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]
_n = [0]


def text(slide, x, y, w, h, s, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, font
        p.space_after = Pt(6)
    return tb


def bullets(slide, x, y, w, h, items, size=18):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        sub = it.startswith("  ")
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = ("– " if sub else "• ") + it.strip()
        r.font.size = Pt(size - 3 if sub else size)
        r.font.color.rgb = GREY if sub else NAVY
        r.font.name = "Calibri"
        p.level = 1 if sub else 0
        p.space_after = Pt(8)
    return tb


def new_slide(title, kicker=None):
    s = prs.slides.add_slide(BLANK)
    _n[0] += 1
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    if kicker:
        text(s, Inches(0.6), Inches(0.3), Inches(12), Inches(0.4), kicker.upper(), 12, True, BLUE)
    text(s, Inches(0.6), Inches(0.6), Inches(12.2), Inches(0.9), title, 30, True)
    text(s, Inches(12.3), Inches(7.0), Inches(0.8), Inches(0.4), str(_n[0]), 11, color=GREY, align=PP_ALIGN.RIGHT)
    text(s, Inches(0.6), Inches(7.0), Inches(9), Inches(0.4),
         "Progressive KD for Vision Transformers · M. Talha Tahir · UET Lahore", 11, color=GREY)
    return s


def picture(slide, path, x, y, w=None, h=None):
    if Path(path).exists():
        return slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w or Inches(5), h or Inches(3))
    box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.color.rgb = GREY
    box.text_frame.text = f"[figure pending: {Path(path).name}]"
    return box


def _cell(cell, value, size, bold=False, color=NAVY, fill=None):
    cell.text = ""
    para = cell.text_frame.paragraphs[0]
    r = para.add_run(); r.text = str(value)
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, "Calibri"
    if fill is not None:
        cell.fill.solid(); cell.fill.fore_color.rgb = fill


def table(slide, x, y, w, df, col_w=None, size=12, h_row=0.34):
    rows, cols = df.shape[0] + 1, df.shape[1]
    t = slide.shapes.add_table(rows, cols, x, y, w, Inches(h_row * rows)).table
    for j, c in enumerate(df.columns):
        _cell(t.cell(0, j), c, size, True, RGBColor(255, 255, 255), NAVY)
    for i in range(df.shape[0]):
        for j in range(cols):
            _cell(t.cell(i + 1, j), df.iat[i, j], size, fill=LIGHT if i % 2 == 0 else RGBColor(255, 255, 255))
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)
    return t


def box(slide, x, y, w, h, title, body, color=BLUE):
    b = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    b.fill.solid(); b.fill.fore_color.rgb = LIGHT; b.line.color.rgb = color; b.line.width = Pt(2)
    text(slide, x + Inches(0.15), y + Inches(0.1), w - Inches(0.3), Inches(0.5), title, 16, True, color)
    text(slide, x + Inches(0.15), y + Inches(0.6), w - Inches(0.3), h - Inches(0.7), body, 13, color=GREY)


def arrow(slide, x1, y, x2):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x1, y, x2 - x1, Inches(0.35))
    a.fill.solid(); a.fill.fore_color.rgb = ORANGE; a.line.fill.background()


def load_numbers():
    """Key numbers for the narrative, read from analysis/out (filled in by the results pass)."""
    p = ROOT / "slides" / "numbers.json"
    return json.load(open(p)) if p.exists() else {}


N = load_numbers()


def g(k, default="—"):
    return N.get(k, default)


# 1. Title ------------------------------------------------------------------
s = prs.slides.add_slide(BLANK); _n[0] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, Inches(0.8), Inches(1.6), Inches(11.7), Inches(1.8),
     "A Method for Efficient Compression of Vision Transformers using Progressive Knowledge Distillation",
     36, True, RGBColor(255, 255, 255))
text(s, Inches(0.8), Inches(3.6), Inches(11), Inches(0.6),
     "Direct vs. progressive KD · output vs. feature knowledge · standard vs. Linformer/Performer attention · natural & medical images",
     16, color=RGBColor(0xC9, 0xD6, 0xE8))
text(s, Inches(0.8), Inches(4.9), Inches(11), Inches(1.6),
     ["Muhammad Talha Tahir  (2024-MSCS-227)",
      "Supervisor: Dr. Syed Khaldoon Khurshid   ·   Co-Supervisor: Prof. Dr. Muhammad Usman Ghani Khan",
      "Department of Computer Science, University of Engineering and Technology, Lahore"], 16, color=RGBColor(255, 255, 255))

# 2. Motivation ---------------------------------------------------------------
s = new_slide("Why compress Vision Transformers — and why progressively?", "Motivation")
bullets(s, Inches(0.6), Inches(1.6), Inches(6.4), Inches(5), [
    "ViTs lead image recognition but are heavy: ViT-B/16 = 86M params, 17.6 GFLOPs",
    "Edge & point-of-care devices need models that are ~30–100× smaller",
    "Knowledge distillation (KD) trains a small student to mimic a large teacher",
    "Problem: the capacity gap — when teacher ≫ student, direct KD transfers poorly",
    "  Teacher-assistant (progressive) KD bridges the gap in steps",
    "Self-attention is O(n²): Linformer / Performer make it linear",
    "  …but their role inside (progressive) KD pipelines is unstudied",
])
box(s, Inches(7.4), Inches(1.7), Inches(5.3), Inches(2.3), "Research gap",
    "No systematic study crosses KD strategy (direct/progressive) × knowledge type (output/feature) × attention type (softmax/Linformer/Performer) for ViTs, across natural AND medical images.", ORANGE)
box(s, Inches(7.4), Inches(4.3), Inches(5.3), Inches(2.2), "This thesis",
    "A controlled, multi-seed factorial study on 5 datasets with full accuracy, calibration, efficiency and statistical analysis → evidence-based guidelines.", GREEN)

# 3. Research questions --------------------------------------------------------
s = new_slide("Research questions & hypotheses", "Objectives")
rq = pd.DataFrame([
    ["RQ1", "Does progressive KD (T→TA→S) beat direct KD (T→S)?", "H1: yes, when the gap is large"],
    ["RQ2", "Does feature supervision add to logit KD?", "H2: output+feature > output"],
    ["RQ3", "Do Linformer/Performer students keep KD quality while being faster?", "H3: large efficiency gain, small accuracy cost"],
    ["RQ4", "Do findings transfer from natural to medical images?", "consistent trends across 5 datasets"],
    ["RQ5", "Which combination should practitioners use?", "Pareto analysis → guidelines"],
], columns=["", "Question", "Hypothesis / criterion"])
table(s, Inches(0.6), Inches(1.7), Inches(12.1), rq, [0.8, 6.3, 5.0], 15, 0.6)

# 4. Background ---------------------------------------------------------------
s = new_slide("Background: distillation and efficient attention", "Background")
box(s, Inches(0.6), Inches(1.6), Inches(3.9), Inches(2.6), "Logit KD (Hinton 2015)",
    "L = (1−α)·CE(y, s) + α·T²·KL(σ(t/T) ‖ σ(s/T))\nSoft targets carry inter-class similarity (‘dark knowledge’).")
box(s, Inches(4.7), Inches(1.6), Inches(3.9), Inches(2.6), "Feature KD (FitNets)",
    "Align hidden states through learned projectors: CLS + mean-patch tokens at the middle and last block (layer-normalised MSE).")
box(s, Inches(8.8), Inches(1.6), Inches(3.9), Inches(2.6), "Teacher assistant (Mirzadeh 2020)",
    "T → TA → S: an intermediate-size model narrows the capacity gap at each step.")
box(s, Inches(0.6), Inches(4.4), Inches(6.0), Inches(2.3), "Linformer (Wang 2020)",
    "Project K, V along the sequence n → k with learned E, F: O(n·k) time & memory.", ORANGE)
box(s, Inches(6.8), Inches(4.4), Inches(5.9), Inches(2.3), "Performer (Choromanski 2021)",
    "FAVOR+ positive orthogonal random features approximate the softmax kernel: O(n·m).", GREEN)

# 5. Method pipeline -----------------------------------------------------------
s = new_slide("Method: consistent offline progressive distillation", "Method")
y0 = Inches(1.8)
box(s, Inches(0.5), y0, Inches(2.6), Inches(1.9), "Teacher", "ViT-B/16, 86M\nImageNet-21k → fine-tuned @224²")
arrow(s, Inches(3.15), y0 + Inches(0.8), Inches(3.75))
box(s, Inches(3.8), y0, Inches(2.6), Inches(1.9), "View bank cache", "V fixed augmented views / image\nlogits + hidden feats + CLS attn", ORANGE)
arrow(s, Inches(6.45), y0 + Inches(0.8), Inches(7.05))
box(s, Inches(7.1), y0, Inches(2.6), Inches(1.9), "Teacher assistant", "ViT d384×6, 10.7M\ntrained by KD, then cached")
arrow(s, Inches(9.75), y0 + Inches(0.8), Inches(10.35))
box(s, Inches(10.4), y0, Inches(2.5), Inches(1.9), "Student", "ViT d192×6, 2.7M\nstd / Linformer / Performer", GREEN)
bullets(s, Inches(0.6), Inches(4.1), Inches(12), Inches(2.8), [
    "Direct KD: Teacher → Student.   Progressive KD: Teacher → TA → Student (knowledge type matched per stage)",
    "Consistency (Beyer et al. 2022): teacher and student see the same augmented view; the 86M teacher runs once",
    "Loss: (1−α)·CE + α·T²·KD + β·L_feat (+γ·L_AT),  α=0.9, T=4, β=1;  multi-label → per-label Bernoulli KD",
    "All students trained from scratch: AdamW 1e-3, wd 0.05, cosine, drop-path 0.1, AMP, final-epoch reporting",
], 16)

# 6. Setup ----------------------------------------------------------------------
s = new_slide("Experimental setup", "Setup")
ds = pd.DataFrame([
    ["CIFAR-100", "natural", "32² / 64 tok", "100", "45k/5k/10k", "3"],
    ["TinyImageNet", "natural", "64² / 64 tok", "200", "90k/10k/10k", "2"],
    ["ChestMNIST (NIH CXR14)", "X-ray, multi-label", "64² / 64 tok", "14", "78k/11k/22k", "2"],
    ["DermaMNIST (HAM10000)", "dermoscopy", "128² / 256 tok", "7", "7k/1k/2k", "3"],
    ["RetinaMNIST (DR grading)", "fundus, ordinal", "64² / 64 tok", "5", "1.1k/0.1k/0.4k", "3"],
], columns=["Dataset", "Domain", "Student input", "Classes", "Train/Val/Test", "Seeds"])
table(s, Inches(0.6), Inches(1.6), Inches(8.2), ds, [2.4, 1.6, 1.4, 0.8, 1.4, 0.6], 12, 0.45)
bullets(s, Inches(9.1), Inches(1.6), Inches(3.9), Inches(5), [
    "11 student runs / seed / dataset",
    "  std: CE, out-D, out-P, feat-D, feat-P",
    "  Linformer, Performer: CE, feat-D, feat-P",
    "Metrics: top-1/5, macro-F1, bal. acc, AUROC, mAP, QWK, NLL, ECE, Brier, CKA",
    "Efficiency: params, MB, GFLOPs, T4 & CPU latency, memory",
    "Stats: mean±std, paired t, McNemar, bootstrap CI, Holm",
    "Compute: Colab T4 + A100 (training); T4 & laptop CPU (latency)",
], 14)

# 7-9 results slides (figures + key numbers filled by the results pass) ---------
s = new_slide("RQ1 · Direct vs. progressive distillation", "Results")
picture(s, FIG / "factorial.png", Inches(0.5), Inches(1.5), w=Inches(8.4))
bullets(s, Inches(9.1), Inches(1.6), Inches(3.9), Inches(5), g("rq1_bullets", ["[results pending]"]), 15)

s = new_slide("RQ2 · Output-only vs. output + feature knowledge", "Results")
picture(s, FIG / "main_table.png", Inches(0.5), Inches(1.5), w=Inches(8.4))
bullets(s, Inches(9.1), Inches(1.6), Inches(3.9), Inches(5), g("rq2_bullets", ["[results pending]"]), 15)

s = new_slide("RQ3 · Efficient-attention students inside KD", "Results")
picture(s, FIG / "attention_scaling.png", Inches(0.4), Inches(1.7), w=Inches(7.0))
bullets(s, Inches(7.6), Inches(1.6), Inches(5.3), Inches(5), g("rq3_bullets", ["[results pending]"]), 15)

s = new_slide("Accuracy–efficiency trade-off", "Results")
picture(s, FIG / "pareto_params.png", Inches(0.5), Inches(1.5), w=Inches(12.3))
bullets(s, Inches(0.6), Inches(5.3), Inches(12), Inches(1.6), g("pareto_bullets", ["[results pending]"]), 15)

s = new_slide("RQ4 · Natural vs. medical images & statistical evidence", "Results")
picture(s, FIG / "stats_table.png", Inches(0.5), Inches(1.5), w=Inches(7.6))
bullets(s, Inches(8.4), Inches(1.6), Inches(4.6), Inches(5), g("rq4_bullets", ["[results pending]"]), 15)

s = new_slide("What does the student learn? Representations & ablations", "Analysis")
picture(s, FIG / "cka_cifar100.png", Inches(0.4), Inches(1.5), w=Inches(6.3))
bullets(s, Inches(6.9), Inches(1.6), Inches(6.0), Inches(5), g("ablation_bullets", ["[results pending]"]), 15)

s = new_slide("RQ5 · Guidelines for distilling ViTs", "Conclusions")
bullets(s, Inches(0.6), Inches(1.6), Inches(12), Inches(5), g("guidelines", ["[results pending]"]), 18)

s = new_slide("Contributions, limitations & future work", "Conclusions")
box(s, Inches(0.6), Inches(1.6), Inches(4.0), Inches(5), "Contributions", "\n".join(g("contributions", [
    "Controlled multi-seed study of direct vs. progressive KD for ViTs",
    "Consistent offline KD via cached view banks",
    "First evaluation of Linformer/Performer students inside progressive KD",
    "Cross-domain evidence on 5 datasets", "Open-source code & results"])), GREEN)
box(s, Inches(4.8), Inches(1.6), Inches(4.0), Inches(5), "Limitations", "\n".join(g("limitations", [
    "Limited compute: short schedules, 2–3 seeds",
    "MedMNIST low-res substitutes for APTOS / CXR14 / ISIC",
    "Plain-ViT students instead of TinyViT/MobileViT",
    "Single teacher family (ViT-B/16)"])), ORANGE)
box(s, Inches(9.0), Inches(1.6), Inches(3.8), Inches(5), "Future work", "\n".join(g("future", [
    "Longer schedules & full-resolution medical data",
    "Multiple / dense teacher assistants",
    "Efficient-attention TAs and hybrid students",
    "On-device deployment & quantisation"])), BLUE)

s = prs.slides.add_slide(BLANK); _n[0] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, Inches(0.8), Inches(2.6), Inches(11.7), Inches(1.2), "Thank you — questions?", 44, True, RGBColor(255, 255, 255), PP_ALIGN.CENTER)
text(s, Inches(0.8), Inches(4.0), Inches(11.7), Inches(0.8),
     "Code & results: github.com/MuhammadTalhaTahir/vit-knowledge-distilation", 18, color=RGBColor(0xC9, 0xD6, 0xE8), align=PP_ALIGN.CENTER)

out = ROOT / "slides" / "defence_deck.pptx"
prs.save(out)
print(f"[deck] {_n[0]} slides -> {out}")
