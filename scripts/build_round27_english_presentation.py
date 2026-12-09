"""Build the 18-slide English PowerPoint deck (11 main + 7 hidden Q&A) via Windows PowerPoint COM."""

import argparse
from pathlib import Path
import time

from PIL import Image
import win32com.client


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs/course/assets'
OUT_PPTX = ROOT / 'docs/course/deliverables/presentation-final.pptx'

SLIDE_W = 960.0
SLIDE_H = 540.0


def rgb(r: int, g: int, b: int) -> int:
    return r + (g << 8) + (b << 16)


NAVY = rgb(15, 37, 55)
NAVY_MID = rgb(30, 58, 95)
TEAL = rgb(5, 150, 105)
TEAL_DARK = rgb(6, 95, 70)
TEAL_BG = rgb(236, 253, 245)
BLUE = rgb(37, 99, 235)
BLUE_BG = rgb(239, 246, 255)
AMBER = rgb(217, 119, 6)
AMBER_BG = rgb(255, 251, 235)
RED = rgb(220, 38, 38)
RED_BG = rgb(254, 242, 242)
SLATE_DARK = rgb(30, 41, 59)
SLATE_MUTED = rgb(71, 85, 105)
BORDER = rgb(203, 213, 225)
CARD_BG = rgb(248, 250, 252)
ZEBRA_BG = rgb(241, 245, 249)
WHITE = rgb(255, 255, 255)


def set_notes(slide, notes_text: str) -> None:
    for shape in slide.NotesPage.Shapes:
        if shape.HasTextFrame:
            # Placeholder idx 2 is the speaker notes body
            try:
                if shape.PlaceholderFormat.Type == 2:
                    shape.TextFrame.TextRange.Text = notes_text
                    return
            except Exception:
                pass


def add_rect(slide, x, y, w, h, fill=None, line=None, line_pt=1.0, rounded=False):
    shape_type = 5 if rounded else 1
    sh = slide.Shapes.AddShape(shape_type, x, y, w, h)
    if rounded:
        try:
            sh.Adjustments[1] = 0.04
        except Exception:
            pass
    if fill is not None:
        sh.Fill.Visible = -1
        sh.Fill.Solid()
        sh.Fill.ForeColor.RGB = fill
    else:
        sh.Fill.Visible = 0
    if line is not None:
        sh.Line.Visible = -1
        sh.Line.ForeColor.RGB = line
        sh.Line.Weight = line_pt
    else:
        sh.Line.Visible = 0
    return sh


def add_textbox(slide, x, y, w, h, text, size=11.0, bold=False, color=SLATE_DARK,
                align=1, anchor=1, font='Segoe UI', margin=(4, 4, 2, 2)):
    tb = slide.Shapes.AddTextbox(1, x, y, w, h)
    tf = tb.TextFrame
    tf.WordWrap = -1
    tf.MarginLeft, tf.MarginRight, tf.MarginTop, tf.MarginBottom = margin
    tf.VerticalAnchor = anchor
    tr = tf.TextRange
    tr.Text = text
    tr.Font.Name = font
    tr.Font.Size = size
    tr.Font.Bold = -1 if bold else 0
    tr.Font.Color.RGB = color
    tr.ParagraphFormat.Alignment = align
    return tb


def add_header(slide, badge: str, title: str, footer_right: str, is_appendix: bool = False) -> None:
    add_rect(slide, 0, 0, SLIDE_W, SLIDE_H, fill=WHITE, line=None)
    # Top accent bar
    add_rect(slide, 0, 0, SLIDE_W, 4, fill=AMBER if is_appendix else TEAL, line=None)
    # Pill badge
    badge_bg = AMBER_BG if is_appendix else TEAL_BG
    badge_fg = AMBER if is_appendix else TEAL_DARK
    badge_line = AMBER if is_appendix else TEAL
    pill = add_rect(slide, 36, 12, len(badge) * 5.8 + 18, 17, fill=badge_bg, line=badge_line, line_pt=0.8, rounded=True)
    tf = pill.TextFrame
    tf.MarginLeft = tf.MarginRight = tf.MarginTop = tf.MarginBottom = 0
    tf.VerticalAnchor = 3
    tr = tf.TextRange
    tr.Text = badge
    tr.Font.Name = 'Segoe UI'
    tr.Font.Size = 8.5
    tr.Font.Bold = -1
    tr.Font.Color.RGB = badge_fg
    tr.ParagraphFormat.Alignment = 2

    # Slide title
    add_textbox(slide, 36, 31, 888, 36, title, size=19.5, bold=True, color=NAVY, anchor=3, margin=(0, 0, 0, 0))
    # Hairline
    add_rect(slide, 36, 70, 888, 1.0, fill=BORDER, line=None)
    # Footer
    add_rect(slide, 36, 514, 888, 0.75, fill=BORDER, line=None)
    add_textbox(slide, 36, 516, 620, 18,
                'ECE4450J IntroML Final Project  |  Selective Image Classification under Corruption',
                size=8.5, color=SLATE_MUTED, margin=(0, 0, 0, 0))
    add_textbox(slide, 700, 516, 224, 18, footer_right, size=8.5, bold=True,
                color=NAVY_MID, align=3, margin=(0, 0, 0, 0))


def add_card(slide, x, y, w, h, title: str, lines: list[tuple[str, bool]],
             accent=NAVY_MID, fill=CARD_BG, title_size=11.5, body_size=9.8) -> None:
    add_rect(slide, x, y, w, h, fill=fill, line=BORDER, line_pt=0.9, rounded=True)
    add_rect(slide, x, y + 6, 4.0, h - 12, fill=accent, line=None)
    add_textbox(slide, x + 12, y + 7, w - 20, 22, title, size=title_size, bold=True,
                color=NAVY if accent != TEAL else TEAL_DARK, margin=(0, 0, 0, 0))
    tb = slide.Shapes.AddTextbox(1, x + 12, y + 29, w - 20, h - 35)
    tf = tb.TextFrame
    tf.WordWrap = -1
    tf.MarginLeft = tf.MarginRight = tf.MarginTop = tf.MarginBottom = 0
    tr = tf.TextRange
    full_text = '\r'.join(line for line, _ in lines)
    tr.Text = full_text
    pos = 1
    for idx, (line, is_bold) in enumerate(lines):
        length = len(line)
        seg = tr.Characters(pos, length)
        seg.Font.Name = 'Segoe UI'
        seg.Font.Size = body_size
        seg.Font.Bold = -1 if is_bold else 0
        seg.Font.Color.RGB = SLATE_DARK if is_bold else SLATE_MUTED if line.startswith('(') else SLATE_DARK
        seg.ParagraphFormat.SpaceAfter = 4
        pos += length + 1


def add_kpi_card(slide, x, y, w, h, val: str, title: str, sub: str, accent=TEAL, fill=TEAL_BG) -> None:
    add_rect(slide, x, y, w, h, fill=fill, line=accent, line_pt=1.0, rounded=True)
    add_textbox(slide, x + 6, y + 6, w - 12, 30, val, size=20.0, bold=True, color=accent, align=2, margin=(0, 0, 0, 0))
    add_textbox(slide, x + 6, y + 36, w - 12, 18, title, size=9.8, bold=True, color=NAVY, align=2, margin=(0, 0, 0, 0))
    if sub:
        add_textbox(slide, x + 6, y + 53, w - 12, h - 57, sub, size=8.3, color=SLATE_MUTED, align=2, margin=(0, 0, 0, 0))


def add_image_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float, border=True):
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    draw_w = iw * scale
    draw_h = ih * scale
    px = x + (max_w - draw_w) / 2.0
    py = y + (max_h - draw_h) / 2.0
    if border:
        add_rect(slide, px - 2, py - 2, draw_w + 4, draw_h + 4, fill=WHITE, line=BORDER, line_pt=0.8)
    slide.Shapes.AddPicture(str(img_path), 0, -1, px, py, draw_w, draw_h)


def add_styled_table(slide, x, y, w, h, headers, rows, col_widths, highlight_row=None, font_size=9.3, aligns=None):
    tbl_shape = slide.Shapes.AddTable(len(rows) + 1, len(headers), x, y, w, h)
    tbl = tbl_shape.Table
    for c_idx, cw in enumerate(col_widths):
        tbl.Columns[c_idx].Width = cw
    row_h = h / float(len(rows) + 1)
    for r_idx in range(len(rows) + 1):
        tbl.Rows[r_idx].Height = row_h

    for c_idx, head in enumerate(headers):
        cell = tbl.Cell(1, c_idx + 1)
        cell.Shape.Fill.Visible = -1
        cell.Shape.Fill.Solid()
        cell.Shape.Fill.ForeColor.RGB = NAVY
        tf = cell.Shape.TextFrame
        tf.VerticalAnchor = 3
        tf.MarginLeft = tf.MarginRight = 4
        tf.MarginTop = tf.MarginBottom = 2
        tr = tf.TextRange
        tr.Text = head
        tr.Font.Name = 'Segoe UI'
        tr.Font.Size = font_size
        tr.Font.Bold = -1
        tr.Font.Color.RGB = WHITE
        tr.ParagraphFormat.Alignment = aligns[c_idx] if aligns else (1 if c_idx == 0 else 2)

    for r_idx, r_data in enumerate(rows):
        is_hi = (highlight_row is not None and r_idx == highlight_row)
        bg = TEAL_BG if is_hi else (WHITE if r_idx % 2 == 0 else ZEBRA_BG)
        for c_idx, val in enumerate(r_data):
            cell = tbl.Cell(r_idx + 2, c_idx + 1)
            cell.Shape.Fill.Visible = -1
            cell.Shape.Fill.Solid()
            cell.Shape.Fill.ForeColor.RGB = bg
            tf = cell.Shape.TextFrame
            tf.VerticalAnchor = 3
            tf.MarginLeft = tf.MarginRight = 4
            tf.MarginTop = tf.MarginBottom = 2
            tr = tf.TextRange
            tr.Text = str(val)
            tr.Font.Name = 'Segoe UI'
            tr.Font.Size = font_size
            tr.Font.Bold = -1 if is_hi or (c_idx == 0 and is_hi) else 0
            tr.Font.Color.RGB = TEAL_DARK if is_hi else SLATE_DARK
            tr.ParagraphFormat.Alignment = aligns[c_idx] if aligns else (1 if c_idx == 0 else 2)
    return tbl_shape


def build_deck(output: Path = OUT_PPTX):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')

    ppt_app = win32com.client.DispatchEx('PowerPoint.Application')
    ppt_app.Visible = 1
    prs = ppt_app.Presentations.Add()
    prs.PageSetup.SlideWidth = SLIDE_W
    prs.PageSetup.SlideHeight = SLIDE_H

    def new_slide(hidden: bool = False):
        sl = prs.Slides.Add(prs.Slides.Count + 1, 12)  # ppLayoutBlank
        if hidden:
            sl.SlideShowTransition.Hidden = -1
        return sl

    # -----------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # -----------------------------------------------------------------------
    s1 = new_slide()
    add_rect(s1, 0, 0, SLIDE_W, SLIDE_H, fill=NAVY, line=None)
    add_rect(s1, 0, 355, SLIDE_W, SLIDE_H - 355, fill=WHITE, line=None)
    add_rect(s1, 0, 351, SLIDE_W, 5, fill=TEAL, line=None)

    add_textbox(s1, 48, 36, 864, 24, 'ECE4450J INTRO TO MACHINE LEARNING  |  FINAL PROJECT PRESENTATION (2026-12-08)',
                size=10.5, bold=True, color=rgb(110, 231, 183), margin=(0, 0, 0, 0))
    add_textbox(s1, 48, 78, 864, 118,
                'Selective Image Classification under Corruption:\nClean-APR and SIRC-Norm for Corruption-Robust Selective Prediction',
                size=27.0, bold=True, color=WHITE, margin=(0, 0, 0, 0))
    add_textbox(s1, 48, 206, 864, 52,
                'Diagnosing the Mixed-Label Noise Bottleneck of SURE and Surpassing 3x Deep Ensembles in a Single 1x Pass via Clean Spectral Recombination + Feature-Norm Gating',
                size=13.0, color=rgb(203, 213, 225), margin=(0, 0, 0, 0))
    add_textbox(s1, 48, 276, 864, 48,
                'Team: Lin Duo (524370910195)  |  Shao Ziheng (524370910255)\nBackbone: ResNet-18 on Clean CIFAR-10 (38,992 / 3,901) | 12 Historical + 12 Unseen Blind CIFAR-10-C Shifts (5 Seeds)',
                size=11.0, bold=False, color=rgb(226, 232, 240), margin=(0, 0, 0, 0))

    add_kpi_card(s1, 48, 378, 204, 126, '79.34%', 'Hist 12-C Acc (Blind: 80.51%)', '+5.18 pp vs 3x Ens (Blind +4.24 pp)\n+13.50 pp on GN-3 vs Orig. SURE', accent=TEAL, fill=TEAL_BG)
    add_kpi_card(s1, 268, 378, 204, 126, '16.46%', 'Hist risk@90 (Blind: 15.10%)', '-5.56 pp vs 3x Ens (Blind -4.72 pp)\n-3.71 pp vs SURE (Blind -2.23 pp)', accent=BLUE, fill=BLUE_BG)
    add_kpi_card(s1, 488, 378, 204, 126, '2.912 ms', 'GPU Batch-1 Latency (1x)', '2.42x Faster than 3x Ensemble\n3.14x Throughput (7,091 img/s)', accent=NAVY_MID, fill=CARD_BG)
    add_kpi_card(s1, 708, 378, 204, 126, '0.0 Diff', 'Zero-Trust Audits (Hist+Blind)', '195 Hist + 360 Blind + 750 R28 Rows\n196,575 Calls | Clean SHA-256', accent=AMBER, fill=AMBER_BG)
    set_notes(s1, '[Lin Duo | 0:00-0:25] Hello everyone. For Track B3 selective image classification under corruption, deployment asks a concrete question: can a single 1x forward-pass ResNet-18 match or beat a 3x Deep Ensemble when input images are corrupted? Across five matched seeds, our clean-trained Clean-APR plus SIRC-Norm reaches 79.34% accuracy and 16.46% risk@90 on 12 historical shifts, holds 80.51% accuracy and 15.10% risk@90 on 12 unseen blind shifts, and runs 2.42x faster at 2.912 ms per image with zero audit discrepancy.')

    # -----------------------------------------------------------------------
    # SLIDE 2: Problem, Motivation & Zero-Leakage Protocol
    # -----------------------------------------------------------------------
    s2 = new_slide()
    add_header(s2, '01 PROBLEM, MOTIVATION & PROTOCOL',
               'Why Accuracy Fails Alone Under Shift & Our Clean-Only Protocol', 'Slide 2 / 11')
    add_kpi_card(s2, 36, 80, 284, 76, '48.92%', 'Plain ResNet-18 (1x) GN-3 @hc95', '11,879 / 24,283 confident preds wrong', accent=RED, fill=RED_BG)
    add_kpi_card(s2, 338, 80, 284, 76, '40.83%', '3x Deep Ensemble GN-3 @hc95', '6,679 / 16,357 wrong despite 3x cost', accent=AMBER, fill=AMBER_BG)
    add_kpi_card(s2, 640, 80, 284, 76, '11.70%', 'SURE-APR + SIRC-Norm (1x) @hc95', 'Halves Orig. SURE (22.73%): 1,386 / 11,848', accent=TEAL, fill=TEAL_BG)

    add_card(s2, 36, 166, 434, 240, 'Selective Classification & Track B3 Objective', [
        ('1. Beyond Plain Top-1 Accuracy:', True),
        ('   - Model outputs both class y_hat and selective risk score R(x)', False),
        ('     so uncertain corrupted inputs can abstain rather than fail.', False),
        ('   - On Gaussian Noise 3, plain ResNet-18 makes 48.92% errors even', False),
        ('     above 95% confidence (MSP) — unsafe for deployment.', True),
        ('2. Core Track B3 Evaluation Dimensions:', True),
        ('   - Accuracy, risk@90 (error rate among top-90% kept predictions),', False),
        ('     Error AUROC (ranking separation), and ECE-15 calibration.', False),
    ], accent=BLUE, fill=BLUE_BG, body_size=9.5)

    add_card(s2, 490, 166, 434, 240, 'Zero-Leakage Splits & Clean-Only Discipline', [
        ('1. Near-Duplicate Isolation Before Splitting:', True),
        ('   - 50,000 raw CIFAR-10 train images clustered via pHash + dHash', False),
        ('     (88.9% similarity) so near-duplicates never cross splits.', False),
        ('   - Clean Train: 38,992  |  Clean Val: 3,901  |  Remainder isolated.', True),
        ('2. Strictly Clean Training & Frozen Gates:', True),
        ('   - Zero corruption pixels, noise priors, or test labels in training.', False),
        ('   - Five matched seeds (142, 242, 342, 442, 542), 200 epochs each;', False),
        ('     SIRC-Norm gate (a, b) frozen strictly on the 3,901 Clean Val set.', False),
    ], accent=NAVY_MID, fill=CARD_BG, body_size=9.5)

    add_card(s2, 36, 416, 888, 88, 'Two-Tier CIFAR-10-C Benchmark (5 Seeds, 1.25M Test Events, SHA-256 Bound)', [
        ('Historical Diagnostic 12-C: gaussian_noise, motion_blur, fog, jpeg_compression (severities 1, 3, 5) — guided failure diagnosis & phase promotion.', False),
        ('Confirmatory Blind 12-C (Single-Shot): shot_noise, defocus_blur, frost, elastic_transform — evaluated ONCE on frozen weights & gates (0 retraining).', True),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.3, body_size=9.2)
    set_notes(s2, '[Lin Duo | 0:25-1:00] Why does standard accuracy miss the real failure mode? Under Gaussian Noise 3, a plain single-pass ResNet-18 gets 48.92% of its >=95%-confident predictions wrong, and even a 3x Deep Ensemble still leaves 40.83% wrong. Selective classification pairs prediction y_hat with risk score R(x) so low-confidence corrupted samples abstain, scored by Accuracy, risk@90, Error AUROC, and ECE-15. To keep every gain leak-free, we first remove near-duplicates via pHash and dHash, splitting CIFAR-10 cleanly into 38,992 train and 3,901 validation images with zero corruption exposure, and verify generalization on both 12 historical shifts and a single-shot blind set of 12 unseen shifts.')

    # -----------------------------------------------------------------------
    # SLIDE 3: Baselines Progression & Original SURE Architecture
    # -----------------------------------------------------------------------
    s3 = new_slide()
    add_header(s3, '02 BASELINES & SURE ARCHITECTURE',
               'Progression of Baselines: Plain ResNet-18, 3x Ensemble & SURE Architecture', 'Slide 3 / 11')

    add_styled_table(
        s3, 36, 76, 888, 112,
        ['Baseline (5 Seeds)', 'Passes', 'Hist Acc', 'risk@90', 'ECE-15', 'Batch-1', 'Mechanism / Diagnostic Role'],
        [
            ['Plain ResNet-18 (r16_msp)', '1x', '72.63%', '23.59%', '18.77%', '2.737 ms', 'Silent overconfidence under shift (48.92% GN-3 hc95)'],
            ['B3 3x Deep Ensemble', '3x', '74.17%', '22.02%', '12.52%', '7.058 ms', 'Fixed-ans B-A=-0.72 pp (14.1% disagr. vs 0.37% unan.); 2.58x cost'],
            ['Orig. SURE (CVPR 2024)', '1x', '75.81%', '20.17%', '8.13%', '2.935 ms', 'Strong SOTA stack, yet collapses on GN-3 (36.63% Acc, 61.13% r90)'],
        ],
        [172, 50, 66, 66, 64, 70, 400], font_size=8.6
    )

    add_image_fit(s3, ASSETS / 'r27-sure-architecture-en.png', 36, 212, 888, 294, border=True)
    set_notes(s3, '[Lin Duo | 1:00-1:40] Look at the baseline progression in the table. Plain ResNet-18 gives 72.63% shifted accuracy and 23.59% risk@90. The course B3 3x Deep Ensemble drops risk@90 to 22.02%; in our fixed-answer mechanism check (seeds 42-44), ensemble confidence alone cuts risk by 0.7225 pp by filtering 14.12% of member-disagreement errors, yet catches only 0.37% of unanimous errors and costs 7.058 ms per image. Turning to the single-pass literature SOTA, Original SURE (CVPR 2024) combines RegMixup, a Cosine Classifier, Correctness Ranking Loss, SAM, and SWA to hit 75.81% accuracy and 8.13% ECE. Look at the architecture diagram below: we pinpoint two surgical interfaces — highlighted in red on Branch B RegMixup, and in green on the pre-head feature norm dropped by the Cosine head.')

    # -----------------------------------------------------------------------
    # SLIDE 4: Bottleneck Diagnosis: Mixed Images/Labels & Gaussian Noise
    # -----------------------------------------------------------------------
    s4 = new_slide()
    add_header(s4, '03 BOTTLENECK DIAGNOSIS',
               'Why Mixed Images & Soft Labels Hurt Gaussian Noise: The SURE Paradox', 'Slide 4 / 11')

    add_card(s4, 36, 80, 434, 114, 'Bottleneck 1: RegMixup Pixel + Soft-Label Blending', [
        ('lam*x_i + (1-lam)*x_p, lam~Beta(10,10) blurs local edges -> helps Motion Blur 5 (74.85% vs 66.99% Ens).', False),
        ('Yet pixel smoothing suppresses high-frequency robustness & teaches soft-target ambiguity -> Gaussian Noise 3 collapses to 36.63% Acc / 61.13% risk@90 (below Plain MSP 38.42%!).', True),
    ], accent=RED, fill=RED_BG, title_size=10.4, body_size=8.7)

    add_card(s4, 490, 80, 434, 114, 'Bottleneck 2: Cosine Head Discards Radial Norm', [
        ('SURE replaces the linear head with CosineClassifier(scale=8.0), L2-normalizing pre-head feature h(x) and weights W.', False),
        ('Feature magnitude ||h(x)||_2 shrinks under distribution shift; discarding it hides an extra clean-shift risk signal accessible with zero extra passes.', True),
    ], accent=AMBER, fill=AMBER_BG, title_size=10.4, body_size=8.7)

    add_image_fit(s4, ASSETS / 'r27-sure-paradox-en.png', 48, 200, 864, 306, border=True)
    set_notes(s4, '[Lin Duo | 1:40-2:25] This reveals a striking paradox inside Original SURE across five seeds. On Motion Blur 5 (left), SURE outperforms the 3x Ensemble by +7.86 pp (74.85% vs 66.99%) because RegMixup pixel interpolation acts like spatial smoothing. Yet on Gaussian Noise 3 (right), that exact same recipe collapses: accuracy drops to 36.63% and risk@90 worsens to 61.13%, actually losing to plain single-model MSP! Linear pixel and soft-label mixing distorts clean foreground semantics without forcing invariance to high-frequency amplitude perturbations. At the same time, SURE cosine normalization discards pre-head norm ||h(x)||_2 — leaving valuable shift magnitude unused.')

    # -----------------------------------------------------------------------
    # SLIDE 5: Proposed Fixes: M1 Clean-APR + M2 SIRC-Norm
    # -----------------------------------------------------------------------
    s5 = new_slide()
    add_header(s5, '04 OUR METHOD (ROUND 27)',
               'Clean-APR Spectral Mixing & Zero-Pass Feature-Norm Gating', 'Slide 5 / 11')

    add_image_fit(s5, ASSETS / 'r27-regmixup-vs-apr-en.png', 36, 78, 420, 148, border=True)

    add_card(s5, 468, 78, 456, 152, 'Two Surgical Upgrades (0 Extra Passes, 0 Corruption Data)', [
        ('M1 Clean-APR (Train, 50% Aux): 2D rfft2 mixes clean amplitudes while keeping Phase P(x_i) & label y_i (16.57h vs 16.72h SURE).', True),
        ('M2 SIRC-Norm (Test, 1x Pass): Scales (1-MSP) by Clean-Val ||h(x)||_2 gate (a=1/s, b=mu-s); top-1 & ECE unchanged.', True),
        ('Auto-Gating & Scope: Dormant on clean images, activates under heavy shift (rejected M3 speedup ablation -> App. A4).', False),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.0, body_size=8.3)

    add_image_fit(s5, ASSETS / 'r27-method-diagram-en.png', 36, 236, 888, 270, border=True)
    set_notes(s5, '[Lin Duo | 2:25-3:15] Here is our targeted fix. Look at the real CIFAR-10 truck #50089 at top-left: RegMixup ghosts two images with soft labels, whereas M1 Clean-APR transforms inputs via 2D real-FFT, linearly mixes only the amplitude spectra with a clean batch partner, and keeps the object exact phase P(x_i) and hard label y_i intact. In training (diagram bottom-top), replacing half of RegMixup with Clean-APR adds zero extra forward passes (16.57 hours vs 16.72 for SURE). At test time (bottom), M2 SIRC-Norm reads the pre-head norm s2 = ||h(x)||_2 from that same 1x forward pass using a gate (a, b) frozen on the 3,901 Clean Val set. I will now hand over to Shao Ziheng for the five-seed results and visual case analysis.')

    # -----------------------------------------------------------------------
    # SLIDE 6: Main 5-Seed Quantitative Results (Historical & Blind)
    # -----------------------------------------------------------------------
    s6 = new_slide()
    add_header(s6, '05 MAIN 5-SEED RESULTS',
               'Five-Seed Generalization on Historical Diagnostic & Unseen Blind Shifts', 'Slide 6 / 11')

    add_styled_table(
        s6, 36, 82, 460, 184,
        ['Method', 'Hist Acc / r90', 'H-AUC', 'Blind Acc / r90', 'B-AUC'],
        [
            ['r16_msp (1x)', '72.63%/23.59%', '0.8217', '74.74%/21.31%', '0.8361'],
            ['r16_ens (3x)', '74.17%/22.02%', '0.8333', '76.28%/19.82%', '0.8476'],
            ['r16_sure (1x)', '75.81%/20.17%', '0.8621', '78.39%/17.33%', '0.8790'],
            ['apr_msp (1x)', '79.34%/16.48%', '0.8767', '80.51%/15.12%', '0.8877'],
            ['apr_sirc (1x)', '79.34%/16.46%', '0.8788', '80.51%/15.10%', '0.8894'],
        ],
        [102, 108, 64, 122, 64], highlight_row=4, font_size=8.3
    )

    add_card(s6, 36, 286, 460, 218, 'Paired Stratified Bootstrap CIs (600k Hist + 600k Blind)', [
        ('1. Historical 12-C (ECE-15: 12.52% Ens / 8.13% SURE -> 6.73%):', True),
        ('   - risk@90: -5.56 pp vs Ens [-5.73, -5.39] | -3.71 pp vs SURE [-3.84, -3.59]', True),
        ('   - AUROC: +0.0455 vs Ens | +0.0168 vs SURE | SIRC adds +0.00210', False),
        ('2. Confirmatory Single-Shot Blind 12-C (Zero Retrain, ECE 5.71%):', True),
        ('   - risk@90: -4.72 pp vs Ens [-4.88, -4.57] | -2.23 pp vs SURE [-2.35, -2.11]', True),
        ('   - SIRC-Norm adds +0.00170 AUROC [+0.00125, +0.00212] on unseen shifts.', False),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.1, body_size=8.4)

    add_image_fit(s6, ASSETS / 'r27-corruption-comparison.png', 506, 82, 418, 318, border=True)
    add_card(s6, 506, 408, 418, 96, 'Per-Condition Gains Across Severities 1 -> 5', [
        ('GN-3 gains +13.50 pp Acc / -14.62 pp r90 vs SURE; MB-5 rises to 78.98% (from 74.85%); Fog-5 reaches 82.08%.', False),
        ('Beats 3x Ens in risk@90 on 12/12 Hist & 12/12 Blind; beats Orig. SURE on 11/12 Hist & 9/12 Blind (App. A2/A6).', True),
    ], accent=BLUE, fill=BLUE_BG, title_size=9.8, body_size=8.3)
    set_notes(s6, '[Shao Ziheng | 3:15-4:00] Thank you. Across all 5 matched seeds, SURE-APR + SIRC-Norm advances every B3 metric in a single pass. On the historical 12 conditions (600,000 events), macro accuracy climbs from 74.17% Ensemble and 75.81% SURE to 79.34%, ECE-15 drops to 6.73%, and risk@90 improves by 5.56 pp over Ensemble and 3.71 pp over SURE. Crucially, to rule out overfitting to historical Gaussian noise, we evaluated frozen checkpoints and Clean-Val gates once on 12 completely unseen blind conditions: accuracy reaches 80.51%, risk@90 drops to 15.10% (-4.72 pp vs Ensemble, -2.23 pp vs SURE), and we win all 12 conditions against the 3x Ensemble on both sets.')

    # -----------------------------------------------------------------------
    # SLIDE 7: 2x2 Component Ablation & High-Confidence Safety
    # -----------------------------------------------------------------------
    s7 = new_slide()
    add_header(s7, '06 COMPONENT ABLATION & SAFETY',
               'Decoupling M1 Clean-APR vs M2 SIRC-Norm & High-Confidence Error Suppression', 'Slide 7 / 11')

    add_styled_table(
        s7, 36, 80, 888, 162,
        ['2x2 Ablation Variant (5 Seeds)', 'Clean Acc', 'Hist Acc / r90', 'Hist AUROC', 'Blind Acc / r90', 'Blind AUROC', 'GN-3 Acc / hc95 Err'],
        [
            ['Orig. SURE + MSP', '95.80%', '75.81% / 20.17%', '0.86205', '78.39% / 17.33%', '0.87898', '36.63% / 22.73%'],
            ['Orig. SURE + SIRC-Norm (M2)', '95.80%', '75.81% / 20.10%', '0.86491', '78.39% / 17.28%', '0.88124', '36.63% / 22.73%'],
            ['SURE-APR + MSP (M1 only)', '95.63%', '79.34% / 16.48%', '0.87671', '80.51% / 15.12%', '0.88766', '50.13% / 11.70%'],
            ['SURE-APR + SIRC-Norm (M1+M2)', '95.63%', '79.34% / 16.46%', '0.87881', '80.51% / 15.10%', '0.88937', '50.13% / 11.70%'],
        ],
        [218, 70, 120, 84, 120, 84, 192], highlight_row=3, font_size=8.7
    )

    add_card(s7, 36, 272, 434, 232, 'Clean-APR vs SIRC-Norm: Orthogonal Contributions', [
        ('1. M1 Clean-APR Drives Accuracy & Calibration:', True),
        ('   - +13.50 pp GN-3 Acc, -3.70 pp Hist r90, ECE 8.13% -> 6.73%.', False),
        ('2. M2 SIRC-Norm (0 Extra Passes, 24/24 Shift AURC Wins):', True),
        ('   - Boosts AUROC on BOTH Orig. SURE (+0.00286/+0.00226) and', False),
        ('     SURE-APR (+0.00210 Hist / +0.00170 Blind); 24/24 AURC wins.', False),
        ('   - Auto-scales with severity: GN-5 +0.00875, Shot-5 +0.00714,', True),
        ('     Frost-5 +0.00393 AUROC (compensating M1 only weak shift).', False),
        ('   - 3-4x larger risk@80 vs risk@90 gain (Shot-3 -0.373 pp, GN-3', False),
        ('     -0.257 pp); beats Centroid & PCA residual (see App. A1).', False),
    ], accent=TEAL, fill=TEAL_BG, body_size=8.6)

    add_card(s7, 490, 272, 434, 232, 'High-Confidence Error Suppression (5-Seed Totals)', [
        ('1. Historical 12-C (600,000 test events):', True),
        ('   - @ MSP >= 0.99: MSP 8.13% -> Ens 3.86% -> SURE 0.174% -> Ours 0.169%', False),
        ('   - @ MSP >= 0.95: MSP 13.60% -> Ens 7.80% -> SURE 2.14% -> Ours 1.94%', True),
        ('     (331,091 confident calls accepted vs 303,324 SURE, fewer errors).', False),
        ('2. Gaussian Noise 3 (50,000 events @ MSP >= 0.95):', True),
        ('   - Confident volume expands 7,089 -> 11,848 while errors drop (1,611 ->', False),
        ('     1,386), cutting hc95 error rate nearly in half: 22.73% -> 11.70%!', True),
    ], accent=BLUE, fill=BLUE_BG, body_size=9.2)
    set_notes(s7, '[Shao Ziheng | 4:00-4:40] Our complete 2x2 ablation separates what each module buys. Comparing rows 1 vs 3, M1 Clean-APR drives the accuracy leap (+13.50 pp on GN-3), cuts ECE-15, and slashes >=95% confident silent errors on GN-3 from 22.73% down to 11.70% even as confident acceptance grows from 7,089 to 11,848 predictions. Comparing rows 1 vs 2 and 3 vs 4, M2 SIRC-Norm achieves 24 out of 24 shift AURC wins on both Original SURE and SURE-APR without extra forward passes. Crucially, its norm gate scales with corruption severity — adding +0.00875 AUROC on GN-5, +0.00714 on Shot-5, and +0.00393 on Frost-5 — and delivers 3 to 4 times larger risk reductions at risk@80 (Shot-3 -0.373 pp, GN-3 -0.257 pp) than at risk@90, outperforming Centroid and PCA residuals in Appendix A1.')

    # -----------------------------------------------------------------------
    # SLIDE 8: Qualitative Visual Analysis (Real Image Case Study)
    # -----------------------------------------------------------------------
    s8 = new_slide()
    add_header(s8, '07 QUALITATIVE VISUAL ANALYSIS',
               'Real Seed-142 Image Analysis: Where M1 Corrects Predictions & M2 Flags Risk', 'Slide 8 / 11')

    add_image_fit(s8, ASSETS / 'r27-corruption-cases-en.png', 48, 78, 864, 304, border=True)

    add_card(s8, 36, 390, 284, 116, '#50089 GN-3: M1 Recovers Label', [
        ('Plain MSP predicts frog (99.3% [ERR]);', False),
        ('Orig. SURE still fails: frog (74.7%).', False),
        ('SURE-APR restores phase cues ->', True),
        ('truck (98.0% [OK], risk pct 15.5%).', True),
    ], accent=TEAL, fill=TEAL_BG, title_size=9.9, body_size=8.6)

    add_card(s8, 338, 390, 284, 116, '#50028 GN-3: M2 Rejects Failure', [
        ('Severe noise defeats all models:', False),
        ('MSP trusts frog at 96.5% (42.4% pct);', False),
        ('SIRC-Norm ranks ||h||_2 + MSP at', True),
        ('96.1% risk pct -> REJECT (@90%).', True),
    ], accent=RED, fill=RED_BG, title_size=9.9, body_size=8.6)

    add_card(s8, 640, 390, 284, 116, '#50003 & #50026: Clean & Blur Safe', [
        ('Clean #50003: airplane 98.3% [OK].', False),
        ('Motion Blur 5 #50026: Plain MSP picks', False),
        ('cat (91.8% [ERR]), Ours hits deer', True),
        ('93.0% [OK] (78.98% MB-5 vs 74.85% SURE).', False),
    ], accent=BLUE, fill=BLUE_BG, title_size=9.9, body_size=8.6)
    set_notes(s8, '[Shao Ziheng | 4:40-5:20] Looking at real seed-142 CIFAR-10-C test images makes both mechanisms tangible. On #50089 under Gaussian Noise 3, plain MSP confidently misclassifies a truck as a frog at 99.3%, and Original SURE also fails at 74.7%. Our M1 Clean-APR preserves spatial phase during training and cleanly recovers truck at 98.0% confidence. Next on #50028, when heavy noise corrupts the object beyond all models, plain MSP silently accepts the wrong frog prediction, while M2 SIRC-Norm detects the shrunken feature norm, pushes #50028 into the 96.1% risk percentile, and triggers rejection at 90% coverage — all while preserving clean accuracy (#50003) and sharpening Motion Blur 5 (#50026, 93.0% deer).')

    # -----------------------------------------------------------------------
    # SLIDE 9: GPU Latency, Pareto Frontier & M3 Ablation
    # -----------------------------------------------------------------------
    s9 = new_slide()
    add_header(s9, '08 GPU EFFICIENCY PARETO',
               'Unified GPU Timing: 2.42x Faster Latency & 3.14x Throughput vs 3x Ensemble', 'Slide 9 / 11')

    add_image_fit(s9, ASSETS / 'r27-latency-pareto.png', 48, 78, 864, 344, border=True)

    add_card(s9, 36, 428, 286, 78, 'Single-Image Latency (Batch 1)', [
        ('2.912 ms vs 7.058 ms (3x Ensemble)', True),
        ('Paired diff: -4.1460 ms (-58.74%, 2.42x).', False),
        ('vs Orig. SURE (2.935 ms): -0.0230 ms (CI crosses 0).', False),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.0, body_size=8.7)

    add_card(s9, 337, 428, 286, 78, 'Throughput & Memory (Batch 128)', [
        ('7,091.4 img/s vs 2,256.0 img/s (3.14x)', True),
        ('Batch-128: 17.487 ms vs 54.964 ms (RTX 5070 Ti).', False),
        ('Peak GPU RAM: 463.6 MiB vs 518.6 MiB.', False),
    ], accent=BLUE, fill=BLUE_BG, title_size=10.0, body_size=8.7)

    add_card(s9, 638, 428, 286, 78, 'M2 Gate Overhead & Train Budget', [
        ('M2 SIRC-Norm Cost: +0.087 ms (Batch 1)', True),
        ('5-Seed Train: 16.57h vs 16.72h Orig. SURE.', False),
        ('Rejected M3 speedup (-37.8%) -> App. A4.', False),
    ], accent=AMBER, fill=AMBER_BG, title_size=10.0, body_size=8.7)
    set_notes(s9, '[Shao Ziheng | 5:20-5:55] On deployment speed, every timing figure follows a unified CPU-to-CPU float32 contract on an RTX 5070 Ti across 196,575 requests. SURE-APR + SIRC-Norm dominates the Pareto frontier: Batch-1 latency drops 58.74% from 7.058 ms to 2.912 ms (2.42x faster than the 3x Ensemble), adding only 0.087 ms over SURE-APR MSP and matching Original SURE (2.935 ms), while Batch-128 throughput jumps 3.14x to 7,091 images per second. Offline 5-seed training stays matched at 16.57 hours vs 16.72 for SURE, with our rejected M3 speedup ablation archived in Appendix A4.')

    # -----------------------------------------------------------------------
    # SLIDE 10: Limitations, Boundaries & Zero-Diff Audits
    # -----------------------------------------------------------------------
    s10 = new_slide()
    add_header(s10, '09 LIMITATIONS & AUDIT',
               'Honest Trade-Offs, Physical Failure Boundaries & Zero-Diff Audits', 'Slide 10 / 11')

    add_card(s10, 36, 84, 434, 198, '1. Minor Clean Trade-Off & Frost-5 Caveat', [
        ('Clean CIFAR-10: 95.634% vs 95.800% Orig. SURE (-0.166 pp).', False),
        ('Clean risk@90: 1.089% vs 1.013% (CI crosses zero), while Clean ECE-15 improves (0.936% -> 0.827%) and still beats 3x Ens (95.548%, 1.207%).', False),
        ('Blind frost-5: Orig. SURE has lower risk@90 (19.67% vs 20.35%), though SURE-APR + SIRC-Norm still achieves higher AUROC (0.8707 vs 0.8655).', True),
    ], accent=AMBER, fill=AMBER_BG, body_size=9.3)

    add_card(s10, 490, 84, 434, 198, '2. Extreme-Noise Phase Limit & Threshold Scope', [
        ('Phase Destruction Boundary (gaussian_noise-5): heavy noise destroys spatial phase, capping Acc at 35.25% & risk@90 at 62.56% (still +8.88 pp vs 3x Ens).', False),
        ('SIRC-Norm updates continuous risk R_SIRC(x) without altering raw logits or MSP; deploying a fixed cutoff still requires Clean/Shift threshold validation.', True),
    ], accent=RED, fill=RED_BG, body_size=9.3)

    add_card(s10, 36, 298, 434, 206, '3. Scope & Round 28 Orthogonal Post-Hoc Check', [
        ('Evaluated on ResNet-18 across Clean + 8 of 15 CIFAR-10-C corruptions (other backbones/real-world datasets remain future work).', False),
        ('Round 28 (App. A7) tested SURE+ (2026) contrast + Clean-Val TempScale & PCA residual: improves global AURC (0.0805) & GN-3 AUROC (0.801), yet T*<1 hurts shifted ECE (8.35%) & worsens risk@90 (16.81%) -> kept as negative/ablation.', True),
    ], accent=NAVY_MID, fill=CARD_BG, body_size=9.1)

    add_card(s10, 490, 298, 434, 206, '4. Independent Zero-Trust Audits (All 0.0 Diff)', [
        ('Clean-Only Provenance: all 25 checkpoints pass split & init SHA-256.', False),
        ('Historical Audit (195 rows): raw best.pt replay -> 0.0 max float diff.', False),
        ('Blind Audit (360 rows) & Round 28 Audit (750 rows): 0.0 max diff (PASS).', True),
        ('Timing Audit: all 196,575 RTX 5070 Ti requests re-aggregated -> 0.0 diff.', False),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.3)
    set_notes(s10, '[Shao Ziheng | 5:55-6:25] Before wrapping up, we highlight four honest boundaries. First, clean accuracy slips by 0.166 pp vs Original SURE (though still ahead of 3x Ensemble), and on blind frost-5 Original SURE retains a slightly lower risk@90 despite our higher AUROC. Second, when gaussian_noise-5 destroys phase geometry itself, accuracy caps at 35.25%, and SIRC-Norm alters risk ranking rather than hard logit thresholds. Third, our 5-seed proof covers ResNet-18 on 8 corruptions; our Round 28 post-hoc check (Appendix A7) also explains why Clean-Val Temperature Scaling plus PCA residuals was NOT promoted over SIRC-Norm. Fourth, every single row across Historical, Blind, Round 28, and Timing is independently audited to 0.0 difference.')

    # -----------------------------------------------------------------------
    # SLIDE 11: Summary & Q&A Method Overview (Anchor Slide for Q&A)
    # -----------------------------------------------------------------------
    s11 = new_slide()
    add_header(s11, '10 SUMMARY & Q&A OVERVIEW',
               'Method-at-a-Glance & Verified Takeaways (Q&A Quick Reference)', 'Slide 11 / 11')

    add_card(s11, 36, 82, 284, 334, '1. Why Prior Baselines Stalled', [
        ('Plain ResNet-18 (1x):', True),
        ('  72.63% Hist Acc | 48.92% GN-3 hc95.', False),
        ('Course B3 3x Deep Ensemble:', True),
        ('  Catches 14.12% disagreement errors', False),
        ('  but only 0.37% unanimous blind spots;', False),
        ('  pays 7.058 ms (2.58x) GPU latency.', False),
        ('Original SURE (CVPR 2024, 1x):', True),
        ('  RegMixup aids blur (74.85% MB-5)', False),
        ('  yet collapses on GN-3 (36.63% Acc);', False),
        ('  Cosine head drops norm ||h(x)||_2.', False),
    ], accent=NAVY_MID, fill=CARD_BG, title_size=10.8, body_size=9.7)

    add_card(s11, 338, 82, 284, 334, '2. Our Two Zero-Pass Fixes', [
        ('M1 Clean-APR (Train, 50% Aux):', True),
        ('  Mix 2D FFT amplitudes (1-a)|F_i|+a|F_p|;', False),
        ('  preserve exact Phase P(x_i) & label y_i.', False),
        ('  0 corruption data, 0 extra fwds (16.57h).', False),
        ('  +13.50 pp GN-3 Acc | +3.53 pp Hist.', True),
        ('M2 SIRC-Norm (Test, 1x Pass):', True),
        ('  R = max(1-MSP,1e-12)*(1+exp(-a(s2-b)))', False),
        ('  s2 = ||h(x)||_2; (a,b) Clean-Val frozen.', False),
        ('  Top-1 unchanged; +0.00210 AUROC Hist,', False),
        ('  +0.00170 AUROC Blind at 2.912 ms.', True),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.8, body_size=9.6)

    add_card(s11, 640, 82, 284, 334, '3. 5-Seed Impact & Audits', [
        ('Historical 12-C (600k Events):', True),
        ('  79.34% Acc | 16.46% r90 (-5.56 Ens)', False),
        ('  0.8788 AUROC | 6.73% ECE | 11.7% hc95', False),
        ('Confirmatory Blind 12-C (Unseen):', True),
        ('  80.51% Acc | 15.10% r90 (-4.72 Ens)', False),
        ('  0.8894 AUROC | 5.71% ECE (0 retrain)', False),
        ('RTX 5070 Ti & Zero-Diff Audits:', True),
        ('  2.912 ms (2.42x) | 7,091 img/s (3.14x)', False),
        ('  Hist (195) + Blind (360) + R28 (750)', False),
        ('  + 196k Timing Calls = 0.0 Diff (PASS).', True),
    ], accent=BLUE, fill=BLUE_BG, title_size=10.8, body_size=9.6)

    add_card(s11, 36, 424, 888, 82, 'Hidden Q&A Backup Slides (Slides 12–18 Included in presentation.pdf / Slide Show)', [
        ('[A1] SIRC-Norm vs Rejected Centroid  |  [A2] Complete Historical 12-C Table  |  [A3] B3 Fixed-Answer Decomposition (B - A)', False),
        ('[A4] Negative Diagnostics (R18-26 & M3 LookSAM)  |  [A5] Compute & 196k Timing Audit  |  [A6] Blind 12-C Breakdown  |  [A7] SURE+ & Round 28', False),
    ], accent=AMBER, fill=AMBER_BG, title_size=10.0, body_size=8.8)
    set_notes(s11, '[Shao Ziheng | 6:25-7:00] To leave a clear one-page anchor for Q&A: Standard ensembles catch only 0.37% of unanimous errors at 3x cost, while Original SURE collapses on Gaussian noise because RegMixup mixes pixels with soft labels and Cosine normalization discards ||h(x)||_2. Our Clean-APR fixes high-frequency generalization in training with zero corruption exposure, and SIRC-Norm recovers radial shift risk in the exact same 2.912 ms pass — delivering 79.34% Historical and 80.51% Blind accuracy while beating 3x Ensembles on every B3 metric, all verified to 0.0 diff. Thank you, and we welcome your questions on any module or backup slide A1 through A7.')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A1 (Slide 12): M2 SIRC-Norm Deep Dive & Signal Choice
    # -----------------------------------------------------------------------
    a1 = new_slide(hidden=True)
    add_header(a1, 'APPENDIX A1 (HIDDEN QA)',
               'M2 (SIRC-Norm) Deep Dive: Phase 0 Gate, Severity Scaling & Signal Choice', 'Appendix A1', is_appendix=True)

    add_styled_table(
        a1, 36, 78, 888, 148,
        ['Phase 0 Zero-Training Gate (Frozen 5-Seed R16 SURE)', 'Accuracy', 'Error AUROC', 'AURC', 'risk@90', 'Promotion Decision'],
        [
            ['Clean CIFAR-10 | SURE MSP (Ref)', '95.800%', '0.94942', '0.003304', '1.013%', 'Baseline'],
            ['Clean CIFAR-10 | SURE + SIRC-Norm', '95.800%', '0.94925', '0.003296', '1.024%', 'PASS (+AURC Gain)'],
            ['Clean CIFAR-10 | SURE + SIRC-Centroid', '95.800%', '0.94614', '0.003591', '1.038%', 'FAIL (-0.00328 AUROC)'],
            ['12-Cond Macro | SURE MSP (Ref)', '75.813%', '0.86205', '0.115773', '20.169%', 'Baseline'],
            ['12-Cond Macro | SURE + SIRC-Norm', '75.813%', '0.86491', '0.114509', '20.101%', 'PROMOTED (-0.0685 pp)'],
            ['12-Cond Macro | SURE + SIRC-Centroid', '75.813%', '0.86009', '0.116069', '20.231%', 'REJECTED (+0.0619 pp)'],
        ],
        [264, 82, 102, 98, 96, 246], highlight_row=4, font_size=8.3
    )

    add_styled_table(
        a1, 36, 234, 888, 150,
        ['SURE-APR M2 Delta (SIRC-Norm - MSP, 5 Seeds)', 'dAUROC (Sev 1 -> 3 -> 5)', 'dAURC (Sev 1 -> 3 -> 5)', 'drisk@80 (Sev 3 / 5)', 'drisk@90 (Sev 3 / 5)'],
        [
            ['Gaussian Noise (Historical)', '+0.0011 -> +0.0069 -> +0.0088', '-0.0002 -> -0.0041 -> -0.0053', '-0.257 / -0.178 pp', '-0.064 / -0.073 pp'],
            ['Shot Noise (Blind)', '+0.0008 -> +0.0060 -> +0.0071', '-0.0001 -> -0.0026 -> -0.0041', '-0.373 / -0.280 pp', '-0.133 / -0.122 pp'],
            ['Frost (Blind, cures M1 weak shift)', '+0.0001 -> +0.0010 -> +0.0039', '-0.0000 -> -0.0003 -> -0.0014', '+0.002 / -0.203 pp', '-0.047 / -0.109 pp'],
            ['Fog (Historical)', '+0.0001 -> +0.0005 -> +0.0025', '0.0000 -> -0.0000 -> -0.0005', '-0.017 / -0.085 pp', '-0.044 / -0.118 pp'],
            ['12-C Macro (Hist | Blind)', '+0.00210 | +0.00170 (22/24)', '-0.00099 | -0.00077 (24/24)', '-0.067 | -0.083 pp', '-0.015 | -0.022 pp'],
        ],
        [218, 198, 198, 138, 136], highlight_row=4, font_size=8.1
    )

    add_card(a1, 36, 392, 888, 114, 'Why SIRC-Norm Beats Centroid & PCA Residual (Q&A Takeaways)', [
        ('1. Coverage Depth (risk@80 vs risk@90): M2 flags norm-collapsed silent errors inside high-confidence zones, yielding 3-4x larger drops at risk@80 (Shot-3 -0.373 pp, GN-3 -0.257 pp) & 24/24 AURC wins while staying dormant on clean inputs.', True),
        ('2. Signal Choice (Norm vs Centroid & PCA): Centroid breaks under rigid shift (-0.00196 AUROC); PCA residual (App. A7) hurts blur/frost-5 & risk@90 (16.81% vs 16.46%); radial ||h||_2 recovers the exact dimension dropped by Cosine(8.0).', True),
    ], accent=TEAL, fill=TEAL_BG, title_size=9.7, body_size=8.6)
    set_notes(a1, '[Q&A Appendix A1] Deep dive on M2 SIRC-Norm. Top table: Phase 0 zero-training check on frozen R16 SURE shows SIRC-Norm passes both gates (-0.0685 pp risk@90, +0.00286 AUROC) while Centroid degrades both. Bottom table: on 5-seed SURE-APR, M2 wins AURC on 24/24 shifts, auto-scales with severity (GN-5 +0.00875, Shot-5 +0.00714, Frost-5 +0.00393 AUROC — directly compensating M1 only weak shift), and delivers 3-4x larger reductions at risk@80 than risk@90. One-liner vs Centroid & PCA: Centroid relies on rigid clean centers that break under shift, PCA residual (App. A7) penalizes blur/frost-5 and worsens risk@90, whereas radial ||h||_2 recovers the exact magnitude discarded by Cosine(8.0).')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A2 (Slide 13): Full 12-Condition Per-Corruption Table
    # -----------------------------------------------------------------------
    a2 = new_slide(hidden=True)
    add_header(a2, 'APPENDIX A2 (HIDDEN QA)',
               'Complete 12-Condition Per-Corruption & Severity Breakdown (5-Seed Means)', 'Appendix A2', is_appendix=True)

    add_styled_table(
        a2, 36, 78, 888, 428,
        ['Condition (Severity)', 'r16_msp (1x) Acc / r90', 'r16_ensemble (3x) Acc / r90', 'r16_sure (1x) Acc / r90', 'SURE-APR+SIRC (1x) Acc / r90 / AUROC'],
        [
            ['Clean CIFAR-10', '94.73% / 1.72%', '95.55% / 1.21%', '95.80% / 1.01%', '95.63% / 1.09% / 0.9509'],
            ['gaussian_noise-1', '79.83% / 15.58%', '81.06% / 14.09%', '79.25% / 15.81%', '85.48% / 9.36% / 0.9032'],
            ['gaussian_noise-3', '38.42% / 59.78%', '39.34% / 58.90%', '36.63% / 61.13%', '50.13% / 46.51% / 0.7821'],
            ['gaussian_noise-5', '26.11% / 73.02%', '26.37% / 72.82%', '25.69% / 72.82%', '35.25% / 62.56% / 0.7390'],
            ['motion_blur-1', '90.33% / 5.33%', '91.69% / 3.96%', '93.00% / 2.89%', '93.40% / 2.50% / 0.9377'],
            ['motion_blur-3', '73.99% / 21.62%', '76.09% / 19.25%', '81.61% / 13.44%', '84.52% / 10.68% / 0.8953'],
            ['motion_blur-5', '64.92% / 31.19%', '66.99% / 28.93%', '74.85% / 20.47%', '78.98% / 16.38% / 0.8663'],
            ['fog-1', '94.44% / 1.87%', '95.25% / 1.35%', '95.65% / 1.10%', '95.53% / 1.19% / 0.9490'],
            ['fog-3', '91.67% / 4.13%', '92.95% / 3.33%', '94.00% / 2.20%', '94.06% / 2.14% / 0.9379'],
            ['fog-5', '73.95% / 21.83%', '75.47% / 20.16%', '79.54% / 15.70%', '82.08% / 12.90% / 0.8889'],
            ['jpeg_compression-1', '86.80% / 8.52%', '88.42% / 7.03%', '89.29% / 6.16%', '90.13% / 5.48% / 0.9099'],
            ['jpeg_compression-3', '79.03% / 16.42%', '81.49% / 13.83%', '83.16% / 12.04%', '84.35% / 10.82% / 0.8801'],
            ['jpeg_compression-5', '72.02% / 23.76%', '74.84% / 20.62%', '77.07% / 18.28%', '78.24% / 17.00% / 0.8563'],
        ],
        [152, 168, 178, 172, 218], highlight_row=2, font_size=8.6
    )
    set_notes(a2, '[Q&A Appendix A2] Full 12-condition table showing exact 5-seed averages. Notice that SURE-APR + SIRC-Norm beats the 3x Deep Ensemble on ALL 12 corruption conditions in Accuracy, risk@90, and AUROC, and beats Original SURE on 11/12 conditions in risk@90 and 12/12 in AUROC.')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A3 (Slide 14): B3 Course Baseline Deep Dive
    # -----------------------------------------------------------------------
    a3 = new_slide(hidden=True)
    add_header(a3, 'APPENDIX A3 (HIDDEN QA)',
               'B3 Course Baseline Details: Fixed-Answer Analysis & Disagreement Yield', 'Appendix A3', is_appendix=True)

    add_card(a3, 36, 86, 434, 416, 'Course B3 Fixed-Answer Mechanism (Seeds 42, 43, 44)', [
        ('Experimental Construction:', True),
        ('   - A (Single Seed-42 MSP): 72.3792% Accuracy, 23.8611% risk@90,', False),
        ('     0.82395 AUROC across 12 aligned CIFAR-10-C conditions.', False),
        ('   - B (Fixed-Answer Ensemble Score): Keep each single member\'s exact', False),
        ('     argmax class prediction, only replace MSP with 3-member mean prob', False),
        ('     for that class -> 23.1435% risk@90, 0.84774 AUROC.', False),
        ('   - C (Full Ensemble Mean Probs): Ensemble voting + ensemble MSP', False),
        ('     -> 73.4475% Accuracy, 22.8222% risk@90, 0.83328 AUROC.', False),
        ('Why Fixed-Answer B Works Only Partly:', True),
        ('   - B - A = -0.7225 pp [-0.8241, -0.6203] pp (583 caught / 7 missed).', True),
        ('   - Ensemble scoring catches disagreement errors (14.12%) cleanly,', False),
        ('     leaving shared unanimous blind spots (0.37%, 84 / 22,792) untouched.', False),
    ], accent=BLUE, fill=BLUE_BG, body_size=9.7)

    add_card(a3, 490, 86, 434, 416, 'Why B3 Course Baseline Led Directly to Round 27', [
        ('Bridging Course Baselines to Literature Improvements:', True),
        ('   - Standard B3 Ensembles scale cost linearly (three backbone passes)', False),
        ('     while hitting diminishing returns on unanimous mistakes.', False),
        ('   - Single-pass Original SURE solved part of calibration & blur', False),
        ('     robustness (ECE 12.52% -> 8.13%), but introduced the Gaussian noise', False),
        ('     failure (36.63% Acc, 61.13% risk@90).', False),
        ('   - Combining Clean-APR spectral amplitude perturbation with Clean-Val', True),
        ('     SIRC-Norm directly cures the single-model bottleneck so 1x forward', False),
        ('     inference beats 3x Ensemble across every B3 metric.', False),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.7)
    set_notes(a3, '[Q&A Appendix A3] Details of the B3 course baseline fixed-answer experiment across seeds 42, 43, and 44, showing how isolating disagreement confidence motivated our single-model spectral approach.')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A4 (Slide 15): Negative Diagnostics Archive
    # -----------------------------------------------------------------------
    a4 = new_slide(hidden=True)
    add_header(a4, 'APPENDIX A4 (HIDDEN QA)',
               'Honest Record of Rejected Hypotheses: Rounds 18-26 & M3 Trade-Off', 'Appendix A4', is_appendix=True)

    add_card(a4, 36, 86, 434, 416, 'Historical Negative Diagnostics (Rounds 18-26)', [
        ('What We Tested Earlier & Retired Based on Evidence:', True),
        ('   - Post-hoc multi-layer feature fusion / complex scoring heads', False),
        ('     (Rounds 18-23): failed to beat Original SURE consistently across', False),
        ('     matched clean-val calibration without overfitting.', False),
        ('   - Multi-head disagreement surrogates / perturbed auxiliary scoring', False),
        ('     (Round 24): benchmarked runtime & reliability and showed that naive', False),
        ('     perturbation scoring adds inference latency without matching SURE.', False),
        ('Lesson Learned for Round 27:', True),
        ('   - Keep inference strictly 1x single-pass (zero extra branches) and', False),
        ('     fix feature invariance inside clean training via 2D FFT Clean-APR.', True),
    ], accent=NAVY_MID, fill=CARD_BG, body_size=9.7)

    add_card(a4, 490, 86, 434, 416, 'Round 27 M3 Fast Training Ablation (Phase 1, 2 Seeds)', [
        ('M3 Configuration (sure_apr_fast on Seeds 142, 242):', True),
        ('   - Added FriendlyLookSAM(period=5, alpha=0.1) & removed CRL loss.', False),
        ('Exact 2-Seed Quantitative Comparison vs Mainline sure_apr:', True),
        ('   - Training Time (200 ep): 1.79 h vs 2.88 h (-37.80%, passed >=35% gate).', True),
        ('   - Clean Acc: 95.215% vs 95.880% Orig. SURE (-0.665 pp, FAILED <=0.30 pp).', False),
        ('   - 12-Cond MSP risk@90: +0.3213 pp [+0.2133, +0.4275] worse than', False),
        ('     sure_apr_msp (FAILED +0.15 pp gate); SIRC-Norm recovers slightly to 16.72%.', False),
        ('Decision: Preserved honestly as speed-accuracy boundary, not promoted.', True),
    ], accent=AMBER, fill=AMBER_BG, body_size=9.7)
    set_notes(a4, '[Q&A Appendix A4] Summarizes negative findings we chose NOT to promote: earlier Round 18-26 complex heads/scorers and the Phase 1 M3 FriendlyLookSAM speedup ablation.')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A5 (Slide 16): Compute Budget, Hardware Contract & Audit
    # -----------------------------------------------------------------------
    a5 = new_slide(hidden=True)
    add_header(a5, 'APPENDIX A5 (HIDDEN QA)',
               'Training Cost Breakdown, GPU Measurement Contract & Audit Binding', 'Appendix A5', is_appendix=True)

    add_styled_table(
        a5, 36, 84, 888, 198,
        ['Seed', 'Selected Epoch / Model', 'Clean Val Acc', 'Training Time', 'SIRC-Norm Gate (a, b)', 'Checkpoint SHA-256 Prefix'],
        [
            ['142', '197 / SWA', '95.745%', '9,731.8 s (2.70 h)', '(1.2888, 0.8317)', 'a5fb39f61010'],
            ['242', '186 / SWA', '96.104%', '11,016.4 s (3.06 h)', '(1.2753, 0.8471)', 'caeb728cd4ab'],
            ['342', '151 / SWA', '96.155%', '16,173.8 s (4.49 h)', '(1.3284, 0.8382)', '349e5cb8021e'],
            ['442', '184 / SWA', '96.155%', '13,800.4 s (3.83 h)', '(1.3224, 0.8593)', '3fd0b745a6e3'],
            ['542', '178 / SWA', '95.822%', '8,935.4 s (2.48 h)', '(1.3103, 0.8451)', '806e6d726b46'],
            ['Total / Mean', '200 epochs / seed', '95.996%', '59,657.9 s (16.57 h)', 'Clean Val 3,901 only', 'All match init & split SHA'],
        ],
        [90, 145, 110, 165, 175, 203], highlight_row=5, font_size=9.1
    )

    add_card(a5, 36, 298, 888, 204, 'Hardware Measurement & Independent Audit Contract (scripts/audit_round27.py)', [
        ('1. End-to-End CPU-to-CPU Timing Protocol:', True),
        ('   - GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU | Precision: float32, autocast=False, cudnn.allow_tf32=False, cudnn.deterministic=True.', False),
        ('   - Boundary: CPU uint8 (3,32,32) -> GPU normalization & forward -> CPU (prediction, risk_score); 196,575 requests across 5 methods, 5 seeds and 3 repeats (2,600 batch-1 plus 21 batch-128 requests each).', False),
        ('   - Training wall-clock for 5-seed SURE-APR (16.57 h, mean 3.31 h) matches Original SURE (16.72 h) with zero inference penalty.', False),
        ('2. Zero-Trust Recomputation Invariants (phase2-audit-20261206.json -> "pass": true):', True),
        ('   - Max metric float diff across all 195 rows = 0.0  |  Max SIRC gate diff = 0.0  |  Integer mismatches = 0  |  Max timing diff = 0.0.', True),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.3)
    set_notes(a5, '[Q&A Appendix A5] Full per-seed provenance, training hours (16.57 h total vs 16.72 h Orig. SURE), CPU-to-CPU GPU timing protocol, and independent audit verification results.')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A6 (Slide 17): Confirmatory Single-Shot Blind Evaluation
    # -----------------------------------------------------------------------
    a6 = new_slide(hidden=True)
    add_header(a6, 'APPENDIX A6 (HIDDEN QA)',
               'Confirmatory Single-Shot Blind Evaluation: 12 Unseen CIFAR-10-C Conditions', 'Appendix A6', is_appendix=True)

    add_styled_table(
        a6, 36, 80, 444, 210,
        ['Method (Pass)', 'Blind Acc', 'AUROC', 'ECE-15', 'risk@90'],
        [
            ['r16_msp (1x)', '74.74%', '0.8361', '16.58%', '21.31%'],
            ['r16_ensemble (3x)', '76.28%', '0.8476', '10.40%', '19.82%'],
            ['r16_sure (1x)', '78.39%', '0.8790', '6.33%', '17.33%'],
            ['r16_sure+SIRC (1x)', '78.39%', '0.8812', '6.33%', '17.28%'],
            ['sure_apr_msp (1x)', '80.51%', '0.8877', '5.71%', '15.12%'],
            ['sure_apr_sirc_norm', '80.51%', '0.8894', '5.71%', '15.10%'],
        ],
        [152, 74, 72, 72, 74], highlight_row=5, font_size=9.0
    )

    add_card(a6, 36, 302, 444, 202, 'Zero-Retraining Single-Shot Highlights & Audit', [
        ('1. Cross-Corruption Generalization (2,000-draw CI):', True),
        ('   - risk@90: -2.23 pp vs SURE [-2.35, -2.11] | -4.72 pp vs Ens [-4.88, -4.57]', True),
        ('   - Shot Noise-3: 61.65% Acc (SURE 53.33%) | risk@90 33.85% vs 42.85%', False),
        ('   - Defocus Blur-5: 71.67% Acc (SURE 66.40%) | risk@90 23.96% vs 29.42%', False),
        ('   - Frost-5: SURE 75.25% / 19.67% r90 vs Ours 74.48% / 20.35% (AUROC 0.8707)', False),
        ('2. Independent Audit (phase2-blind-audit-20261207.json):', True),
        ('   - 25 checkpoints + 360 rows recomputed -> max diff = 0.0 (PASS).', True),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.3, body_size=8.6)

    add_image_fit(a6, ASSETS / 'r27-blind-corruption-comparison.png', 494, 80, 430, 424, border=True)
    set_notes(a6, '[Q&A Appendix A6] Confirmatory single-shot blind evaluation on shot_noise, defocus_blur, frost, and elastic_transform (12 unseen conditions, zero retraining, zero gate re-tuning). Clean-APR + SIRC-Norm reaches 80.51% accuracy and 15.10% risk@90, beating Original SURE by 2.23 pp and 3x Ensemble by 4.72 pp, with 360/360 rows independently verified to 0.0 difference.')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A7 (Slide 18): SURE+ Comparison & Round 28 Post-Hoc Ablation
    # -----------------------------------------------------------------------
    a7 = new_slide(hidden=True)
    add_header(a7, 'APPENDIX A7 (HIDDEN QA)',
               'Comparison with SURE+ (2026) & Round 28 Post-Hoc Orthogonal Ablation', 'Appendix A7', is_appendix=True)

    add_styled_table(
        a7, 36, 80, 456, 206,
        ['Variant (1x Frozen)', 'Hist ECE / AUROC', 'Hist AURC / r90', 'Diag AURC / r90'],
        [
            ['sure_apr_msp', '6.73% / 0.8767', '0.0829 / 16.48%', '0.0691 / 15.12%'],
            ['sure_apr_ts_msp', '8.35% / 0.8760', '0.0832 / 16.50%', '0.0693 / 15.14%'],
            ['sure_apr_sirc_norm', '6.73% / 0.8788', '0.0819 / 16.46%', '0.0684 / 15.10%'],
            ['sure_apr_sirc_res', '6.73% / 0.8748', '0.0806 / 16.86%', '0.0683 / 15.51%'],
            ['sure_apr_ts_norm_res', '8.35% / 0.8757', '0.0805 / 16.81%', '0.0681 / 15.47%'],
            ['ts_sirc_ent (-H)', '8.35% / 0.8699', '0.0812 / 17.03%', '0.0692 / 15.70%'],
        ],
        [152, 102, 101, 101], highlight_row=2, font_size=8.6
    )

    add_card(a7, 36, 298, 456, 206, 'SURE+ Contrast & Mechanistic Findings (750 Rows, 0.0 Diff Audit)', [
        ('1. SURE+ (arXiv:2603.03903) vs Clean-APR + SIRC-Norm:', True),
        ('   - SURE+ adds RegPixMix (external textures, +50% SAM passes), drops Cosine/CRL.', False),
        ('   - Our Clean-APR uses 0 external images & keeps 4-pass training + Cosine(8.0).', False),
        ('2. Round 28 Orthogonal 3-Signal + TempScale (T* ~ 0.89, PCA k=22-24):', True),
        ('   - Orthogonal PCA residual lowers global AURC (0.0805 / 0.0681) & boosts noise', False),
        ('     AUROC (GN-3: 0.782 -> 0.801; Shot-3: 0.836 -> 0.844), <0.1 ms GPU overhead.', False),
        ('   - Yet T*<1 hurts shifted ECE-15, and radial SIRC-Norm wins risk@90 & frost-5.', True),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.1, body_size=8.4)

    add_image_fit(a7, ASSETS / 'r28-posthoc-ablation.png', 506, 80, 418, 424, border=True)
    set_notes(a7, '[Q&A Appendix A7] Comparison with concurrent preprint SURE+ (arXiv:2603.03903) and Round 28 zero-retraining ablation. While orthogonal PCA residual (ViM/CANARY) improves global AURC and high-frequency noise AUROC, Clean-Val temperature T*<1 degrades shifted ECE-15, and radial SIRC-Norm + Cosine(8.0) + 1-MSP remains optimal for selective risk@90 and calibration under corruption.')

    prs.SaveAs(str(output))
    prs.Close()
    ppt_app.Quit()
    time.sleep(0.5)
    print(f'Saved English 18-slide PPTX: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT_PPTX)
    build_deck(parser.parse_args().output)
