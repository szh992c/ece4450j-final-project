"""Build the 16-slide English PowerPoint deck (11 main + 5 hidden Q&A) via Windows PowerPoint COM."""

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

    add_textbox(s1, 48, 36, 864, 24, 'ECE4450J INTRO TO MACHINE LEARNING  |  FINAL PROJECT PRESENTATION (2026-12-06)',
                size=10.5, bold=True, color=rgb(110, 231, 183), margin=(0, 0, 0, 0))
    add_textbox(s1, 48, 78, 864, 118,
                'Selective Image Classification under Corruption:\nClean-APR and SIRC-Norm for Corruption-Robust Selective Prediction',
                size=27.0, bold=True, color=WHITE, margin=(0, 0, 0, 0))
    add_textbox(s1, 48, 206, 864, 52,
                'Diagnosing the Frequency-Noise Bottleneck of SURE and Replacing Multi-Model Ensembles with Spectral Amplitude-Phase Recombination + Zero-Pass Feature-Norm Gating',
                size=13.0, color=rgb(203, 213, 225), margin=(0, 0, 0, 0))
    add_textbox(s1, 48, 276, 864, 48,
                'Team: Lin Duo (524370910195)  |  Shao Ziheng (524370910255)\nArchitecture: ResNet-18 on CIFAR-10 (38,992 Train / 3,901 Val) & 12 CIFAR-10-C Corruption Conditions (5 Matched Seeds)',
                size=11.0, bold=False, color=rgb(226, 232, 240), margin=(0, 0, 0, 0))

    add_kpi_card(s1, 48, 378, 204, 126, '79.34%', '12-Cond Accuracy', '+5.18 pp vs 3x Ensemble\n+13.50 pp on GN-3 vs SURE', accent=TEAL, fill=TEAL_BG)
    add_kpi_card(s1, 268, 378, 204, 126, '16.46%', '12-Cond risk@90', '-5.56 pp [-5.73, -5.39] vs 3x Ens\n-3.71 pp [-3.84, -3.59] vs SURE', accent=BLUE, fill=BLUE_BG)
    add_kpi_card(s1, 488, 378, 204, 126, '2.912 ms', 'GPU Batch-1 Latency', '2.42x Faster than 3x Ensemble\n3.14x Throughput (7,091 img/s)', accent=NAVY_MID, fill=CARD_BG)
    add_kpi_card(s1, 708, 378, 204, 126, '0.0 Diff', 'Recomputation Audit', '195 Eval Rows & 196,575 Calls\nClean-Only Train/Val SHA-256', accent=AMBER, fill=AMBER_BG)
    set_notes(s1, '[Lin Duo | 0:00-0:25] Welcome. We ask a practical deployment question for B3 selective classification: can a single 1x forward-pass ResNet-18 beat a 3x Deep Ensemble under CIFAR-10-C corruption shifts? With Clean-APR and SIRC-Norm across 5 matched seeds, we reach 79.34% corruption accuracy and 16.46% risk@90 while cutting end-to-end GPU latency 2.42x to 2.912 ms, independently audited to zero floating-point error.')

    # -----------------------------------------------------------------------
    # SLIDE 2: Problem & Real Failure Cases
    # -----------------------------------------------------------------------
    s2 = new_slide()
    add_header(s2, '01 PROBLEM & MOTIVATION',
               'Why Accuracy Fails Alone: Silent High-Confidence Errors Under Shift', 'Slide 2 / 11')
    add_kpi_card(s2, 36, 82, 284, 78, '48.92%', 'Single MSP (1x) GN-3 Error @hc95', '11,879 wrong predictions above 95% MSP', accent=RED, fill=RED_BG)
    add_kpi_card(s2, 338, 82, 284, 78, '40.83%', '3x Ensemble GN-3 Error @hc95', '6,679 silent failures despite 3x GPU cost', accent=AMBER, fill=AMBER_BG)
    add_kpi_card(s2, 640, 82, 284, 78, '11.70%', 'SURE-APR + SIRC-Norm @hc95', 'Halves Orig. SURE (22.73%) + Flags Risk', accent=TEAL, fill=TEAL_BG)

    add_image_fit(s2, ASSETS / 'r27-corruption-cases-en.png', 48, 168, 864, 338, border=True)
    set_notes(s2, '[Lin Duo | 0:25-1:00] Under real corruptions like Gaussian noise and motion blur, classifiers do not merely lose accuracy - they become silently overconfident. On Gaussian Noise 3, nearly half (48.92%) of Single MSP >=95% confident predictions are wrong, and even a 3x Deep Ensemble leaves 40.83% wrong. Look at actual seed-142 test samples: on truck #50089, MSP says frog at 99.3% while SURE-APR recovers truck at 98.0%. When blur/noise makes prediction impossible (#50028), SIRC-Norm places it in the 96.1% risk percentile and safely abstains at 90% coverage.')

    # -----------------------------------------------------------------------
    # SLIDE 3: Zero-Leakage Protocol & Proposal Evolution
    # -----------------------------------------------------------------------
    s3 = new_slide()
    add_header(s3, '02 PROTOCOL & PROPOSAL EVOLUTION',
               'Data Splits, Proposal Revisions and Evaluation Scope', 'Slide 3 / 11')

    add_card(s3, 36, 86, 434, 344, 'Clean Training and Validation Splits', [
        ('1. Near-Duplicate Isolation Before Splitting:', True),
        ('   - 50,000 raw CIFAR-10 train images grouped via pHash + dHash', False),
        ('     (88.9% clustering threshold) so near-duplicates never cross splits.', False),
        ('   - Clean Train: 38,992  |  Clean Val: 3,901  |  Isolated remainder.', True),
        ('2. Strict Clean-Only Training & Gate Calibration:', True),
        ('   - Zero corruption images, noise priors, or test labels in training.', False),
        ('   - SIRC-Norm gate (a, b) frozen strictly on the 3,901 Clean Val set.', False),
        ('   - Split & initial weight SHA-256 bound per seed (142, 242, 342, 442, 542).', False),
        ('3. Two-Tier Test Benchmark (5 Seeds, 1.25M Total Events):', True),
        ('   - Historical Diagnostic (12-C): gaussian_noise, motion_blur, fog, jpeg.', False),
        ('   - Confirmatory Blind (12-C, Evaluate Once): shot_noise, defocus_blur,', False),
        ('     frost, elastic_transform @ sev 1, 3, 5 (zero retraining/tuning).', False),
    ], accent=NAVY_MID, fill=CARD_BG, body_size=9.5)

    add_card(s3, 490, 86, 434, 344, 'Justified Evolution From Nov 17 Proposal', [
        ('Nov 17 B3 Proposal Baseline:', True),
        ('   - Compare ResNet-18 Single MSP vs 3-Member Deep Ensemble', False),
        ('     on Clean + CIFAR-10-C risk-coverage, ECE-15, and AUROC.', False),
        ('Evidence-Driven Revisions (Aligned With Rubric Policy):', True),
        ('   - Step A (Round 16): Established 5-seed SURE strong single-model', False),
        ('     literature baseline alongside 3x Ensemble & B3 mechanism split.', False),
        ('   - Step B (Round 18-26): Audited complex routing/head fusion failures', False),
        ('     and uncovered SURE\'s severe Gaussian-noise degradation bottleneck.', False),
        ('   - Step C (Round 27 3-Phase): Phase 0 frozen SIRC ablation ->', True),
        ('     Phase 1 2-seed Clean-APR vs FriendlyLookSAM -> Phase 2 full 5-seed', False),
        ('     retrain, RTX 5070 Ti GPU latency benchmark, and zero-diff audit.', False),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.7)

    add_card(s3, 36, 444, 888, 60, 'Historical Diagnostic vs Confirmatory Single-Shot Protocol', [
        ('Historical 12-C informed diagnosis & expansion; checkpoints & SIRC gates stayed Clean-Val frozen and were evaluated once with zero retraining on 12 unseen blind CIFAR-10-C conditions.', False),
    ], accent=AMBER, fill=AMBER_BG, body_size=9.6)
    set_notes(s3, '[Lin Duo | 1:00-1:30] Every claim depends on clean separation. We cluster CIFAR-10 near-duplicates via pHash+dHash so Clean Train (38,992) and Clean Val (3,901) are physically disjoint and SHA-256 verified. Following the rubric rule allowing justified proposal revisions, we upgraded our Nov 17 B3 plan after diagnosing why earlier literature and fusion baselines stalled, culminating in the 3-phase Round 27 protocol. The 12 conditions were already examined and informed which recipe to expand. Checkpoint and SIRC gate selection used clean validation.')

    # -----------------------------------------------------------------------
    # SLIDE 4: Course B3 Baseline Mechanism
    # -----------------------------------------------------------------------
    s4 = new_slide()
    add_header(s4, '03 COURSE B3 BASELINE',
               'What 3-Member Deep Ensembles Actually Buy (and Their 3x Cost)', 'Slide 4 / 11')

    add_styled_table(
        s4, 36, 86, 888, 160,
        ['B3 Baseline Stage (Seeds 42, 43, 44)', 'Passes', 'Accuracy', 'Error AUROC', 'risk@90 (12-Cond)', 'High-Conf Err / Mechanism Role'],
        [
            ['A. Single-Member Seed 42 (MSP)', '1x', '72.3792%', '0.82395', '23.8611%', 'Reference single ResNet-18 risk baseline'],
            ['B. Fixed-Answer Ensemble Score', '3x', '72.3792% (fixed)', '0.84774', '23.1435%', 'Pure risk re-ranking gain: B - A = -0.7225 pp'],
            ['C. Full 3-Member Deep Ensemble', '3x', '73.4475%', '0.83328', '22.8222%', 'Accuracy voting + confidence averaging @ 3x cost'],
        ],
        [235, 58, 105, 105, 118, 267], font_size=9.6
    )

    add_card(s4, 36, 264, 434, 238, 'Disagreement Filtering vs Unanimous Blind Spots', [
        ('Fixed-Answer Isolation (Paired 2,000-Draw Bootstrap):', True),
        ('   - Replacing single MSP with ensemble mean MSP cuts risk@90', False),
        ('     by -0.7225 pp [-0.8241, -0.6203] pp.', True),
        ('   - Catches 583 new errors while losing only 7 prior catches.', False),
        ('Structural Limitation of Ensembles:', True),
        ('   - Intercepts 14.12% (1,644 / 11,646) of member-disagreement errors.', False),
        ('   - Intercepts only 0.37% (84 / 22,792) of unanimous shared errors!', True),
        ('   - Shared clean training bias makes all 3 members wrong together.', False),
    ], accent=BLUE, fill=BLUE_BG, body_size=9.9)

    add_card(s4, 490, 264, 434, 238, '3x Deployment Cost Bottleneck (5-Seed Matched R16)', [
        ('RTX 5070 Ti End-to-End Inference Cost:', True),
        ('   - Batch-1 Latency: 7.058 ms vs 2.737 ms Single MSP (2.58x slower).', False),
        ('   - Batch-128 Throughput: 2,256 img/s vs 7,143 img/s (-68.4%).', False),
        ('   - Peak GPU Memory: 518.6 MiB vs 431.6 MiB (+87 MiB).', False),
        ('Why Move Beyond Standard Ensembles:', True),
        ('   - Running three backbone passes still leaves 12-Cond risk@90 at', False),
        ('     22.023% (5-seed R16) and GN-3 Accuracy stuck at 39.34%.', False),
        ('   - We need better single-model spectral & geometric risk signals.', True),
    ], accent=AMBER, fill=AMBER_BG, body_size=9.9)
    set_notes(s4, '[Lin Duo | 1:30-2:05] First we completed the required B3 analysis across seeds 42-44. By holding predicted answers fixed (Row B vs A), ensemble confidence alone cuts risk@90 by 0.7225 pp, catching 583 new errors while losing 7. Yet ensembles only catch 14.12% of disagreement errors and fail almost completely (0.37%, 84 of 22,792) when all three members share the same wrong bias - all while running three passes (7.058 ms mean batch-1 latency in the five-seed timing study).')

    # -----------------------------------------------------------------------
    # SLIDE 5: SURE Literature Baseline & Diagnosis
    # -----------------------------------------------------------------------
    s5 = new_slide()
    add_header(s5, '04 LITERATURE BASELINE & BOTTLENECK DIAGNOSIS',
               'The Original SURE Paradox: Strong on Motion Blur, Collapses on Gaussian Noise', 'Slide 5 / 11')

    add_card(s5, 36, 80, 888, 66, 'SURE Reproduction (Li et al., CVPR 2024: RegMixup + CRL + SAM + SWA)', [
        ('1. Sensitivity to Gaussian noise: SURE reached 36.63% accuracy and 61.13% risk@90 at severity 3. The ensemble reached 39.34% accuracy.', False),
        ('2. Feature norm: The cosine classifier normalizes away ||h(x)||_2. SIRC-Norm uses that magnitude as a separate risk signal.', False),
    ], accent=RED, fill=RED_BG, title_size=10.8, body_size=9.1)

    add_image_fit(s5, ASSETS / 'r27-sure-paradox-en.png', 48, 152, 864, 354, border=True)
    set_notes(s5, '[Lin Duo | 2:05-2:50] Turning to the literature baseline Original SURE, we hit a surprising paradox across 5 seeds. On Motion Blur 5 (left bars), SURE dominates Ensemble by +7.86 pp (74.85% vs 66.99%). Yet on Gaussian Noise 3 (right bars), SURE actually loses to both 3x Ensemble and Single MSP (36.63% Acc, 61.13% risk@90). The contrast motivated frequency-domain training. The cosine head normalizes the pre-head vector, so we test its magnitude separately. Our Clean-APR + SIRC-Norm breaks this exact bottleneck: +13.50 pp accuracy and -14.62 pp risk@90.')

    # -----------------------------------------------------------------------
    # SLIDE 6: Method Diagram & M1 / M2 / M3
    # -----------------------------------------------------------------------
    s6 = new_slide()
    add_header(s6, '05 PROPOSED METHOD (ROUND 27)',
               'M1 Clean-APR + M2 SIRC-Norm: Zero Extra Inference Forwards', 'Slide 6 / 11')

    add_image_fit(s6, ASSETS / 'r27-method-diagram-en.png', 48, 80, 864, 368, border=True)

    add_card(s6, 36, 453, 888, 54, 'Negative Efficiency Ablation Tested Alongside Mainline (M3: sure_apr_fast on Seeds 142, 242)', [
        ('M3 replaced SAM with FriendlyLookSAM(period=5, alpha=0.1) + CRL=0: cut 200-epoch training time -37.80% (2.88h -> 1.79h), but degraded Clean Acc (-0.665 pp) and MSP risk@90 (+0.3213 pp), failing lossless promotion gates and remaining an honest efficiency-vs-accuracy trade-off.', False),
    ], accent=AMBER, fill=AMBER_BG, title_size=10.0, body_size=8.8)
    set_notes(s6, '[Lin Duo | 2:50-3:35] Slide 6 summarizes our two clean fixes plus one honest ablation. In training (top), M1 Clean-APR replaces half of the RegMixup auxiliary batch with 2D real-FFT amplitude mixing while preserving exact object phase P(x_i) and clean labels - adding zero extra forward passes and keeping training time at 16.57 hours vs 16.72 for SURE. At test time (bottom), M2 SIRC-Norm reads pre-head norm s2 = ||h(x)||_2 from the exact same forward pass using gates frozen on Clean Val 3,901. Now Shao Ziheng will present the 5-seed results.')

    # -----------------------------------------------------------------------
    # SLIDE 7: Main 5-Seed Quantitative Results
    # -----------------------------------------------------------------------
    s7 = new_slide()
    add_header(s7, '06 MAIN 5-SEED RESULTS',
               'Five-Seed Accuracy, Selective Risk and Error AUROC', 'Slide 7 / 11')

    add_styled_table(
        s7, 36, 84, 444, 210,
        ['Method (Pass)', 'Clean Acc', '12-C Acc', 'AUROC', 'risk@90', 'GN-3 Acc'],
        [
            ['r16_msp (1x)', '94.73%', '72.63%', '0.8217', '23.59%', '38.42%'],
            ['r16_ensemble (3x)', '95.55%', '74.17%', '0.8333', '22.02%', '39.34%'],
            ['r16_sure (1x)', '95.80%', '75.81%', '0.8621', '20.17%', '36.63%'],
            ['sure_apr_msp (1x)', '95.63%', '79.34%', '0.8767', '16.48%', '50.13%'],
            ['sure_apr_sirc_norm', '95.63%', '79.34%', '0.8788', '16.46%', '50.13%'],
        ],
        [136, 62, 62, 62, 61, 61], highlight_row=4, font_size=9.1
    )

    add_card(s7, 36, 306, 444, 198, 'Paired Bootstrap (Historical & Confirmatory Blind)', [
        ('1. Historical 12-C (600k events):', True),
        ('   - risk@90: -5.56 pp vs Ensemble [-5.73, -5.39] | -3.71 pp vs SURE', True),
        ('   - AUROC: +0.0455 vs Ensemble | +0.0168 vs SURE | SIRC +0.0021', False),
        ('2. Confirmatory Blind 12-C (Unseen, Zero Retrain, 600k events):', True),
        ('   - Acc 80.51% (SURE 78.39%, Ens 76.28%) | AUROC 0.8894 | r90 15.10%', True),
        ('   - risk@90: -4.72 pp vs Ensemble [-4.88, -4.57] | -2.23 pp vs SURE', True),
        ('   - SIRC-Norm adds +0.00170 AUROC [+0.00125, +0.00212] on blind.', False),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.4, body_size=8.8)

    add_image_fit(s7, ASSETS / 'r27-corruption-comparison.png', 494, 84, 430, 326, border=True)
    add_card(s7, 494, 418, 430, 86, 'Per-Family Takeaways Across Severities 1 -> 5', [
        ('GN-3 gains +13.50 pp Acc / -14.62 pp risk@90 vs Orig. SURE; Motion Blur 5 rises to 78.98% (from 74.85%); Fog 5 reaches 82.08% (from 79.54%). Improves risk@90 versus SURE in 11 of 12 conditions.', False),
    ], accent=BLUE, fill=BLUE_BG, title_size=10.2, body_size=8.8)
    set_notes(s7, '[Shao Ziheng | 3:35-4:20] Across all 5 matched seeds and 600,000 corrupted test predictions, SURE-APR + SIRC-Norm raises 12-condition mean accuracy from 74.17% (Ensemble) and 75.81% (Original SURE) to 79.34%, cuts ECE-15 in half from 12.52% to 6.73%, and lowers macro risk@90 to 16.46%. Paired stratified bootstrap confirms a -5.56 pp gain over 3x Ensemble and -3.71 pp over Original SURE, while SIRC-Norm adds a statistically reliable +0.00210 AUROC boost.')

    # -----------------------------------------------------------------------
    # SLIDE 8: GPU Latency, Pareto Frontier & M3 Ablation
    # -----------------------------------------------------------------------
    s8 = new_slide()
    add_header(s8, '07 EFFICIENCY & PARETO DOMINANCE',
               'Unified GPU Timing: 2.42x Faster Latency & 3.14x Throughput vs 3x Ensemble', 'Slide 8 / 11')

    add_image_fit(s8, ASSETS / 'r27-latency-pareto.png', 48, 78, 864, 344, border=True)

    add_card(s8, 36, 428, 286, 78, 'Single-Image Latency (Batch 1)', [
        ('2.912 ms vs 7.058 ms (3x Ensemble)', True),
        ('Paired diff: -4.1460 ms (-58.74%, 2.42x).', False),
        ('vs Orig. SURE (2.935 ms): -0.0230 ms (CI crosses 0).', False),
    ], accent=TEAL, fill=TEAL_BG, title_size=10.0, body_size=8.7)

    add_card(s8, 337, 428, 286, 78, 'Throughput & Memory (Batch 128)', [
        ('7,091.4 img/s vs 2,256.0 img/s (3.14x)', True),
        ('Batch-128: 17.487 ms vs 54.964 ms (RTX 5070 Ti).', False),
        ('Peak GPU RAM: 463.6 MiB vs 518.6 MiB.', False),
    ], accent=BLUE, fill=BLUE_BG, title_size=10.0, body_size=8.7)

    add_card(s8, 638, 428, 286, 78, 'M3 Training-Speed Ablation (Negative)', [
        ('FriendlyLookSAM + CRL=0 (2-Seed):', True),
        ('Train time -37.80% (2.88h -> 1.79h),', False),
        ('but Clean -0.665 pp & +0.321 pp MSP risk.', False),
    ], accent=AMBER, fill=AMBER_BG, title_size=10.0, body_size=8.7)
    set_notes(s8, '[Shao Ziheng | 4:20-5:00] Efficiency was measured under a strict end-to-end CPU-to-CPU contract on RTX 5070 Ti in float32 across 196,575 requests. SURE-APR + SIRC-Norm improves the latency-risk trade-off versus the ensemble: 2.912 ms Batch-1 latency vs 7.058 ms for the 3x Ensemble (-58.74%, 2.42x faster), with the latency difference versus SURE (2.935 ms) spanning zero, and 3.14x throughput at Batch 128. Meanwhile, M3 FriendlyLookSAM proves a clean negative trade-off: 37.8% faster training at the cost of Clean accuracy.')

    # -----------------------------------------------------------------------
    # SLIDE 9: Error & High-Confidence Safety Analysis
    # -----------------------------------------------------------------------
    s9 = new_slide()
    add_header(s9, '08 ERROR & SAFETY MECHANISM',
               'High-Confidence Silent Failures Cut by Half on Gaussian Noise 3', 'Slide 9 / 11')

    add_styled_table(
        s9, 36, 84, 888, 184,
        ['Domain & Threshold (5-Seed Totals)', 'r16_msp (1x)', 'r16_ensemble (3x)', 'r16_sure (1x)', 'sure_apr_sirc_norm (1x)'],
        [
            ['Clean (50k) @ MSP >= 0.99', '476 / 42,952 (1.108%)', '180 / 40,913 (0.440%)', '17 / 29,189 (0.058%)', '22 / 30,202 (0.073%)'],
            ['Clean (50k) @ MSP >= 0.95', '929 / 45,761 (2.030%)', '402 / 43,925 (0.915%)', '159 / 41,430 (0.384%)', '165 / 41,533 (0.397%)'],
            ['12-Cond (600k) @ MSP >= 0.99', '27,748 / 341,405 (8.128%)', '11,099 / 287,608 (3.859%)', '264 / 151,373 (0.174%)', '307 / 181,375 (0.169%)'],
            ['12-Cond (600k) @ MSP >= 0.95', '56,995 / 419,052 (13.601%)', '27,672 / 354,946 (7.796%)', '6,482 / 303,324 (2.137%)', '6,430 / 331,091 (1.942%)'],
            ['GN-3 (50k) @ MSP >= 0.95', '11,879 / 24,283 (48.919%)', '6,679 / 16,357 (40.833%)', '1,611 / 7,089 (22.725%)', '1,386 / 11,848 (11.698%)'],
        ],
        [212, 169, 169, 169, 169], highlight_row=4, font_size=9.2
    )

    add_card(s9, 36, 286, 434, 214, 'Why High-Confidence Failures Collapse', [
        ('1. Larger Coverage With Lower Error Rate on GN-3:', True),
        ('   - Compared to Orig. SURE, high-confidence volume (>=0.95) grows', False),
        ('     from 7,089 to 11,848 predictions while errors drop (1,611 -> 1,386),', False),
        ('     cutting hc95 error rate nearly in half: 22.73% -> 11.70%.', True),
        ('2. Feature-Norm Risk Ranking:', True),
        ('   - SIRC-Norm adds the pre-head norm to the risk score.', False),
        ('   - Error AUROC rises by 0.00210 over Clean-APR with MSP.', False),
        ('   - Example 50028 ranks at the 96.1st risk percentile.', False),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.6)

    add_card(s9, 490, 286, 434, 214, 'Physical Failure Boundary Under Extreme SNR Loss', [
        ('1. Phase Destruction Limit (gaussian_noise-5):', True),
        ('   - When heavy additive noise destroys spatial phase structure, Clean-APR', False),
        ('     cannot reconstruct lost object geometry: Acc reaches 35.25% and', False),
        ('     risk@90 remains high at 62.56% (vs 26.37% / 72.82% Ensemble).', True),
        ('2. Ranking Gate vs Hard Logit Threshold:', True),
        ('   - SIRC-Norm modifies the selective risk score R_SIRC(x) rather than', False),
        ('     rewriting softmax logits, so raw hc95 counts match sure_apr_msp.', False),
        ('   - Deployment would require validating a fixed threshold.', False),
    ], accent=RED, fill=RED_BG, body_size=9.6)
    set_notes(s9, '[Shao Ziheng | 5:00-5:35] Looking inside the errors explains both wins and physical limits. Across all 600,000 corrupted events, our high-confidence >=95% acceptance rises from 303k to 331k while errors shrink, cutting error rate to 1.94% vs 7.80% for Deep Ensemble. On Gaussian Noise 3, the >=95% error rate halves from 22.73% to 11.70%. Honestly, when noise severity reaches level 5 and destroys image phase itself, accuracy caps at 35.25% because spectral phase retention has no geometry left to rescue.')

    # -----------------------------------------------------------------------
    # SLIDE 10: Limitations & Threats to Validity
    # -----------------------------------------------------------------------
    s10 = new_slide()
    add_header(s10, '09 LIMITATIONS & VALIDITY THREATS',
               'Honest Trade-Offs, Method Boundaries & Benchmark Scope', 'Slide 10 / 11')

    add_card(s10, 36, 86, 434, 198, '1. Minor In-Distribution Clean Trade-Off', [
        ('Clean CIFAR-10 Accuracy & Selective Risk:', True),
        ('   - Acc: 95.634% vs 95.800% Original SURE (-0.166 pp).', False),
        ('   - risk@90: 1.089% vs 1.013% (+0.0756 pp; 95% CI [-0.013, +0.180]', False),
        ('     crosses zero), while Clean ECE-15 improves (0.936% -> 0.827%).', False),
        ('   - Still beats 3x Ensemble on Clean (95.548%, 1.207% risk@90).', True),
    ], accent=AMBER, fill=AMBER_BG, body_size=9.7)

    add_card(s10, 490, 86, 434, 198, '2. SIRC-Norm Re-Ranks Coverage, Not Logit Thresholds', [
        ('Fixed MSP Threshold Invariance:', True),
        ('   - SIRC-Norm multiplies base risk (1 - MSP) by a Clean-Val feature', False),
        ('     norm penalty, preserving top-1 classes and raw softmax MSP.', False),
        ('   - Hence hc95 error reductions come from Clean-APR, while SIRC-Norm', False),
        ('     contributes ranking separation (AUROC +0.00210 on top of APR).', True),
    ], accent=BLUE, fill=BLUE_BG, body_size=9.7)

    add_card(s10, 36, 300, 434, 202, '3. Single Backbone & 8-Corruption Scope (4 Hist + 4 Blind)', [
        ('Generalization & Domain Coverage Limits:', True),
        ('   - 5-seed Round 27 proof covers ResNet-18 on Clean + 4 historical', False),
        ('     and 4 unseen blind corruptions (1.25M total events).', False),
        ('   - Remaining 7 CIFAR-10-C types and real-world deployment shifts', False),
        ('     remain outside this single-backbone study.', False),
    ], accent=NAVY_MID, fill=CARD_BG, body_size=9.7)

    add_card(s10, 490, 300, 434, 202, '4. Historical Diagnosis vs Single-Shot Blind Confirmation', [
        ('Evaluation Hygiene:', True),
        ('   - Historical 12-C informed diagnosis; blind 12-C ran once frozen.', False),
        ('   - Negative outcomes (SIRC-Centroid, M3, Rounds 18-26, and frost-5', False),
        ('     where SURE had lower risk@90: 19.67% vs 20.35%) reported in full.', False),
        ('   - Independent audits recompute all 555 rows with 0.0 diff.', True),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.6)
    set_notes(s10, '[Shao Ziheng | 5:35-6:05] We note four concrete limitations. First, Clean accuracy slips slightly by 0.166 pp vs Original SURE and Clean risk@90 CI crosses zero, though we still beat the 3x Ensemble cleanly. Second, SIRC-Norm only updates continuous selective ranking rather than fixed MSP thresholds. Third, 5-seed proof is scoped to ResNet-18 and the 4 aligned historical corruptions; 11 other CIFAR-10-C types and CINIC/STL remain untested here. Fourth, all negative diagnostics are preserved transparently.')

    # -----------------------------------------------------------------------
    # SLIDE 11: Conclusion & Reproducibility
    # -----------------------------------------------------------------------
    s11 = new_slide()
    add_header(s11, '10 CONCLUSION & REPRODUCIBILITY',
               'Takeaways: Verified 1x Corruption Robustness Outperforming 3x Ensembles', 'Slide 11 / 11')

    add_card(s11, 36, 86, 284, 250, '1. Bottleneck Diagnosed', [
        ('Why Prior Baselines Stalled:', True),
        ('   - 3x Deep Ensemble catches only', False),
        ('     0.37% of unanimous errors and', False),
        ('     pays 7.058 ms inference cost.', False),
        ('   - Orig. SURE wins blur (74.85%)', False),
        ('     but drops below MSP on', False),
        ('     gaussian_noise-3 (36.63%).', False),
    ], accent=NAVY_MID, fill=CARD_BG, body_size=9.8)

    add_card(s11, 338, 86, 284, 250, '2. Spectral + Feature Fix', [
        ('Clean-APR + SIRC-Norm:', True),
        ('   - M1 mixes 2D FFT amplitudes', False),
        ('     with clean partners inside 50%', False),
        ('     of aux batch (0 extra fwds).', False),
        ('   - M2 gates risk via Clean-Val', False),
        ('     pre-head norm ||h||_2 with', False),
        ('     zero extra test forward passes.', False),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.8)

    add_card(s11, 640, 86, 284, 250, '3. 5-Seed Pareto Victory', [
        ('Verified @ 1x (Hist & Blind):', True),
        ('   - Hist: 79.34% Acc | 16.46% r90', True),
        ('     (-5.56 pp Ens, -3.71 pp SURE).', False),
        ('   - Blind: 80.51% Acc | 15.10% r90', True),
        ('     (-4.72 pp Ens, -2.23 pp SURE).', False),
        ('   - 2.912 ms (2.42x) / 3.14x b128.', False),
    ], accent=BLUE, fill=BLUE_BG, body_size=9.6)

    add_card(s11, 36, 352, 888, 150, 'Zero-Tolerance Independent Audits (phase2-audit & phase2-blind-audit -> PASS)', [
        ('- Provenance: All 25 frozen checkpoints (5 seeds) pass clean_training_only=True, test_data_used=False, split/weight SHA-256, and val replay <= 1e-12.', True),
        ('- Metrics Audits: Recomputed 195 historical + 360 blind rows from raw best.pt + Clean Val SIRC gates -> max float diff = 0.0, integer mismatches = 0.', False),
        ('- Timing Audit: Re-aggregated all 196,575 timing requests on RTX 5070 Ti -> max diff = 0.0.  Submission files, source and evidence are indexed in docs/course/README.md.', False),
    ], accent=AMBER, fill=AMBER_BG, title_size=10.8, body_size=9.4)
    set_notes(s11, '[Shao Ziheng | 6:05-6:30] To conclude: by diagnosing why ensembles fail on shared errors and why Original SURE fails on high-frequency Gaussian noise, Clean-APR + SIRC-Norm delivers 79.34% corruption accuracy and 16.46% risk@90 in a single 2.912 ms forward pass - beating a 3x Ensemble by 5.56 pp risk and 2.42x speed, with every metric independently re-verified to 0.0 difference. Thank you, and we welcome your questions.')

    # -----------------------------------------------------------------------
    # HIDDEN APPENDIX A1 (Slide 12): Phase 0 Zero-Training SIRC Gate Ablation
    # -----------------------------------------------------------------------
    a1 = new_slide(hidden=True)
    add_header(a1, 'APPENDIX A1 (HIDDEN QA)',
               'Phase 0 Zero-Training SIRC Ablation: Why Norm Passed & Centroid Failed', 'Appendix A1', is_appendix=True)

    add_styled_table(
        a1, 36, 86, 888, 185,
        ['Domain & Method (Frozen 5-Seed R16 SURE)', 'Accuracy', 'Error AUROC', 'AURC', 'risk@90', 'Gate Promotion Status'],
        [
            ['Clean CIFAR-10 | SURE MSP (Ref)', '95.800%', '0.94942', '0.003304', '1.013%', 'Baseline'],
            ['Clean CIFAR-10 | SURE + SIRC-Norm', '95.800%', '0.94925', '0.003296', '1.024%', 'PASS (+AURC Gain)'],
            ['Clean CIFAR-10 | SURE + SIRC-Centroid', '95.800%', '0.94614', '0.003591', '1.038%', 'FAIL (-0.00328 AUROC)'],
            ['12-Cond Macro | SURE MSP (Ref)', '75.813%', '0.86205', '0.115773', '20.169%', 'Baseline'],
            ['12-Cond Macro | SURE + SIRC-Norm', '75.813%', '0.86491', '0.114509', '20.101%', 'PROMOTED (-0.0685 pp)'],
            ['12-Cond Macro | SURE + SIRC-Centroid', '75.813%', '0.86009', '0.116069', '20.231%', 'REJECTED (+0.0619 pp)'],
        ],
        [240, 95, 110, 105, 105, 233], highlight_row=4, font_size=9.2
    )

    add_card(a1, 36, 288, 888, 214, 'Why Feature L2 Norm Beats Nearest Clean Centroid Distance', [
        ('1. Frozen Zero-Training Bootstrap CIs (12-Condition Macro, 2,000 Stratified Draws):', True),
        ('   - SIRC-Norm - SURE MSP:   risk@90 = -0.0685 pp [-0.0902, -0.0452]  |  AUROC = +0.00286 [+0.00250, +0.00320]', True),
        ('   - SIRC-Centroid - SURE:   risk@90 = +0.0619 pp [+0.0433, +0.0844]  |  AUROC = -0.00196 [-0.00231, -0.00158] (Degrades)', False),
        ('2. Confirmed Again on Phase 2 SURE-APR Weights (5-Seed 12-Condition Macro):', True),
        ('   - SIRC-Norm improves over sure_apr_msp (AUROC 0.87671 -> 0.87881; risk@90 16.475% -> 16.460%),', False),
        ('     whereas SIRC-Centroid degrades both (AUROC 0.87525; risk@90 16.528%).', False),
        ('3. Intuition: CosineClassifier discards embedding magnitude ||h||_2, which tracks noise-driven feature shrinkage robustly across classes without rigid class-center assumptions under shift.', False),
    ], accent=TEAL, fill=TEAL_BG, body_size=9.5)
    set_notes(a1, '[Q&A Appendix A1] If asked why we chose L2 feature norm over class centroids or Mahalanobis-style distance: Phase 0 tested both zero-training on frozen Round 16 SURE weights. SIRC-Norm improved 11 of 12 corruptions and passed both gates; Centroid degraded AUROC and risk@90 on both frozen SURE and Phase 2 SURE-APR.')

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
