"""Generate the conceptual diagrams referenced in the List of Figures:

  Figure 1.1 — Conceptual map of digital language exclusion in Nepal
  Figure 1.2 — Transfer learning from multilingual pre-trained models to Tharu
  Figure 2.1 — The logical chain: Aim -> Objectives -> Research Questions -> Hypotheses
  Figure 3.1 — Four-layer ethical risk framework
  Figure 3.2 — Why random splitting leaks speaker identity; speaker-independent partitioning
  Figure 4.1 — End-to-end data preparation and training pipeline

Output: results/figures/figure_*.png
Run:    python -m src.figures.make_thesis_figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("results/figures")
NAVY = "#1A2F5E"
SLATE = "#5B6B8C"
LIGHT = "#F4F6FA"
ACCENT = "#C0392B"
MID = "#D5E0F0"


def _box(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, tc=NAVY, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal",
            wrap=True, zorder=3)


def _arrow(ax, p0, p1, color=SLATE, style="-|>", lw=1.6):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=14,
        linewidth=lw, color=color, zorder=1,
        connectionstyle="arc3,rad=0"))


def _canvas(figsize=(9, 5.5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    return fig, ax


def figure_1_1():
    """Digital language exclusion in Nepal: speakers exist, but tools do not reach them."""
    fig, ax = _canvas()
    ax.text(5, 9.5, "Figure 1.1  Digital language exclusion in Nepal",
            ha="center", fontsize=12, fontweight="bold", color=NAVY)

    _box(ax, 0.4, 6.6, 3.0, 1.8,
         "1.7 million\nTharu speakers\n(Terai region)", fc=MID, bold=True)
    _box(ax, 0.4, 3.9, 3.0, 1.6, "Oral culture,\nsongs, ritual,\ndaily life")
    _box(ax, 0.4, 1.4, 3.0, 1.6, "No written\ndigital presence\n(low literacy in L1)")

    _box(ax, 3.9, 5.2, 2.2, 1.8,
         "DIGITAL\nLANGUAGE\nBARRIER", fc="#FBEDED", ec=ACCENT, tc=ACCENT, bold=True, fs=11)

    _box(ax, 6.6, 7.3, 3.0, 1.4, "ASR systems\n(Whisper, MMS):\nno Tharu", fc=LIGHT)
    _box(ax, 6.6, 5.3, 3.0, 1.4, "MT systems\n(Google, mBART):\nno Tharu", fc=LIGHT)
    _box(ax, 6.6, 3.3, 3.0, 1.4, "Voice assistants\n& search:\nno Tharu", fc=LIGHT)
    _box(ax, 6.6, 1.3, 3.0, 1.4,
         "Outcome:\naccelerated\nlanguage shift", fc="#FBEDED", ec=ACCENT, tc=ACCENT, bold=True)

    for y in (7.3, 6.0, 4.7):
        _arrow(ax, (6.1, 6.1), (6.5, y + 0.7))
    _arrow(ax, (3.4, 7.5), (3.85, 6.6))
    _arrow(ax, (3.4, 4.7), (3.85, 6.0))
    _arrow(ax, (3.4, 2.2), (3.85, 5.4))
    _arrow(ax, (8.1, 3.3), (8.1, 2.7), color=ACCENT)
    fig.savefig(OUT / "figure_1_1_digital_exclusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_1_2():
    """Transfer learning: multilingual pretraining -> fine-tune on small Tharu corpus -> Tharu models."""
    fig, ax = _canvas(figsize=(9.5, 5))
    ax.text(5, 9.5, "Figure 1.2  Transfer learning to Tharu",
            ha="center", fontsize=12, fontweight="bold", color=NAVY)

    _box(ax, 0.3, 5.6, 3.1, 2.4,
         "Multilingual pre-trained models\n\nWhisper (680k h, 99 langs)\nmBART-50 (50 langs)\nMMS (1,000+ langs)",
         fc=MID, bold=False, fs=9)
    _box(ax, 0.3, 2.0, 3.1, 2.2,
         "Learned, language-agnostic\nrepresentations\n(acoustics, subword units,\nIndo-Aryan structure)", fs=9)

    _box(ax, 4.0, 3.7, 2.2, 2.4,
         "FINE-TUNE\non purpose-built\nTharu corpus\n(speaker-\nindependent)",
         fc="#FBEDED", ec=ACCENT, tc=ACCENT, bold=True, fs=9.5)

    _box(ax, 6.8, 6.0, 2.9, 1.6, "Whisper-small\nfine-tuned (ASR)", fc=LIGHT, bold=True)
    _box(ax, 6.8, 3.9, 2.9, 1.6, "mBART-50\nfine-tuned (MT,\nTharu->Nepali)", fc=LIGHT, bold=True)
    _box(ax, 6.8, 1.9, 2.9, 1.6, "End-to-end\nTharu pipeline\n+ confidence", fc=MID, bold=True)

    _arrow(ax, (3.4, 6.8), (4.05, 5.6))
    _arrow(ax, (3.4, 3.1), (4.05, 4.4))
    _arrow(ax, (6.15, 5.5), (6.75, 6.7))
    _arrow(ax, (6.15, 4.9), (6.75, 4.7))
    _arrow(ax, (8.25, 3.9), (8.25, 3.5))
    fig.savefig(OUT / "figure_1_2_transfer_learning.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_2_1():
    """The logical chain: Aim -> Objectives -> Research Questions -> Hypotheses (S2.6)."""
    fig, ax = _canvas(figsize=(10, 5.2))
    ax.text(5, 9.6, "Figure 2.1  The logical chain: Aim -> Objectives -> Research Questions -> Hypotheses",
            ha="center", fontsize=11.5, fontweight="bold", color=NAVY)

    _box(ax, 0.2, 6.5, 2.1, 2.6, "AIM\n\nBuild and\nevaluate a Tharu\nspeech-to-text-\ntranslation\npipeline via\ntransfer learning", fc="#FBEDED", ec=ACCENT, tc=ACCENT, bold=True, fs=8.2)

    _box(ax, 2.7, 7.7, 2.0, 1.3, "Obj. 1\nBuild ASR +\nMT components", fc=MID, fs=8.2)
    _box(ax, 2.7, 6.1, 2.0, 1.3, "Obj. 2\nEvaluate against\npre-specified\nthresholds", fc=MID, fs=8.2)
    _box(ax, 2.7, 4.5, 2.0, 1.3, "Obj. 3\nAssess ethical\nrisks and\nmitigations", fc=MID, fs=8.2)

    _box(ax, 5.2, 7.2, 2.1, 2.2, "RQ1\nTechnical\nCapability:\ncan transfer\nlearning reach\nusable accuracy?", fc=LIGHT, fs=8.0)
    _box(ax, 5.2, 4.3, 2.1, 2.2, "RQ2\nEthical\nResponsibility:\nwhat risks does\ndeployment carry,\nare they\nmitigated?", fc=LIGHT, fs=7.6)

    _box(ax, 7.8, 7.9, 2.0, 0.95, "H1  ASR:\nWER < 40%", fc="#EAF0FA", bold=True, fs=8.4)
    _box(ax, 7.8, 6.75, 2.0, 0.95, "H2  MT:\nBLEU >= 10", fc="#EAF0FA", bold=True, fs=8.4)
    _box(ax, 7.8, 5.6, 2.0, 0.95, "H3  Utility:\n>=60% rated > 3.0", fc="#EAF0FA", bold=True, fs=8.4)
    _box(ax, 7.8, 4.45, 2.0, 0.95, "RQ2 assessed\nqualitatively\n(no threshold)", fc=LIGHT, fs=7.6)

    _arrow(ax, (2.35, 7.8), (2.65, 8.35))
    _arrow(ax, (2.35, 7.8), (2.65, 6.75))
    _arrow(ax, (2.35, 7.8), (2.65, 5.15))
    _arrow(ax, (4.75, 8.35), (5.15, 8.3))
    _arrow(ax, (4.75, 6.75), (5.15, 7.9))
    _arrow(ax, (4.75, 5.15), (5.15, 5.4))
    _arrow(ax, (7.35, 8.3), (7.75, 8.4))
    _arrow(ax, (7.35, 7.9), (7.75, 7.25))
    _arrow(ax, (7.35, 5.4), (7.75, 6.1))
    _arrow(ax, (7.35, 5.3), (7.75, 4.95))

    ax.text(5, 3.2, "Every hypothesis threshold was fixed in §2.5, before any measurement,\nso Chapter 5 tests them rather than interprets them after the fact.",
            ha="center", fontsize=8.6, color=SLATE, style="italic")
    fig.savefig(OUT / "figure_2_1_logical_chain.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_3_1():
    """Four-layer ethical risk framework (S3.6)."""
    fig, ax = _canvas(figsize=(9.5, 6))
    ax.text(5, 9.6, "Figure 3.1  Four-layer ethical risk framework",
            ha="center", fontsize=12, fontweight="bold", color=NAVY)

    layers = [
        ("Layer 1", "Direct User Harm", "Mistranslation or\nmisrecognition misleading\nan individual user"),
        ("Layer 2", "Systemic / Commercial\nExploitation", "Tharu data or models\nused to extract value\nwithout community benefit"),
        ("Layer 3", "Data Privacy\nand Consent", "Recordings or transcripts\nused beyond what\nspeakers consented to"),
        ("Layer 4", "Opacity and\nAccountability", "Transformer outputs are\nnot interpretable;\nno one can audit a decision"),
    ]
    y = 7.7
    h = 1.7
    for i, (tag, title, desc) in enumerate(layers):
        fc = MID if i % 2 == 0 else LIGHT
        _box(ax, 0.3, y, 1.6, h, tag, fc="#FBEDED", ec=ACCENT, tc=ACCENT, bold=True, fs=9.5)
        _box(ax, 2.0, y, 2.9, h, title, fc=fc, bold=True, fs=8.8)
        _box(ax, 5.0, y, 4.7, h, desc, fc=fc, fs=8)
        if i > 0:
            _arrow(ax, (1.1, y + h + 0.02), (1.1, y + h - 0.06))
        y -= h + 0.15

    ax.text(5, 0.55,
            "Each layer maps to an implemented mitigation (§5.2.3) and a residual-risk\n"
            "statement (§6.6) rather than being treated as fully resolved.",
            ha="center", fontsize=8.6, color=SLATE, style="italic")
    fig.savefig(OUT / "figure_3_1_ethics_layers.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_3_2():
    """Why random splitting leaks speaker identity; speaker-independent partitioning fixes it (S3.4)."""
    fig, ax = _canvas(figsize=(10, 5.2))
    ax.text(5, 9.6, "Figure 3.2  Speaker-independent partitioning versus random splitting",
            ha="center", fontsize=11.5, fontweight="bold", color=NAVY)

    ax.text(2.4, 8.6, "Random split (WRONG)", ha="center", fontsize=10, fontweight="bold", color=ACCENT)
    speakers_wrong = ["Speaker A", "Speaker B", "Speaker C"]
    colors_wrong = ["#FBEDED", "#EAF0FA", MID]
    for i, (sp, c) in enumerate(zip(speakers_wrong, colors_wrong)):
        yb = 6.6 - i * 1.5
        _box(ax, 0.3, yb, 1.6, 1.1, sp, fc=c, fs=8.6, bold=True)
        _box(ax, 2.1, yb, 1.0, 1.1, "train", fc=c, fs=8)
        _box(ax, 3.2, yb, 1.0, 1.1, "val", fc=c, fs=8)
        _box(ax, 4.3, yb, 1.0, 1.1, "test", fc=c, fs=8)
    ax.text(2.9, 1.5, "Same voice in train AND test:\nthe model can memorise a\nspeaker's voice, not the language.",
            ha="center", fontsize=8.2, color=ACCENT, style="italic")

    ax.add_patch(FancyArrowPatch((5.55, 5.0), (5.95, 5.0), arrowstyle="-|>", mutation_scale=16,
                                  linewidth=1.8, color=NAVY))

    ax.text(8.1, 8.6, "Speaker-independent (USED HERE)", ha="center", fontsize=10, fontweight="bold", color=NAVY)
    groups = [("Speaker A", "train", MID), ("Speaker B", "val", LIGHT), ("Speaker C", "test", "#EAF0FA")]
    for i, (sp, split, c) in enumerate(groups):
        yb = 6.6 - i * 1.5
        _box(ax, 6.3, yb, 1.7, 1.1, sp, fc=c, fs=8.6, bold=True)
        _box(ax, 8.2, yb, 1.5, 1.1, split, fc=c, fs=9, bold=True)
    ax.text(8.05, 1.5, "Every speaker appears in\nexactly one split (enforced\nin code, §4.2.5).",
            ha="center", fontsize=8.2, color=SLATE, style="italic")
    fig.savefig(OUT / "figure_3_2_speaker_split.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_3_3():
    """Agile research methodology sprint cycle (S3.1.2).

    §3.1.2 argues for agile over waterfall in prose only. The cycle is what makes that argument
    legible, and it is also direct evidence for the project-management criterion served by §3.8.
    """
    import numpy as np

    fig, ax = _canvas(figsize=(9, 7.2))
    ax.text(5, 9.7, "Figure 3.3  Agile research methodology sprint cycle",
            ha="center", fontsize=12, fontweight="bold", color=NAVY)
    ax.text(5, 9.15, "Each sprint is iterative and self-correcting; ethical review is embedded in "
                     "every cycle, not appended to the end",
            ha="center", fontsize=8.4, color=SLATE, style="italic")

    stages = [
        ("Literature\nReview", "desk research · theory · cases"),
        ("Data Acquisition\n& Review", "collect · clean · bilingual review"),
        ("Model\nFine-tuning", "Whisper · mBART · configs"),
        ("Evaluation", "WER · CER · BLEU · chrF · CIs"),
        ("Contextualise", "compare · benchmark · disclose"),
        ("Ethical\nReview", "consent · rights · uncertainty"),
    ]
    cx, cy, rad = 5.0, 4.8, 3.05
    centres = []
    for i, (title, sub) in enumerate(stages):
        ang = np.pi / 2 - i * (2 * np.pi / len(stages))     # clockwise from the top
        x, y = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
        centres.append((x, y))
        is_ethics = title.startswith("Ethical")
        _box(ax, x - 1.22, y - 0.62, 2.44, 1.24, title,
             fc="#FBEDED" if is_ethics else MID,
             ec=ACCENT if is_ethics else NAVY,
             tc=ACCENT if is_ethics else NAVY, bold=True, fs=8.6)
        ax.text(x, y - 0.82, sub, ha="center", va="top", fontsize=6.9, color=SLATE)

    # clockwise arrows between consecutive stages, drawn short of each box
    for i in range(len(centres)):
        x0, y0 = centres[i]
        x1, y1 = centres[(i + 1) % len(centres)]
        dx, dy = x1 - x0, y1 - y0
        L = (dx ** 2 + dy ** 2) ** 0.5
        ux, uy = dx / L, dy / L
        _arrow(ax, (x0 + ux * 1.35, y0 + uy * 1.35), (x1 - ux * 1.35, y1 - uy * 1.35))

    _box(ax, cx - 1.05, cy - 0.62, 2.10, 1.24, "SPRINT\nCYCLE",
         fc=NAVY, ec=NAVY, tc="white", bold=True, fs=10)
    fig.savefig(OUT / "figure_3_3_sprint_cycle.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_4_2():
    """Full system architecture, including the output layer Figure 4.1 stops short of (S4.5).

    Figure 4.1 ends at training. The composite confidence score, the low-confidence warning and the
    Phase-0 TTS read-aloud are all built and ethically argued for, and appeared in no diagram.
    """
    fig, ax = _canvas(figsize=(11.5, 6))
    ax.text(5, 9.7, "Figure 4.2  End-to-end system architecture",
            ha="center", fontsize=12, fontweight="bold", color=NAVY)
    ax.text(5, 9.2, "Data → processing → models → evaluation → output, with ethical review "
                    "returning to every stage",
            ha="center", fontsize=8.4, color=SLATE, style="italic")

    cols = [
        ("DATA", [("Udaypur programme\n(YouTube)", MID),
                  ("251 reviewed\nutterances · 0.305 h", LIGHT),
                  ("NFDIN dictionary\n+ Chapter.pdf pairs", LIGHT)]),
        ("PROCESSING", [("Stage 1-2\n16 kHz mono · loudness", LIGHT),
                        ("Stage 3\nVAD segmentation", LIGHT),
                        ("Stage 4\ndraft + bilingual review", LIGHT),
                        ("Stage 5\nspeaker-independent split", MID)]),
        ("MODELS", [("Whisper-small\nfine-tuned (ASR)", "#EAF0FA"),
                    ("mBART-50\nfine-tuned (MT)", "#EAF0FA"),
                    ("zero-shot baselines\n(counterfactual)", LIGHT)]),
        ("EVALUATION", [("WER / CER\n+ 95% bootstrap CI", LIGHT),
                        ("BLEU / chrF\n+ 95% bootstrap CI", LIGHT),
                        ("TTS-augmentation\nablation", LIGHT)]),
        ("OUTPUT", [("Tharu transcript", "#EAF0FA"),
                    ("Nepali translation", "#EAF0FA"),
                    ("composite confidence\n+ band", MID),
                    ("low-confidence\nwarning", "#FBEDED"),
                    ("Phase-0 TTS\nread-aloud", LIGHT)]),
    ]
    x = 0.10
    w = 1.74
    gap = 0.29          # wide enough for the flow arrows to be visible between columns
    col_mid = []
    for header, boxes in cols:
        ax.text(x + w / 2, 8.55, header, ha="center", fontsize=8.6,
                fontweight="bold", color=SLATE)
        y = 8.05
        for label, fc in boxes:
            h = 1.05
            ec = ACCENT if fc == "#FBEDED" else NAVY
            tc = ACCENT if fc == "#FBEDED" else NAVY
            _box(ax, x, y - h, w, h, label, fc=fc, ec=ec, tc=tc, fs=7.1)
            y -= h + 0.16
        col_mid.append(x + w / 2)
        x += w + gap

    # Flow arrows in the inter-column gap, at the vertical middle of the second row where every
    # column has a box, so each arrow spans clear space rather than sitting behind one.
    for i in range(len(cols) - 1):
        _arrow(ax, (col_mid[i] + w / 2 + 0.03, 6.31), (col_mid[i + 1] - w / 2 - 0.03, 6.31))

    ax.annotate("", xy=(col_mid[0], 1.55), xytext=(col_mid[4], 1.55),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.5,
                                linestyle="--", connectionstyle="arc3,rad=0.16"))
    ax.text(5, 0.95, "Ethical review loop — consent, rights gating, dialect reporting and "
                     "uncertainty disclosure re-enter every stage (§3.6, §4.6)",
            ha="center", fontsize=7.8, color=ACCENT, style="italic")
    fig.savefig(OUT / "figure_4_2_system_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_4_1():
    """End-to-end data preparation (5 stages) feeding model training."""
    fig, ax = _canvas(figsize=(10, 5.5))
    ax.text(5, 9.6, "Figure 4.1  Data preparation and training pipeline",
            ha="center", fontsize=12, fontweight="bold", color=NAVY)

    stages = [
        "5 sources\n(broadcast, YouTube,\narchive, volunteer,\ncultural event)",
        "Stage 1-2\nformat norm.\n16 kHz mono,\nloudness + denoise",
        "Stage 3\nVAD\nsegmentation\n(<= 30 s)",
        "Stage 4\nWhisper-medium\ndraft + bilingual\nreview",
        "Stage 5\nspeaker-\nindependent split\n(train/val/test)",
    ]
    x = 0.2
    w, h, gap = 1.82, 2.0, 0.12
    centers = []
    for i, s in enumerate(stages):
        fc = MID if i in (0, 4) else LIGHT
        _box(ax, x, 5.4, w, h, s, fc=fc, fs=8.2, bold=(i in (0, 4)))
        centers.append(x + w / 2)
        if i > 0:
            _arrow(ax, (x - gap, 6.4), (x, 6.4))
        x += w + gap

    # training row
    _box(ax, 1.2, 1.8, 2.4, 1.8, "Whisper-small\nfine-tune (ASR)\n+ MMS comparison",
         fc="#EAF0FA", bold=True, fs=9)
    _box(ax, 4.2, 1.8, 2.4, 1.8, "mBART-50\nfine-tune (MT,\nTharu->Nepali)",
         fc="#EAF0FA", bold=True, fs=9)
    _box(ax, 7.2, 1.8, 2.4, 1.8, "Integrated pipeline\n+ confidence\n+ evaluation (Ch 5)",
         fc=MID, bold=True, fs=9)

    _arrow(ax, (centers[4], 5.3), (2.4, 3.65))
    _arrow(ax, (centers[4], 5.3), (5.4, 3.65))
    _arrow(ax, (3.6, 2.7), (4.2, 2.7))
    _arrow(ax, (6.6, 2.7), (7.2, 2.7))
    fig.savefig(OUT / "figure_4_1_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figure_1_1()
    figure_1_2()
    figure_2_1()
    figure_3_1()
    figure_3_2()
    figure_3_3()
    figure_4_1()
    figure_4_2()
    print(f"Wrote figures 1.1, 1.2, 2.1, 3.1, 3.2, 3.3, 4.1, 4.2 to {OUT}/")


if __name__ == "__main__":
    main()
