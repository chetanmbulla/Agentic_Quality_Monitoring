"""Draw Figure 1: architecture of the Agentic Quality Management framework."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

out = sys.argv[1] if len(sys.argv) > 1 else "results"
os.makedirs(out, exist_ok=True)
fig, ax = plt.subplots(figsize=(6.3, 4.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")


def box(x, y, w, h, title, body, fc, ec="#1f3864"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top",
            fontsize=7.2, weight="bold", color="#1f3864")
    ax.text(x + w / 2, y + h - 6.3, body, ha="center", va="top", fontsize=5.9,
            linespacing=1.25)


def arrow(x1, y1, x2, y2, txt="", style="-|>", c="#404040", rad=0.0, dy=1.2,
          t=0.5, dx=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=8, color=c, lw=0.9,
                                 connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text(x1 + t * (x2 - x1) + dx, y1 + t * (y2 - y1) + dy, txt,
                ha="center", fontsize=5.4, color=c, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.3))


# production line / data sources
box(1, 23, 15, 22, "Shop floor",
    "sensors, PLC/SCADA\nmetrology, MES\nlot records\n(SECOM, AI4I)", "#f2f2f2", "#7f7f7f")
# agents
box(21, 44, 22, 19, "A1 Monitoring agent",
    "pre-processing\nPCA Hotelling T², SPE (Q)\nIsolation Forest\ncontrol limits, alarms", "#dbe5f1")
box(21, 21, 22, 19, "A2 Diagnostic agent",
    "bagged XGBoost ensemble\nsensor + monitoring features\nrisk p̂ and uncertainty σ̂",
    "#dbe5f1")
box(49, 44, 22, 19, "A3 Explainability agent",
    "TreeSHAP attributions\nglobal & local drivers\nnatural-language rationale", "#e2efda")
box(49, 21, 22, 19, "A4 Decision agent",
    "cost model (c_I, c_E, c_H)\nRELEASE / INSPECT /\nHOLD / ESCALATE", "#fce4d6")
box(35, 1, 22, 15, "A5 Adaptation agent",
    "Page-Hinkley drift tests\n(process + concept)\nretrain, re-baseline", "#fff2cc")
# orchestrator + blackboard
box(76, 30, 22, 24, "Orchestrator",
    "perceive → reason →\nexplain → act → learn\n\nBlackboard /\naudit trail (JSONL)", "#ededed", "#404040")
box(76, 3, 22, 20, "Quality engineer",
    "reviews escalations\nreads rationales\napproves holds\n(human-in-the-loop)", "#f2f2f2", "#7f7f7f")

arrow(16, 38, 21, 52, "streams", dx=-3)
arrow(16, 30, 21, 30, "lot data", dy=1.5)
arrow(32, 44, 32, 40, "T², SPE, IF", dy=0)
arrow(43, 30, 49, 30, "p̂, σ̂")
arrow(43, 52, 49, 30, "alarms", t=0.12, dy=0, dx=2.8)
arrow(43, 35, 49, 51, "model", t=0.12, dy=0, dx=2.8)
arrow(71, 30, 76, 38, "actions", t=0.3, dx=3.5, dy=-2)
arrow(71, 54, 76, 47, "rationales", t=0.2, dx=0, dy=2.5)
arrow(87, 30, 87, 23, "escalate", dy=0)
arrow(76, 9, 57, 9, "labels, feedback")
arrow(40, 16, 30, 21, "retrain", dy=-1.5, dx=-3)
arrow(54, 16, 60, 21, "re-calibrate τ", dy=-1.5, dx=6)
fig.tight_layout()
fig.savefig(os.path.join(out, "fig1_architecture.png"), dpi=300)
print("saved", os.path.join(out, "fig1_architecture.png"))
