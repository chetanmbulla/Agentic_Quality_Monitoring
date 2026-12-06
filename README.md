# Agentic Quality Management (AQM)

Code accompanying the book chapter

> **Transforming Industrial Quality Management Through Agentic AI, Autonomous Monitoring, and Explainable Decision-Making**
> Anita Kori and Chetan Bulla, Basaveshwar Engineering College, Bagalkot, India.

AQM is a five-agent framework for lot-level quality control in manufacturing:

| Agent | Role | Main techniques |
|---|---|---|
| A1 Monitoring | autonomous multivariate process monitoring | PCA Hotelling T², SPE (Q), Isolation Forest, 99 % control limits |
| A2 Diagnostic | defect-risk prediction with uncertainty | bagged XGBoost ensemble on sensor + monitoring features |
| A3 Explainability | explain every decision | TreeSHAP, global/local drivers, plain-language rationale |
| A4 Decision | cost- and uncertainty-aware actions | RELEASE / INSPECT / HOLD / ESCALATE, cost-optimal threshold |
| A5 Adaptation | keep the system valid over time | Page-Hinkley drift tests, retraining on a sliding window |

An orchestrator runs the perceive → reason → explain → act → learn cycle and writes every step to a blackboard that doubles as an audit trail (`results/audit_trail_*.jsonl`).

## Repository layout

```
agentic_qm/
    data.py          dataset loaders (auto-download from UCI), chronological split
    agents.py        the five agents, blackboard and orchestrator
experiments/
    run_all.py       reproduces every table and figure (E1-E5)
    fig_architecture.py   Figure 1
notebooks/
    AQM_Colab.ipynb  one-click Google Colab notebook
requirements.txt
```

## Datasets (public, downloaded automatically)

* **SECOM** – semiconductor manufacturing, 1567 lots, 590 sensors, 104 failures. UCI ML Repository, DOI 10.24432/C54305.
* **AI4I 2020** – milling-process quality/failure data, 10 000 records, 339 failures. UCI ML Repository, DOI 10.24432/C5HS5C.

If your Colab runtime has no internet access, upload `secom.data`, `secom_labels.data` into `data/secom/` and `ai4i2020.csv` into `data/ai4i/`.

## Run on Google Colab

Open `notebooks/AQM_Colab.ipynb` in Colab and run all cells, or:

```bash
pip install -r requirements.txt
python experiments/fig_architecture.py results
python experiments/run_all.py --data_dir data --out results --seeds 3
```

The full run took about 1.5 hours on a laptop CPU (8 threads); a free Colab CPU runtime (2 vCPUs) may need 2–3 hours. For a quick check use `--seeds 1` (roughly a third of the time) or `--only e1` / `--only e2` / `--only e4` / `--only chart`.

## Outputs (`results/`)

| File | Content |
|---|---|
| `table_e1_benchmark.csv` | E1 – ROC-AUC, PR-AUC, recall, specificity, G-mean, F1, MCC (chronological 70/30 and stratified 5-fold CV) |
| `table_e2_ablation.csv` | E2 – contribution of each agentic component |
| `table_e3_policies.csv`, `table_e3_sensitivity.csv` | E3 – quality cost of decision policies and sensitivity to the escape-cost ratio |
| `table_e4_stream.csv` | E4 – streaming evaluation: static vs periodic vs agentic (drift-triggered) retraining |
| `table_e5_explainability.csv`, `e5_local_explanations.json` | E5 – SHAP stability, remove-and-retrain fidelity, sparsity, example rationales |
| `fig1_…fig6_*.png` | figures used in the chapter (300 dpi) |
| `audit_trail_*.jsonl`, `decisions_*.csv` | agent decisions and audit log on the test period |

Results are reported as mean ± standard deviation over seeds. Small numerical differences from the chapter can appear across library versions and hardware.

## Default cost model

Inspecting/holding a lot costs 1 unit, an expert escalation 2 units, and a defective lot released to the customer 20 units. Change `CostModel` in `agentic_qm/agents.py`; E3 also reports results for escape costs of 5–100.

## Licence

MIT. Please cite the chapter if you use this code.
