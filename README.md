# Shortcut-Aware & Open-Set Network Traffic Classification

**FlowAudit**, **RobustFlow**, and an end-to-end experimental pipeline for diagnosing shortcut learning, data leakage, and extractor artifacts in ML-based encrypted network traffic classification—and building models that generalize to unseen hosts, future time windows, cross-dataset shifts, and unknown traffic classes.

> Thesis work by **Akash Chaurasiya** (`22JE0079`), supervised by **Prof. Nikhil Tripathi**.

---

## Key Contributions

### 1. FlowAudit — Automated Shortcut & Leakage Diagnostics (`src/flowaudit/audit.py`)
A model-independent audit framework implementing **11 diagnostic checks** across 4 categories, plus an honest evaluation benchmark (`as_published` vs. `random_clean`, `host_disjoint`, and `time_forward` splits) to measure **accuracy inflation**:
- **Data Hygiene (`D1`–`D4`)**: Exact duplicates, conflicting duplicates, invalid values (`NaN`/`inf`/negative durations), and constant columns.
- **Extractor Artifacts (`E1`–`E2`)**: Timestamp bugs (`Idle Max > Flow Duration`) and mixed time units (seconds vs. microseconds) in CICFlowMeter outputs.
- **Shortcut Features (`S1`–`S2`)**: Single-feature predictability (depth-4 tree macro-F1) and identifier leakage (ports/protocol).
- **Environment Confounders (`C1`–`C3`)**: Normalized mutual information (NMI) between labels and capture hosts (`C1`) or capture days (`C2`), and intra-class host recoverability (`C3`).

**Key Audit Findings:** Across 6 datasets (9 tasks), standard random splits inflate macro-F1 by **+0.140 to +0.726** over honest host-disjoint / time-forward evaluations:
- `ISCX-Tor2016` (8 Tor apps, Scenario B): `0.929` → `0.203` (**+0.726** inflation)
- `CIC-Darknet2020` (8 app categories): `0.804` → `0.466` (**+0.338** inflation)
- `Own dataset` (6 protocol classes): `1.000` → `0.680` (**+0.320** inflation)
- `VNAT` (5 app categories): `0.997` → `0.783` (**+0.214** inflation)
- `ISCX-Tor2016` (Tor vs. non-Tor, Scenario A): `0.989` → `0.792` (**+0.197** inflation)
- `CIC-Darknet2020` (Tor / Non-Tor / VPN / NonVPN): `0.965` → `0.799` (**+0.166** inflation)
- `CIRA-CIC-DoHBrw-2020` (DoH vs. non-DoH): `0.995` → `0.855` (**+0.140** inflation)

![FlowAudit Report Card](results/figures/flowaudit/fa1_report_card.png)

### 2. RobustFlow & Environment-Invariant Features (`src/flowaudit/robust.py`, `src/features.py`)
A shortcut-aware flow classifier fitted strictly on training data:
- **`R1` (Clean Behavioural Features)**: Training-only deduplication and removal of IPs, raw ports, protocol, and timestamps, paired with `log1p` scaling for heavy-tailed non-negative features.
- **`W` (Tempered Environment Balancing)**: Reweights `(class, host/session)` groups by $\text{size}^{-0.5}$ (with small hosts pooled) so individual capture machines cannot dominate a class.
- **`P` (Canonical Service Port)**: Retains only `min(src_port, dst_port)` with ephemeral ports ($\ge 49152$) collapsed to one value.
- **`RobustFlowSelect`**: Selects among `{R1, R1+W, R1+P, R1+W+P}` via internal held-out-host validation inside the training split.

Evaluated on unseen hosts and cross-dataset Tor detection (`ISCX-Tor2016` ↔ `CIC-Darknet2020`):
- Improves host-disjoint macro-F1 on `ISCX-Tor2016` Scenario A (`0.404` → `0.785` selected, `0.935` with `R1+W+P`) and `CIC-Darknet2020` 4-class (`0.640` → `0.851` selected, `0.863` with `R1+W+P`).
- Lifts cross-dataset Tor recall from `0.007` (`standard`) to `0.344` (`RobustFlow`) when transferring from `CIC-Darknet2020` to `ISCX-Tor2016` (`0.427` → `0.596` macro-F1), and from `0.478` to `0.648` in the reverse direction.

![RobustFlow Comparison](results/figures/flowaudit/fa3_robustflow.png)

### 3. Open-Set Rejection & Incremental Class Learning (`src/flowaudit/openworld.py`, `src/phase7_8_openset.py`, `src/taskE_incremental.py`)
- **Unknown-Class Rejection**: Evaluates `1 - max RF probability`, `k-NN distance` (with quantile transformation), and `Isolation Forest` on leave-one-class-out splits across public datasets and the case-study dataset.
- **Few-Shot Incremental Adaptation**: Compares full retraining against `add_trees`, `prototype`, `gated`, and `replay_rf` (rehearsal buffer + fresh forest) for onboarding new traffic classes from $k \in \{10, 50, 100\}$ flows without catastrophic forgetting. On the case-study dataset (5 classes without `other`), `replay_rf` and `gated` achieve `0.943`–`0.997` new-class recall while maintaining `0.996`–`0.999` old-class recall in ~0.25 s (vs. ~1.2–2.4 s for full retraining).

### 4. Reproducibility Audits of Published Baselines (`src/reproduce/`)
- **Talabani et al. (2025)** (`src/reproduce/talabani.py`): Reproduces DoH classification on `CIRA-CIC-DoHBrw-2020` and exposes accuracy drops when fixing SMOTE-before-split leakage and evaluating on unseen clients / time-forward traffic.
- **Lashkari et al. (2017)** (`src/reproduce/lashkari.py`): Reproduces `ISCX-Tor2016` Scenario A/B results and evaluates generalization under duplicate removal and unseen remote endpoints.

---

## Datasets Covered

- **Own Case-Study Dataset** (`data/raw/Dataset.csv` — 249,792 flows, 6 protocol classes; read-only)
- **CIC-Darknet2020** (4 traffic categories & 8 application categories; [UNB CIC](https://www.unb.ca/cic/datasets/darknet2020.html))
- **CIRA-CIC-DoHBrw-2020** (DoH vs. non-DoH & benign vs. malicious DoH; [UNB CIC](https://www.unb.ca/cic/datasets/dohbrw-2020.html))
- **ISCX-Tor2016** (Tor vs. non-Tor Scenario A & 8 Tor application categories Scenario B)
- **ISCX VPN-nonVPN 2016** (7 application categories, 15s time-based ARFF; [UNB CIC](https://www.unb.ca/cic/datasets/vpn.html))
- **VNAT (MIT Lincoln Lab)** (5 application categories extracted from packet lists, including first-10 signed packet sizes)

---

## Quick Start

### 1. Environment Setup (Python 3.12)
```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Audit Any Custom Flow CSV (No Code Changes)
```powershell
python -m src.flowaudit.audit_csv "path\to\flows.csv"
python -m src.flowaudit.audit_csv "path\to\folder" --label "Class" --host "Source IP" --time "Timestamp" --dayfirst --sample 50000
python -m src.flowaudit.audit_csv --help
```
Results are printed to stdout and saved to `results/flowaudit/custom/<name>.json` and `.txt`.

### 3. Run the FlowAudit + RobustFlow Benchmark Suite
```powershell
python -m src.flowaudit.run_audit      # Part A: 11 checks + inflation report card -> results/flowaudit/
python -m src.flowaudit.robust         # Part B: RobustFlow vs. standard RF      -> results/robustflow/
python -m src.flowaudit.openworld      # Part C: open-world + cross-dataset Tor  -> results/openworld/
python -m src.flowaudit.figures        # Benchmark & ablation figures            -> results/figures/flowaudit/
```

### 4. Reproduce Published Baselines
```powershell
python -m src.reproduce.talabani       # Talabani et al. 2025 (DoH) -> results/reproduce/talabani_*.csv
python -m src.reproduce.lashkari       # Lashkari et al. 2017 (Tor) -> results/reproduce/lashkari_results.csv
python -m src.reproduce.figure         # Summary chart              -> results/figures/flowaudit/fa5_reproduce.png
```

### 5. Full Case-Study Pipeline (Phases 0–8 & Tasks A–E)
```powershell
python src/phase0_profile.py
python src/phase1_hygiene.py           # writes data/processed/clean.pkl
python src/phase2_audit.py
python src/phase3_benchmark.py
python src/phase3b_cross_dataset.py
python src/phase3c_extractor_diagnostic.py
python src/phase6_models.py            # ~30 min
python src/phase7_8_openset.py         # ~15 min
```
Additional tasks and variants:
- `.\run_variants.ps1` — reruns modeling phases without the `other` class (`results/phaseN_no_other/`) and compares variants (`results/comparison/with_vs_without_other.txt`).
- `python src/make_figures.py` — generates thesis figures in `results/figures/`.
- `python src/taskC_robustness.py` — 5-seed robustness evaluation (`results/taskC/`).
- `python src/taskD_shap.py` — SHAP & permutation feature importance (`results/taskD/`).
- `python src/taskE_incremental.py` — gated & `replay_rf` incremental learning (`results/taskE/`).

---

## Repository Structure

```text
├── src/
│   ├── flowaudit/           # FlowAudit (audit.py, audit_csv.py, per_check.py), RobustFlow (robust.py), openworld.py
│   ├── reproduce/           # Reproducibility audits (talabani.py, lashkari.py, figure.py)
│   ├── phase0_profile.py    # Phase 0–8 staged pipeline scripts
│   ├── features.py          # Environment-invariant feature engineering
│   ├── taskC_robustness.py  # 5-seed robustness evaluation
│   ├── taskD_shap.py        # SHAP explainability
│   └── taskE_incremental.py # Gated & replay-RF incremental learning
├── results/                 # CSV/JSON/TXT benchmark outputs and thesis figures
├── run_variants.ps1         # With vs. without 'other' class runner
└── requirements.txt
```

> **Note:** Raw datasets (`data/`) are excluded from version control due to size and redistribution limits. Place downloaded public datasets under `data/external/` (`CIC-Darknet2020/`, `CIRA-CIC-DoHBrw-2020/`, `ISCX-Tor2016/`, `ISCX VPN-nonVPN 2016/`, `VNAT/`) to re-run the full benchmark suite, or run `python -m src.flowaudit.audit_csv <your.csv>` directly on any flow CSV.
