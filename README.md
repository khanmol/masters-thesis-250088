<div align="center">

# 🧊 L-3FAs

### A Lightweight Three-Dimensional Face Authentication System<br>using Knowledge Distillation and Geometric Pruning

<p>
  <img src="https://img.shields.io/badge/Python-3.13-7B4FC9?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-2F6FD6?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Google%20Colab-T4%20GPU-12A37A?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Colab">
  <img src="https://img.shields.io/badge/Data-Basel%20Face%20Model%202017-555555?style=for-the-badge" alt="BFM 2017">
</p>

<p>
  <img src="https://img.shields.io/badge/MSc%20Thesis-Data%20Science%20%26%20Computational%20Intelligence-1F3B63?style=flat-square" alt="MSc thesis">
  <img src="https://img.shields.io/badge/student-0.18%20MB-12A37A?style=flat-square" alt="0.18 MB">
  <img src="https://img.shields.io/badge/open--set%20EER-0.0076%20(3%20seeds)-2F6FD6?style=flat-square" alt="EER">
</p>

**A 956k-parameter 3D face network taught to a model 20× smaller, without losing its ability to verify people it has never seen.**

<img src="assets/l3fas_concept.png" alt="L-3FAs: from a heavy teacher to a light authenticator" width="92%">

[Overview](#-overview) •
[Results](#-key-results) •
[Pipeline](#-pipeline) •
[Quick start](#-quick-start) •
[Real-world demo](#-real-world-demo) •
[Ethics](#-ethics-and-privacy) •
[Citation](#-citation)

</div>

---

## 🔍 Overview

2D face authentication can be fooled by a printed photo or a phone screen, and it degrades in poor light. **3D face authentication** verifies identity from the *shape* of the face instead, but accurate 3D point-cloud networks are too heavy for the low-cost phones and office attendance terminals that would benefit most.

**L-3FAs** closes that gap in three steps:

| | Step | What it does |
|:-:|---|---|
| 🟣 | **Teacher: KPConv** | A strong kernel-point network reads dense 2,048-point face clouds (956,128 parameters). |
| 🔵 | **Student: PointNet++ + adaptive KD** | A compact network reads only 1,024 points and learns from the teacher's softened predictions and embeddings, weighted per sample by the teacher's confidence (116,736 parameters). |
| 🟢 | **FPGM geometric pruning** | Filters closest to the geometric median are removed structurally, followed by BatchNorm recalibration and distillation-based recovery (down to 47,744 parameters, 0.18 MB). |

<div align="center">
<img src="assets/concept.png" alt="Why lightweight 3D face authentication is needed" width="88%">
</div>

---

## 📊 Key results

All models are judged on **40 identities never seen in training** (17,400 genuine and 702,000 impostor pairs per seed). Values are **means over three seeds** (42, 7 and 123), each of which regenerates the dataset and retrains every model.

| Model | Parameters | Size | Open-set EER ↓ | TAR @ FAR 1% ↑ | TAR @ FAR 0.1% ↑ |
|---|--:|--:|--:|--:|--:|
| 🟣 Teacher (KPConv) | 956,128 | 3.65 MB | 0.0072 | 0.985 | 0.703 |
| ⚪ Student, no KD | 116,736 | 0.45 MB | 0.0143 | 0.962 | 0.665 |
| 🔵 **Student + adaptive KD** | 116,736 | 0.45 MB | **0.0076** | **0.987** | **0.713** |
| 🟢 Student + KD + FPGM (0.25)\* | 77,952 | 0.30 MB | 0.0091 | 0.979 | 0.717 |
| 🟢 Student + KD + FPGM (0.5) | 47,744 | 0.18 MB | 0.0153 | 0.952 | 0.558 |

<sub>\* Pruning ratio 0.25 was run on seeds 7 and 123.</sub>

> [!TIP]
> **Main finding:** distillation halved the student's error and beat the student trained without a teacher in **3 of 3 seeds**. Pruning a quarter of the filters keeps that gain at a third less size; pruning half gives it back.

<div align="center">
<img src="assets/size_vs_eer.png" alt="Model size against open-set EER over three seeds" width="80%">
<br><sub>Model size against open-set EER (mean ± SD over three seeds). The dashed line shows the FPGM pruning-ratio sweep.</sub>
</div>

<details>
<summary><b>🧪 What the ablation showed</b></summary>
<br>

| Distillation variant (seeds 7 and 123) | Open-set EER ↓ |
|---|--:|
| No KD (labels only) | 0.0139 |
| Embeddings only | 0.0144 |
| Logits only | 0.0086 |
| Logits + embeddings, fixed weight | 0.0092 |
| **Full adaptive KD** (confidence-weighted) | **0.0083** |

The teacher's **soft logits carry most of the gain**; distilling embeddings alone gives none. Confidence weighting adds a small further improvement.
</details>

<details>
<summary><b>⏱️ Where the inference time goes</b></summary>
<br>

Pruning cuts the student's network FLOPs from 128 M to 33 M, yet it does not make it faster: **farthest-point sampling takes about 90% of the time** on a T4 GPU, and pruning does not touch it.

<img src="assets/timing_breakdown.png" alt="Timing breakdown" width="85%">
</details>

<details>
<summary><b>📡 Robustness to sensor noise</b></summary>
<br>

When normals are estimated from the points (as a real depth sensor would require), the teacher barely changes, but the students' error rises sharply. Distillation cuts the student's error under estimated normals to a third of the non-distilled student's.

<img src="assets/noise_robustness.png" alt="Noise robustness" width="70%">
</details>

<details>
<summary><b>📈 ROC / DET curves and training curves</b></summary>
<br>

<img src="assets/roc_det.png" alt="ROC and DET curves, seed 123" width="100%">
<img src="assets/training_curves.png" alt="Training curves, seed 7" width="100%">
</details>

---

## 🧭 Pipeline

<div align="center">
<img src="assets/pipeline.png" alt="L-3FAs pipeline" width="85%">
</div>

```mermaid
flowchart LR
    A[("bfm.h5<br/>Basel Face Model 2017")] --> B["Synthetic dataset<br/>140 identities × 30 samples<br/>look-alikes · expression · pose"]
    B --> C["Teacher<br/>KPConv · 2,048 pts"]
    C -- "adaptive KD<br/>logits + embeddings" --> D["Student<br/>PointNet++ · 1,024 pts"]
    D -- "FPGM pruning<br/>+ BN recalibration + KD" --> E["Pruned student<br/>0.18–0.30 MB"]
    E --> F{{"Open-set verification<br/>EER · TAR@FAR · look-alikes"}}

    style A fill:#E8F6F4,stroke:#0F8B8D,color:#0F4C4C
    style B fill:#E8F6F4,stroke:#0F8B8D,color:#0F4C4C
    style C fill:#EFE7FA,stroke:#7B4FC9,color:#3D2370
    style D fill:#E6EEFB,stroke:#2F6FD6,color:#173A73
    style E fill:#E3F5EE,stroke:#12A37A,color:#0B5A43
    style F fill:#FDEBE3,stroke:#E0712C,color:#7A3510
```

---

## 🗂️ Repository structure

```text
masters-thesis-250088/
├── BFM_PointCloud_KD_Pruning.ipynb     # main pipeline: dataset → teacher → student → KD → FPGM (seed 42)
├── L3FAs_Experiments_NewSeeds.ipynb    # repeated seeds, KD ablation, pruning ratios, FLOPs, timing, noise
├── L3FAs_RealWorld_App.ipynb           # webcam → 3D face fit → point cloud → verification (+ Gradio app)
├── assets/                             # figures used in this README
└── README.md
```

---

## 🚀 Quick start

<table>
<tr>
<td width="33%" align="center"><b>Main pipeline</b><br><br>
<a href="https://colab.research.google.com/github/khanmol/masters-thesis-250088/blob/main/BFM_PointCloud_KD_Pruning.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a></td>
<td width="33%" align="center"><b>New-seed experiments</b><br><br>
<a href="https://colab.research.google.com/github/khanmol/masters-thesis-250088/blob/main/L3FAs_Experiments_NewSeeds.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a></td>
<td width="33%" align="center"><b>Real-world demo</b><br><br>
<a href="https://colab.research.google.com/github/khanmol/masters-thesis-250088/blob/main/L3FAs_RealWorld_App.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a></td>
</tr>
</table>

1. **Get the Basel Face Model 2017.** Register with the University of Basel, download the BFM 2017 `.h5` file and save it to Google Drive as `bfm.h5`. The file is licensed for non-commercial research and is **not** included in this repository.
2. **Open the main notebook in Colab** and choose *Runtime → Change runtime type → GPU*.
3. **Pick a preset** in the settings cell: `quick` checks the whole pipeline in minutes; `standard` reproduces the thesis results.
4. **Run all.** Every stage saves a fingerprinted checkpoint to Drive, so after a Colab disconnect a re-run resumes instead of retraining.

> [!NOTE]
> The new-seed notebook is **GPU-only** and never touches the seed-42 results. It writes everything to its own Drive folder and exports thesis-ready tables (CSV + Markdown) and 300-dpi figures.

<details>
<summary><b>⚙️ Standard configuration</b></summary>
<br>

| Setting | Value |
|---|---|
| Identities | 100 enrolled + 40 unseen (open set) |
| Samples per identity | 30 (varied expression and pose) |
| Points per cloud | 2,048 stored · teacher 2,048 · student 1,024 |
| Optimiser | AdamW, lr 2 × 10⁻³, cosine schedule with warm-up |
| Epochs | 50 (teacher, students) · 25 (pruned fine-tuning) |
| Loss | CosFace + adaptive KD (T = 4) + embedding distillation |
| Pruning | One-shot FPGM, ratio 0.5 (0.25 recommended) |
| Seeds | 42 (main) · 7 and 123 (repeats) |

</details>

---

## 📷 Real-world demo

The real-world notebook rebuilds a 3D face from a single webcam photo with **3DDFA_V2**, samples it exactly like the training data, and verifies it with every trained model through a cohort-normalised cosine score. A small **Gradio** web app offers webcam enrolment and verification.

<!-- Add your own screenshots here, for example:
<img src="assets/realworld_enrol.png" width="80%">
<img src="assets/gradio_app.png" width="80%">
-->

<div align="center">
<img src="assets/realworld_verify.png" alt="Real-world verification output" width="90%">
<br><sub>A genuine attempt verified by all four models and the 3DMM-coefficient reference.</sub>
</div>

> [!IMPORTANT]
> This is a functional demo, not an accuracy benchmark. The face is reconstructed from a 2D photo, so it is **not** a liveness or anti-spoofing test. Measuring real-world accuracy needs photos of several consenting people.

---

## 🛡️ Ethics and privacy

- **Synthetic by design.** Every face used for training and evaluation is generated from the Basel Face Model; no real person's biometric data was needed to build the models.
- **Verification only.** L-3FAs answers *"is this the person they claim to be?"*, never *"who is this?"*: the one-to-one use that the EU AI Act excludes from its high-risk category.
- **On-device by size.** At 0.18–0.45 MB, templates can stay on the user's own device instead of a central server.
- **Known limits.** The BFM was learned from 200 mostly European adults, so fairness across real populations is untested. Lighting and spoof resistance are argued from the geometric representation, not measured.

---

## ⚠️ Limitations and future work

- [ ] Validate on real 3D scans (FRGCv2, Bosphorus) to measure the synthetic-to-real gap
- [ ] Train on normals estimated from noisy points, since the students are sensitive to them
- [ ] Replace farthest-point sampling with a cheaper step and time it on the target device
- [ ] Teacher-guided point selection (point-level pruning)
- [ ] Measure fairness across demographic groups on diverse real data

---

## 📚 Citation

```bibtex
@mastersthesis{khatri2026l3fas,
  title  = {L-3FAs: A Lightweight Three-Dimensional Face Authentication System
            Using Knowledge Distillation and Geometric Pruning},
  author = {Khatri, Anmol},
  school = {Softwarica College, Aff. Coventry University},
  type   = {MSc thesis, Data Science and Computational Intelligence},
  year   = {2026},
  note   = {Student ID 250088},
  url    = {https://github.com/khanmol/masters-thesis-250088}
}
```

---

## 🙏 Acknowledgements

- **Manoj Shrestha**, module leader, for guidance throughout the project
- **University of Basel** for the Basel Face Model 2017
- The authors of **KPConv**, **PointNet++**, **FPGM** and **3DDFA_V2**, whose published work this project builds on

<div align="center">
<br>
<sub>Built with 🧊 point clouds, 🔥 PyTorch and ☕ in Nepal · Anmol Khatri · 2026</sub>
</div>
