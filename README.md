
# CIN-Risk-Predictor

> A lightweight desktop client that brings a **peer-reviewed CatBoost model** for predicting chemotherapy-induced neutropenia (CIN) in non-small cell lung cancer (NSCLC) into a clinician's daily workflow: manual indicator entry, one-click online prediction, SHAP-based explainability, and an optional LLM-powered pharmacy report.

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey">
  <img alt="python" src="https://img.shields.io/badge/python-3.x-blue">
  <img alt="ui" src="https://img.shields.io/badge/UI-Tkinter%20%2B%20ttkbootstrap-6e5494">
  <img alt="model" src="https://img.shields.io/badge/model-CatBoost-orange">
  <img alt="llm" src="https://img.shields.io/badge/LLM-DeepSeek-green">
  <img alt="use" src="https://img.shields.io/badge/usage-research%20%2F%20decision--support-yellow">
</p>

> 主界面：患者指标录入表单 · 在线模型预测结果与 SHAP 归因图 · DeepSeek 辅助核对与报告输出。
<div align="center">
  <img src="demo_v2.0.jpg" alt="CIN 风险预测工具运行截图" width="920">
</div>

## 🎬 Demo

<video src="demo.mp4" controls width="920" preload="metadata">
  Your browser does not support HTML5 video.
</video>

> 若无法播放，可 <a href="demo.mp4">下载视频文件</a>。

This is an **open-source community client** built on top of the AI web application published in:

> **Zhang J, Zhai Y, Liu C, et al.** *Development of an Artificial Intelligence Web Application for Predicting Chemotherapy-Induced Neutropenia in Patients With Non-Small Cell Lung Cancer: A Prospective Study.* **Cancer Medicine**, 2026; 15:e72020. DOI: `10.1002/cam4.72020`

The predictive model itself runs on the official online service. This project adds a native desktop GUI, local case archiving, SHAP visualization, and a DeepSeek-based **cross-check → analyze → format** layer.

> [!NOTE]
> This repository is **not** the model and **not** the journal's official software. It is a clinician-facing wrapper around the published online endpoint, shared for research and decision-support reference.

---

## Table of Contents

- [1. Background](#1-background)
- [2. How it works (three steps)](#2-how-it-works-three-steps)
- [3. The model behind it](#3-the-model-behind-it)
- [4. Key features](#4-key-features)
- [5. Tech stack](#5-tech-stack)
- [6. Getting started](#6-getting-started)
- [7. Disclaimer](#7-disclaimer)
- [8. Roadmap & recommended deployment path](#8-roadmap--recommended-deployment-path)
- [9. Citation](#9-citation)
- [10. License & contact](#10-license--contact)
- [中文简介](#中文简介)

---

## 1. Background

Chemotherapy is a cornerstone of NSCLC treatment, but its efficacy is frequently limited by dose-limiting toxicities. **Chemotherapy-induced neutropenia (CIN)** -- especially severe grade >=3 neutropenia (absolute neutrophil count, ANC, below `1.0 x 10^9/L`) -- substantially raises the risk of life-threatening infection, sepsis, hospitalization, and treatment interruption or dose reduction.

Accurately identifying high-risk patients *before* each cycle lets clinicians act proactively: prophylactic G-CSF, dose-intensity adjustment, or regimen modification -- while sparing low-risk patients from unnecessary intervention. The published prospective study validated a **CatBoost** model for exactly this task, exposing it through a simple web endpoint.

This project wraps that endpoint with a purpose-built desktop GUI so pharmacists and oncologists can use it comfortably, and adds an optional LLM analysis report.

---

## 2. How it works (three steps)

```
 STEP 01            STEP 02                 STEP 03
 Enter patient  --> Online CatBoost    -->  DeepSeek cross-check
 data + validate    prediction + SHAP        + structured report
```

### STEP 01 -- Enter patient data
Fill in demographics (name, sex, age, diagnosis), the chemotherapy regimen and cycle, height/weight, and the baseline laboratory indicators. Height/weight can be auto-converted to **BMI** and **BSA** via the Mosteller formula. Every field is validated against clinically reasonable ranges before submission.

### STEP 02 -- Online CatBoost prediction
The 11 model features are packed into a form and `POST`ed to the official prediction endpoint. The returned probability of grade >=3 CIN is parsed, compared against the optimal Youden decision threshold (`0.348`) to assign a risk tier, and the dynamically generated **SHAP waterfall plot** is fetched and displayed, so the per-feature contribution of *this specific patient* is transparent. Network calls run on a background thread, so the UI stays responsive.

### STEP 03 -- LLM-assisted cross-check & report
The patient profile, the 11 indicators, the CatBoost output, and the literature-based threshold directions are sent to an online **DeepSeek** model. The prompt instructs the model to first *verify* whether the model's risk tiering is consistent with clinical intuition (rather than blindly trusting it), then produce a structured, actionable pharmacy report:

1. Risk cross-check and overall judgement
2. Key driver analysis (against the four published thresholds)
3. Regimen & intervention suggestions (dose intensity / RDI, G-CSF timing, nutritional support)
4. Monitoring & follow-up plan (blood-count checkpoints, escalation triggers)
5. Patient-education points (warning signs and when to seek care)

Output is streamed token-by-token (SSE). A DeepSeek API key is required for this step only, and is never required for steps 1-2.

> [!TIP]
> Steps 1-2 work out of the box with no configuration. Step 3 is optional and just needs your own DeepSeek API key pasted into the key field.

---

## 3. The model behind it

| Item | Detail |
|---|---|
| Study design | Prospective; **310 patients**, **1047 chemotherapy cycles** (Tianjin Medical University General Hospital) |
| Endpoint | Grade >=3 CIN (ANC < `1.0 x 10^9/L`) per NCI-CTCAE v5.0 |
| Algorithm | **CatBoost** (selected over SVM, NN, Decision Tree, Deep Forest, Random Forest and a Stacking ensemble) |
| Preprocessing | Isolation-forest outlier detection + log-space transforms; >30% missing removed; MICE imputation; leakage-safe splits |
| Reported performance (test set) | Accuracy `0.813`, Recall `0.814`, Specificity `0.813`, F1 `0.642`, AUC ~ `0.85`, threshold `0.348` |

### The 11 input features

| # | Feature | Field | SHAP note |
|---|---|---|---|
| 1 | Age | years | |
| 2 | Body surface area | BSA, m2 | risk rises **above 1.624** |
| 3 | BMI | kg/m2 | risk rises **below 25.344** |
| 4 | Chemotherapy regimen | coded index | high-risk platinum/taxane families flagged |
| 5 | Leukocyte count | WBC, x10^9/L | |
| 6 | Lymphocyte count | Lym, x10^9/L | risk rises **below 1.070** |
| 7 | Absolute neutrophil count | ANC, x10^9/L | risk rises **below 4.410** |
| 8 | Glomerular filtration rate | eGFR | |
| 9 | Plasma bilirubin | BIL | |
| 10 | Alanine aminotransferase | ALT | |
| 11 | Chemotherapy repetition cycle | current cycle number | |

---

## 4. Key features

- Native desktop GUI (no browser round-trips) with a three-step guided workflow.
- Live connection to the published online CatBoost service, with retries and a built-in gold-standard connectivity self-test.
- SHAP waterfall plot auto-fetched after each prediction and saved alongside each archived case.
- Literature-based threshold hints shown next to the raw probability, so the number is never taken out of clinical context.
- Optional DeepSeek-powered structured pharmacy report with streaming output and reasoning-chain display.
- Local case library (CSV), case detail viewer, and one-click export as incremental-training data.
- Client-side validation of all physiological ranges before any request is sent.
- API key remembered locally only if the user opts in.

## 5. Tech stack

- **Python 3**, Tkinter + ttkbootstrap (UI), requests (HTTP), Pillow (optional, image scaling), threading + queue (non-blocking network I/O).
- Predictions rely on the upstream web application; the LLM report relies on the DeepSeek OpenAI-compatible API.

## 6. Getting started

```bash
pip install ttkbootstrap requests pillow
python ttkb_clinic_wnet.py
```

On first launch the tool runs steps 1-2 without any configuration. For step 3, paste a DeepSeek API key into the key field (apply on the DeepSeek platform); it stays on your machine.

---

## 7. Disclaimer

> [!WARNING]
> This software is intended for **internal clinical research and decision-support reference only**. Predictions and any generated reports are estimates derived from a published statistical model and are **not a substitute for professional medical judgement**. They must **not** be used as the sole basis for any treatment decision. Always interpret results together with the treating physician and the patient's full clinical picture.

## 8. Roadmap & recommended deployment path

> [!IMPORTANT]
> **The single most valuable way to use this model is NOT manual entry -- it is integration directly into a hospital HIS / clinical information system.**
>
> In that mode, the system **automatically screens the eligible patient population**, **auto-fetches each indicator value** (age, BSA, BMI, labs, regimen, cycle) straight from the patient's records, and surfaces CIN risk inside the existing clinical workflow with **zero hand-typing**. This HIS-integrated mode has **already been implemented and is running stably**.

If you are interested in HIS integration, on-premise deployment, or adapting the model to other tumor types or regimens, you are welcome to get in touch with the author.

## 9. Citation

If you use the underlying model in your work, please cite the source publication:

> Zhang J, Zhai Y, Liu C, Luo M, Liu J, Liu Q, Zhang H, Cai S, Tian Y, Lu L, Zhang L, Yuan H. Development of an Artificial Intelligence Web Application for Predicting Chemotherapy-Induced Neutropenia in Patients With Non-Small Cell Lung Cancer: A Prospective Study. *Cancer Medicine*. 2026;15:e72020. doi:10.1002/cam4.72020

## 10. License & contact

Released as open source for research and educational use. Please keep the citation and the disclaimer intact when redistributing. For questions, collaboration, or the HIS-integration path, contact the author.

---

## 中文简介

本项目是一个开源的桌面端社区工具，封装了发表于 **Cancer Medicine**（2026;15:e72020）的前瞻性研究——面向非小细胞肺癌（NSCLC）化疗人群、预测化疗诱发中性粒细胞减少症（CIN）的 **CatBoost** 在线模型。

使用流程分三步：

- **STEP 01** 手动录入患者基本信息、化疗方案/周期与 11 项基线指标（支持身高体重按 Mosteller 公式自动换算 BMI/BSA，并对各生理范围做客户端校验）；
- **STEP 02** 将指标打包提交至论文公开的在线预测服务，解析 ≥3 度 CIN 发生概率、按最优 Youden 阈值 **0.348** 判定风险分层，并自动抓取动态生成的 SHAP 瀑布图以展示个体化归因；
- **STEP 03** 可选调用 DeepSeek 在线大模型，先对模型分层做临床核对，再输出"风险核对—关键因素—干预建议—监测随访—患者教育"五段式药学分析报告（流式输出）。

模型基于 310 例患者、1047 个化疗周期的前瞻队列训练验证，CatBoost 测试集准确率约 0.81、召回 0.81、特异度 0.81、AUC 约 0.85；SHAP 显示 BSA>1.624、淋巴细胞<1.070、BMI<25.344、ANC<4.410 时风险上升。工具另含本地病例库、明细查看与训练数据一键导出。

> [!WARNING]
> **本工具仅供内部临床研究与决策参考，预测与报告不能替代专业医疗判断，不可作为治疗决策的唯一依据。**

> [!IMPORTANT]
> 最具价值的落地方式是**集成到医院 HIS / 临床信息系统中**：自动筛选适用患者、自动抓取各项指标数值，将 CIN 风险无缝嵌入现有诊疗流程，免去手动录入。该 HIS 集成模式**目前已稳定实现**。如对本工具、HIS 集成、私有化部署或向其他瘤种/方案迁移感兴趣，**欢迎与作者交流**。
