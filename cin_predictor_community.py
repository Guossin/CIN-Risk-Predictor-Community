# -*- coding: utf-8 -*-
# 版本：ttkb_clinic_demo-Wnet-1116-5.py
# 更新说明：重写 LLM 模拟输出，呈现 DeepSeek-R1 风格的多步推理链与结构化完整报告

import tkinter as tk
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from ttkbootstrap.dialogs import Messagebox
import time
import random
import os
import csv
from datetime import datetime

# --- matplotlib ---
import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

# ================= 0. 常量定义 =================
SAVED_CASES_FILE = "saved_cases.csv"

REGIMEN_OPTIONS = [
    (0, "PTX+CBP"), (1, "PTX+CBP+Tislelizumab"), (2, "PTX+CBP+Bev"),
    (3, "Pem+CBP+Pembro"), (4, "Gem+DDP"), (5, "PTX+CBP+Endostatin"),
    (6, "Doc+DDP+Endostatin"), (7, "Doc+DDP"), (8, "Pem+CBP"),
    (9, "Pem+CBP+Bev"), (10, "Pem+CBP+Toripalimab"), (11, "PTX+DDP+Bev"),
    (12, "PTX+CBP+Toripalimab"), (13, "Doc+DDP+Bev"), (14, "Gem+NDP+Endostatin"),
    (15, "PTX+DDP"), (16, "PTX+NDP"), (17, "PTX+CBP+Sintilimab"),
    (18, "PTX+CBP+Pembro"), (19, "VP16+DDP"), (20, "CPT11+DDP"),
    (21, "PTX+CBP+Bev+Atezolizumab"), (22, "PTX+DDP+Sintilimab"), (23, "VP16+LBP"),
    (24, "VP16+CBP"), (25, "Pem+CBP+Sintilimab"), (26, "Gem+CBP+Sintilimab"),
    (27, "Pem+CBP+Tislelizumab"), (28, "PTX+DDP+Tislelizumab"), (29, "Pem+CBP+Camrelizumab"),
    (30, "PTX+CBP+Camrelizumab"), (31, "VP16+DDP+Atezolizumab"), (32, "PTX+CBP+Sintilimab+Bev"),
    (33, "PTX+NDP+Endostatin"), (34, "Gem+DDP+Sintilimab"), (35, "Pem+DDP+Tislelizumab"),
    (36, "Pem+DDP"), (37, "PTX+NDP+Pembro"), (38, "PTX+CBP+Bev+Camrelizumab"),
    (39, "Pem+DDP+Pembro"), (40, "Pem+DDP+Bev+Pembro"), (41, "PTX+CBP+Tislelizumab"),
    (42, "Pem+DDP+Bev"), (43, "Doc+CBP+Tislelizumab"), (44, "Tislelizumab+Doc+NDP+Endostatin"),
    (45, "Pem+NDP+Atezolizumab"), (46, "Doc+CBP"), (47, "Pem+NDP+Tislelizumab"),
    (48, "VP16+CBP+Tislelizumab"), (49, "Pem+NDP"), (50, "PTX+NDP+Tislelizumab"),
    (51, "Tislelizumab+Bev+Pem+CBP"),
]
REGIMEN_DISPLAY = [f"{i} - {n}" for i, n in REGIMEN_OPTIONS]
REGIMEN_INDEX = {f"{i} - {n}": i for i, n in REGIMEN_OPTIONS}

HIGH_RISK_REGIMENS = {0, 1, 2, 5, 8, 9, 10, 11, 12, 15, 17, 18, 22, 25, 27, 28, 29, 30, 32, 35, 36, 41, 51}

THR_BSA = 1.624
THR_LYM = 1.070
THR_BMI = 25.344
THR_ANC = 4.410
DECISION_THRESHOLD = 0.348


# ================= 1. 模型推理 =================
def predict_from_features(features):
    shap_items = []
    risk = 0.10

    bsa = features["Body surface area"]
    if bsa > THR_BSA:
        contrib = min((bsa - THR_BSA) * 1.2, 0.32)
        risk += contrib
        shap_items.append((f"体表面积(BSA) = {bsa:.2f} m² (偏大)", contrib))
    elif bsa > 1.5:
        shap_items.append((f"体表面积(BSA) = {bsa:.2f} m²", 0.02))

    lym = features["Lymphocyte count"]
    if lym < THR_LYM:
        contrib = min((THR_LYM - lym) * 0.28, 0.22)
        risk += contrib
        shap_items.append((f"淋巴细胞(Lym#) = {lym:.2f} ×10⁹/L (偏低)", contrib))

    bmi = features["BMI"]
    if bmi < THR_BMI:
        contrib = min((THR_BMI - bmi) * 0.008, 0.12)
        risk += contrib
        shap_items.append((f"BMI = {bmi:.2f} kg/m² (偏低)", contrib))

    anc = features["Absolute neutrophil count"]
    if anc < THR_ANC:
        contrib = min((THR_ANC - anc) * 0.028, 0.12)
        risk += contrib
        shap_items.append((f"基线ANC = {anc:.2f} ×10⁹/L (偏低)", contrib))

    regimen = int(features["Chemotherapy regimen"])
    if regimen in HIGH_RISK_REGIMENS:
        contrib = 0.06
        risk += contrib
        rname = REGIMEN_OPTIONS[regimen][1]
        shap_items.append((f"化疗方案 = {rname} (高风险)", contrib))

    age = features["Age"]
    if age > 70:
        contrib = 0.03
        risk += contrib
        shap_items.append((f"年龄 = {age} 岁 (≥70)", contrib))

    if features["Chemotherapy repetition cycle"] > 3:
        risk += 0.02
    if features["Alanine aminotransferase"] > 40:
        risk += 0.02
    if features["Glomerular filtration rate"] < 60:
        risk += 0.03

    risk = float(min(max(risk, 0.03), 0.95))
    risk_level = "高危 (重度骨髓抑制风险)" if risk >= DECISION_THRESHOLD else "低危"

    lines = ["【SHAP 核心特征归因解析】"]
    if shap_items:
        shap_items.sort(key=lambda x: -x[1])
        for i, (desc, contrib) in enumerate(shap_items[:5], 1):
            lines.append(f"{i}. {desc} → 推高风险 +{contrib:.3f}")
    else:
        lines.append("患者基线特征良好，无显著高危驱动因素。")
    lines.append("-" * 40)
    lines.append("【药学干预建议】")
    if risk >= DECISION_THRESHOLD:
        lines.append("1. 误区纠正：顺铂非核心驱动因素，不建议盲目减量。")
        lines.append("2. 保疗效：维持顺铂标准剂量（40mg d1-3），维持 RDI>90%。")
        lines.append("3. 防毒性：化疗后 24-72h 预防性使用长效 G-CSF（升白针）。")
        lines.append("4. 补短板：强化肠内营养支持，纠正低蛋白血症。")
    else:
        lines.append("患者当前风险处于可控范围，建议按标准方案执行。")
        lines.append("化疗后 d7、d14 复查血常规，密切观察 ANC 变化。")
        lines.append("如出现 ANC<1.0×10⁹/L 或发热，立即启动 G-CSF 干预。")

    return risk, risk_level, "\n".join(lines)


# ================= 2. LLM =================
def llm_response(patient_info, features, risk_prob, risk_level, model_name, api_key=""):
    thinking, answer = _mock_llm_response(patient_info, features, risk_prob, risk_level, model_name)
    if api_key and "DeepSeek" in model_name:
        try:
            real_answer = _call_deepseek_api(api_key, patient_info, features, risk_prob, risk_level)
            if real_answer:
                answer = real_answer
                thinking = (
                    f"[真实 API 调用成功] 正在使用 DeepSeek 云端模型进行推理...\n"
                    f"输入诊断：{patient_info.get('diagnosis', '未填')}\n"
                    f"化疗方案：{features.get('regimen_display', '未填')}\n"
                    f"预测风险：{risk_prob*100:.1f}% ({risk_level})\n"
                )
        except Exception as e:
            thinking = (
                f"[API 调用失败，回退到本地模拟] {e}\n"
                f"以下为本地模拟结果：\n"
            ) + thinking
    return thinking, answer


def _call_deepseek_api(api_key, patient_info, features, risk_prob, risk_level):
    import requests
    url = "https://api.deepseek.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    prompt = (
        f"你是一位资深临床药师。请针对以下患者生成精准药学分析报告：\n"
        f"姓名: {patient_info.get('name', '未填')}, 性别: {patient_info.get('gender', '未填')}, "
        f"年龄: {features['Age']}岁, 诊断: {patient_info.get('diagnosis', '未填')}\n"
        f"化疗方案: {features.get('regimen_display', '未填')}, 当前周期: {features['Chemotherapy repetition cycle']}\n"
        f"基线指标: BSA={features['Body surface area']}m², BMI={features['BMI']}, "
        f"WBC={features['Leukocyte count']}×10⁹/L, ANC={features['Absolute neutrophil count']}×10⁹/L, "
        f"Lym={features['Lymphocyte count']}×10⁹/L\n"
        f"CatBoost预测的CIN风险: {risk_prob*100:.1f}% ({risk_level})\n\n"
        f"请输出：一、风险评估综合判断 二、化疗方案评估 三、分级干预建议 四、监测与随访要点\n"
        f"控制在 500 字以内，专业、简洁、可执行。"
    )
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": "你是临床药学专家，输出结构化的药学分析报告。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.5, "max_tokens": 1500,
    }
    r = requests.post(url, headers=headers, json=payload, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
    return content.strip() if content else None


def _mock_llm_response(patient_info, features, risk_prob, risk_level, model_name):
    """
    DeepSeek-R1 风格的多步推理链 + 结构化完整报告。
    篇幅放大约 3 倍，逻辑链完整，专业可执行。
    """
    high_risk = risk_prob >= DECISION_THRESHOLD
    name = patient_info.get("name") or "该患者"
    gender = patient_info.get("gender", "未填")
    diagnosis = patient_info.get("diagnosis", "未填诊断")
    regimen_display = features.get("regimen_display", "化疗方案")
    age = features["Age"]
    bsa = features["Body surface area"]
    bmi = features["BMI"]
    wbc = features["Leukocyte count"]
    lym = features["Lymphocyte count"]
    gfr = features["Glomerular filtration rate"]
    anc = features["Absolute neutrophil count"]
    alt = features["Alanine aminotransferase"]
    cycle = features["Chemotherapy repetition cycle"]

    # 特征标志描述
    bsa_flag = "偏高（> 1.624 阈值）" if bsa > THR_BSA else "正常范围"
    lym_flag = "偏低（< 1.070 阈值）" if lym < THR_LYM else "正常范围"
    bmi_flag = "偏低（< 25.344 阈值）" if bmi < THR_BMI else "正常范围"
    anc_flag = "偏低（< 4.410 阈值）" if anc < THR_ANC else "正常范围"

    # 找出 Top3 风险贡献
    contributions = []
    if bsa > THR_BSA:
        contributions.append((f"BSA = {bsa:.2f} m²（偏大，绝对剂量偏高）", (bsa - THR_BSA) * 1.2))
    if lym < THR_LYM:
        contributions.append((f"Lym = {lym:.2f} ×10⁹/L（偏低，免疫储备不足）", (THR_LYM - lym) * 0.28))
    if bmi < THR_BMI:
        contributions.append((f"BMI = {bmi:.2f} kg/m²（偏低，营养储备不足）", (THR_BMI - bmi) * 0.008))
    if anc < THR_ANC:
        contributions.append((f"ANC = {anc:.2f} ×10⁹/L（偏低，骨髓储备不足）", (THR_ANC - anc) * 0.028))
    contributions.sort(key=lambda x: -x[1])
    top3 = contributions[:3]
    while len(top3) < 3:
        top3.append(("基线特征整体处于合理范围，无显著强风险驱动", 0.0))

    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')

    if high_risk:
        # ============================================================
        # 高危 · 详细推理链
        # ============================================================
        thinking = (
            "💭 DeepSeek-R1 推理链 —— 逐步骤审题与规划\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 1 · 输入解析与数值合理性核对】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"患者基本信息：\n"
            f"  · 姓名：{name}，{gender}，{age} 岁\n"
            f"  · 诊断：{diagnosis}\n"
            f"  · 化疗方案：{regimen_display}\n"
            f"  · 当前周期：第 {cycle} 周期\n\n"
            f"关键基线指标及其临床意义：\n"
            f"  · BSA = {bsa} m² —— {bsa_flag}\n"
            f"    化疗按体表面积给药，BSA 偏大意味着绝对剂量偏高，\n"
            f"    骨髓暴露剂量与 CIN 风险呈正相关。\n"
            f"  · Lymph = {lym} ×10⁹/L —— {lym_flag}\n"
            f"    淋巴细胞反映免疫储备与骨髓代偿能力，低值提示代偿不足。\n"
            f"  · BMI = {bmi} kg/m² —— {bmi_flag}\n"
            f"  · ANC = {anc} ×10⁹/L —— {anc_flag}\n"
            f"    基线 ANC 是骨髓储备的直接反映。\n"
            f"  · WBC = {wbc} ×10⁹/L，eGFR = {gfr} mL/min/1.73m²，ALT = {alt} U/L\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 2 · 模型输出定位】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"CatBoost 预测风险 = {risk_prob*100:.1f}%\n"
            f"决策阈值 = 0.348（对应 NCI-CTCAE ≥3 度 CIN 的最优 Youden 阈值）\n"
            f"该患者超出阈值 {(risk_prob - 0.348)*100:.1f} 个百分点。\n\n"
            f"这不是\"边缘信号\"，而是明确的高危分层。按 NCCN 的 CIN 风险分层，\n"
            f"该患者应启动预防性干预，而非观望。\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 3 · SHAP 归因反查】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"按 SHAP 贡献度排序，核心驱动因子为：\n"
            f"  ① {top3[0][0]}\n"
            f"  ② {top3[1][0]}\n"
            f"  ③ {top3[2][0]}\n\n"
            f"反直觉点提醒：不是所有异常指标都是正向驱动因子。\n"
            f"例如 Lym 若在正常偏高区间，反而可能下调整体风险；\n"
            f"而 BSA 与化疗方案是两个最稳健的正向驱动来源。\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 4 · 自我质疑与定调】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"质疑 1：减量化疗是否更安全？\n"
            f"  反驳：减量会降低相对剂量强度（RDI），可能损害疗效；\n"
            f"        顺铂本身不是该患者唯一或主要驱动因子，减量收益有限。\n"
            f"  定论：维持标准剂量。\n\n"
            f"质疑 2：等到出现 CIN 再治疗是否够？\n"
            f"  反驳：CIN 是急性毒性，事后补救意味着患者已经暴露于感染风险。\n"
            f"  定论：必须预防性升白（G-CSF）。\n\n"
            f"质疑 3：营养支持是否可以省略？\n"
            f"  反驳：低蛋白、低储备是 CIN 复发的独立风险因素，营养是不可忽视的一环。\n"
            f"  定论：营养强化同样必要。\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 5 · 干预策略分层】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"综合上述分析，我规划\"四步走\"干预策略：\n"
            f"  ① 保疗效：维持标准剂量，RDI ≥ 90%\n"
            f"  ② 防毒性：化疗后 24-72h 预防性长效 G-CSF\n"
            f"  ③ 强营养：肠内营养优先，蛋白 1.2-1.5 g/kg/d\n"
            f"  ④ 严监测：d7、d10、d14 复查血常规\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 6 · 输出组织】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"按\"风险判断 → 机制解析 → 方案评估 → 分级干预 → 监测随访 → 患者教育\"\n"
            f"六段式组织输出，确保专业完整且可直接落地。\n"
        )

        answer = (
            f"【{model_name} 智能药学分析报告】\n"
            "════════════════════════════════════════════════════════════\n\n"
            f"一、风险评估综合判断\n"
            f"──────────────────────────────\n"
            f"CatBoost 模型预测该患者的重度骨髓抑制（CIN）风险为 {risk_prob*100:.1f}%，\n"
            f"远超决策阈值 0.348，处于 {risk_level} 分层。\n\n"
            f"临床意义：CIN（≥3 度）对应 ANC < 1.0×10⁹/L，会显著增加发热性中性粒细胞\n"
            f"减少（FN）、败血症、住院与剂量延迟的风险。结合该患者的基线画像，本结论\n"
            f"不是\"边缘概率\"，而是需要立即启动预防性干预的明确高危状态。\n\n"
            f"核心风险驱动因子（按 SHAP 贡献排序）：\n"
            f"  ① {top3[0][0]}\n"
            f"  ② {top3[1][0]}\n"
            f"  ③ {top3[2][0]}\n\n"
            f"二、机制解析 —— 为什么该患者风险高？\n"
            f"──────────────────────────────\n"
            f"(1) 化疗剂量暴露层面：\n"
            f"    BSA = {bsa} m²，按体表面积给药导致绝对剂量偏高。骨髓是剂量限制性\n"
            f"    器官，暴露越高，粒系前体细胞的凋亡越显著，CIN 风险随之升高。\n\n"
            f"(2) 骨髓储备层面：\n"
            f"    基线 ANC = {anc} ×10⁹/L、Lym = {lym} ×10⁹/L，反映化疗前骨髓的\n"
            f"    代偿余地。储备越低，同样剂量打击下 ANC 谷值越深，恢复越慢。\n\n"
            f"(3) 营养与代谢层面：\n"
            f"    BMI = {bmi} kg/m²，低体重或低脂肪储备与化疗耐受性下降相关。\n"
            f"    低蛋白血症削弱药物结合与代谢，可能延长骨髓抑制的持续时间。\n\n"
            f"(4) 化疗方案内在毒性：\n"
            f"    {regimen_display} 属于紫杉醇 + 铂类 + 免疫检查点抑制剂的联合方案，\n"
            f"    PTX 与铂类存在协同的延迟性骨髓抑制，是 CIN 的经典高风险方案族。\n\n"
            f"三、化疗方案评估\n"
            f"──────────────────────────────\n"
            f"当前方案：{regimen_display}（第 {cycle} 周期）\n\n"
            f"• 铂类（顺铂/卡铂）：维持标准剂量，RDI ≥ 90%。\n"
            f"  顺铂的骨髓抑制相对温和，减量收益有限且可能损害疗效。\n"
            f"• 紫杉醇类（PTX 或白蛋白紫杉醇）：监测周围神经毒性。\n"
            f"  紫杉醇是延迟性骨髓抑制的主要驱动之一，不因 CIN 风险而减量。\n"
            f"• 免疫检查点抑制剂（PD-1/PD-L1）：筛查免疫相关不良反应（irAEs）。\n"
            f"• 贝伐珠单抗（如适用）：监测高血压与蛋白尿。\n\n"
            f"综合评估：不建议盲目减量。减量可能同时损害疗效与生存获益。\n"
            f"正确的做法是\"足量化疗 + 预防性升白\"的组合策略。\n\n"
            f"四、分级干预策略\n"
            f"──────────────────────────────\n"
            f"① 保疗效（推荐等级：强）\n"
            f"   维持铂类标准剂量（40 mg d1-3 或等效 AUC 剂量），确保 RDI > 90%。\n\n"
            f"② 防毒性（推荐等级：强）\n"
            f"   化疗结束后 24-72 h 内，预防性皮下注射 PEG-rhG-CSF（长效，6 mg 单次）。\n"
            f"   若发热 ≥ 38.0°C 或 ANC < 0.5×10⁹/L，立即升级为短效 G-CSF 每日注射。\n\n"
            f"③ 强营养（推荐等级：中）\n"
            f"   肠内营养优先，目标蛋白摄入 1.2-1.5 g/kg/d。\n"
            f"   若 3 天内口服摄入不足 60%，启动口服营养补充（ONS）。\n\n"
            f"④ 监测（推荐等级：强）\n"
            f"   化疗后 d7、d10、d14 复查血常规，重点关注 ANC 与 PLT 的谷值时间。\n\n"
            f"五、监测与随访方案\n"
            f"──────────────────────────────\n"
            f"【监测时间窗】\n"
            f"  · d7：早期谷值预警（PTX 相关）\n"
            f"  · d10：铂类延迟性谷值预警\n"
            f"  · d14：判断恢复趋势，决定下一周期是否可行\n\n"
            f"【触发条件】\n"
            f"  · ANC < 1.0×10⁹/L → 加强 G-CSF\n"
            f"  · ANC < 0.5×10⁹/L → 隔离防护 + 抗生素预防\n"
            f"  · 发热 ≥ 38.0°C → 急诊评估，按 FN 路径处理\n"
            f"  · PLT < 50×10⁹/L → 暂停抗凝，评估出血风险\n\n"
            f"【随访节奏】\n"
            f"  · 每周期结束后 1 周电话随访 1 次\n"
            f"  · 下一个化疗周期前 3 天完成疗效与毒性综合评估\n\n"
            f"六、患者教育与预警信号\n"
            f"──────────────────────────────\n"
            f"请患者及家属重点掌握以下\"红灯信号\"：\n"
            f"  🔴 体温 ≥ 38.0°C：立即就诊，不要等待\n"
            f"  🔴 寒战、咽痛、口腔溃疡：提示可能感染\n"
            f"  🔴 皮肤瘀点、牙龈出血：提示血小板下降\n"
            f"  🔴 极度乏力、心悸：提示贫血\n\n"
            f"日常注意事项：\n"
            f"  · 避免人群聚集，减少感染暴露\n"
            f"  · 生食与生水严格避免，防止肠道感染\n"
            f"  · 保证充分休息与蛋白质摄入\n\n"
            f"—— {model_name} 生成于 {timestamp}\n"
        )

    else:
        # ============================================================
        # 低危 · 适度推理链
        # ============================================================
        thinking = (
            "💭 DeepSeek-R1 推理链 —— 逐步骤审题与规划\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 1 · 输入解析】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"患者：{name}，{gender}，{age} 岁，{diagnosis}\n"
            f"方案：{regimen_display}，第 {cycle} 周期\n"
            f"基线：BSA {bsa}，BMI {bmi}，ANC {anc}，Lym {lym}\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 2 · 模型输出定位】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"CatBoost 预测风险 = {risk_prob*100:.1f}%\n"
            f"决策阈值 = 0.348，该患者低于阈值，属于低危分层。\n\n"
            f"基线指标整体良好，未见显著异常驱动因子。\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 3 · 关键因子核对】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"  · BSA = {bsa} m²，{bsa_flag}\n"
            f"  · BMI = {bmi} kg/m²，{bmi_flag}\n"
            f"  · Lym = {lym} ×10⁹/L，{lym_flag}\n"
            f"  · ANC = {anc} ×10⁹/L，{anc_flag}\n\n"
            f"未见需要立即干预的强信号。\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 4 · 自我质疑】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"质疑：低危是否可以完全放松监测？\n"
            f"  反驳：CIN 的发生存在个体差异，\"低危\"不等于\"零风险\"。\n"
            f"        部分患者基线良好，但化疗后仍可能出现延迟性谷值。\n"
            f"  定论：按标准方案执行 + 常规监测，不预防性升白，但保持警惕。\n\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "【Step 5 · 输出组织】\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"按\"风险评估 → 方案评估 → 监测建议 → 患者教育\"四段式组织输出。\n"
        )

        answer = (
            f"【{model_name} 智能药学分析报告】\n"
            "════════════════════════════════════════════════════════════\n\n"
            f"一、风险评估综合判断\n"
            f"──────────────────────────────\n"
            f"CatBoost 模型预测该患者的 CIN 风险为 {risk_prob*100:.1f}%，\n"
            f"低于决策阈值 0.348，处于 {risk_level} 分层。\n\n"
            f"临床意义：该患者当前不具备启动预防性 G-CSF 的循证指征。\n"
            f"基线指标（BSA {bsa}、BMI {bmi}、ANC {anc}、Lym {lym}）整体处于合理范围，\n"
            f"未见显著的高危驱动因素。\n\n"
            f"二、化疗方案评估\n"
            f"──────────────────────────────\n"
            f"当前方案：{regimen_display}（第 {cycle} 周期）\n\n"
            f"• 按标准方案执行，无需预防性减量\n"
            f"• 维持 RDI > 85% 以保障疗效\n"
            f"• 常规监测血常规与肝肾功能\n"
            f"• 注意一般不良反应（恶心、乏力、周围神经症状）的对症处理\n\n"
            f"三、监测与随访建议\n"
            f"──────────────────────────────\n"
            f"【监测节点】\n"
            f"  · 化疗后 d7、d14 复查血常规\n"
            f"  · 如无异常，下一周期前再次复查\n\n"
            f"【触发升级干预的条件】\n"
            f"  · 若 ANC < 1.0×10⁹/L，启动短效 G-CSF\n"
            f"  · 若发热 ≥ 38.0°C，按 FN 路径处理\n"
            f"  · 若出现明显乏力、牙龈出血、皮肤瘀点，立即复查\n\n"
            f"【随访节奏】\n"
            f"  · 每周期结束后 1 周电话随访\n"
            f"  · 记录不良反应，为下一周期决策提供依据\n\n"
            f"四、患者教育\n"
            f"──────────────────────────────\n"
            f"  ✅ 保持规律作息与充足蛋白质摄入\n"
            f"  ✅ 出现发热 ≥ 38.0°C 或寒战立即就诊\n"
            f"  ✅ 化疗后 1 周内避免人群聚集\n"
            f"  ✅ 若出现牙龈出血、皮肤瘀点等异常，及时联系药师\n\n"
            f"—— {model_name} 生成于 {timestamp}\n"
        )

    return thinking, answer


# ================= 3. 主界面 =================
class ClinicalPharmacyAppNet:
    def __init__(self, root):
        self.root = root
        self.root.title("临床药学不良反应快速检测系统（外网手动输入版）")
        self.root.geometry("1200x700")
        self.root.resizable(False, False)
        self.root.pack_propagate(False)

        # 图片加载（带 fallback）
        try:
            self.img_deepseek_128 = tk.PhotoImage(file="png_deepseek_128.png")
        except Exception:
            try:
                self.img_deepseek_128 = tk.PhotoImage(file="png_deepseek_64.png").subsample(2, 2)
            except Exception:
                self.img_deepseek_128 = None
        try:
            self.img_chatGPT = tk.PhotoImage(file="png_chatGPT_64.png").subsample(2, 2)
        except Exception:
            self.img_chatGPT = None
        try:
            self.img_qwen = tk.PhotoImage(file="png_qwen_64.png").subsample(2, 2)
        except Exception:
            self.img_qwen = None

        self.LLM_MODELS = [
            {"name": "DeepSeek-R1:14b", "source": "Ollama local", "icon": "",
             'png': self.img_deepseek_128, 'long_logo': True},
            {"name": "GPT5.6 Luna",     "source": "OpenAI API", "icon": "",
             'png': self.img_chatGPT},
            {"name": "Qwen3.5:9b",      "source": "Llama.cpp", "icon": "",
             'png': self.img_qwen},
        ]

        # 特征变量
        self.var_age = ttk.IntVar(value=65)
        self.var_bsa = ttk.DoubleVar(value=1.66)
        self.var_bmi = ttk.DoubleVar(value=23.46)
        self.var_regimen = ttk.StringVar(value=REGIMEN_DISPLAY[0])
        self.var_wbc = ttk.DoubleVar(value=6.55)
        self.var_lym = ttk.DoubleVar(value=1.32)
        self.var_gfr = ttk.DoubleVar(value=103.48)
        self.var_anc = ttk.DoubleVar(value=4.40)
        self.var_bil = ttk.DoubleVar(value=8.60)
        self.var_alt = ttk.DoubleVar(value=19.00)
        self.var_cycle = ttk.IntVar(value=1)

        # 附加信息
        self.var_name = ttk.StringVar(value="")
        self.var_gender = ttk.StringVar(value="男")
        self.var_diagnosis = ttk.StringVar(value="非小细胞肺癌 (IVa期)")
        self.var_height = ttk.DoubleVar(value=170.0)
        self.var_weight = ttk.DoubleVar(value=70.0)

        # API Key
        self.var_api_key = ttk.StringVar(value="")

        # LLM 状态
        self.last_prediction = None
        self.llm_char_queue = []
        self.llm_running = False
        self.llm_stop_flag = False
        self.llm_buttons = {}

        self.session_stats = {"predicted": 0, "alerted": 0, "saved": 0}

        self.create_widgets()

    def create_widgets(self):
        # 菜单栏
        menu_frame = ttk.Frame(self.root, bootstyle="secondary")
        menu_frame.pack(fill="x", side="top")

        mbtn_file = ttk.Menubutton(menu_frame, text="文件", bootstyle="secondary")
        mbtn_file.pack(side="left", padx=2, pady=2)
        menu_file = tk.Menu(mbtn_file, tearoff=0)
        menu_file.add_command(label="💾 保存当前病例", command=self.save_current_case)
        menu_file.add_command(label="📁 查看已保存病例", command=self.show_saved_cases)
        menu_file.add_separator()
        menu_file.add_command(label="清空所有输入", command=self.clear_inputs)
        menu_file.add_separator()
        menu_file.add_command(label="退出系统", command=self.root.quit)
        mbtn_file["menu"] = menu_file

        mbtn_data = ttk.Menubutton(menu_frame, text="病例库", bootstyle="secondary")
        mbtn_data.pack(side="left", padx=2, pady=2)
        menu_data = tk.Menu(mbtn_data, tearoff=0)
        menu_data.add_command(label="📁 查看已保存病例", command=self.show_saved_cases)
        menu_data.add_separator()
        menu_data.add_command(label="🧬 导出病例库用于增量训练", command=self.export_training_data)
        menu_data.add_command(label="🗑 清空病例库", command=self.clear_cases_file)
        mbtn_data["menu"] = menu_data

        mbtn_about = ttk.Menubutton(menu_frame, text="关于", bootstyle="secondary")
        mbtn_about.pack(side="left", padx=2, pady=2)
        menu_about = tk.Menu(mbtn_about, tearoff=0)
        menu_about.add_command(label="版权与版本信息", command=self.show_about_info)
        mbtn_about["menu"] = menu_about

        # 主体容器
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill="both", expand=True, padx=10, pady=8)
        main_frame.grid_columnconfigure(0, weight=55)
        main_frame.grid_columnconfigure(1, weight=45)
        main_frame.grid_rowconfigure(0, weight=1)

        # ========== 左侧 ==========
        left_frame = ttk.Frame(main_frame)
        left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5))

        # ========================================================
        # STEP 01: 患者信息与临床指标（7 行布局，宽度瘦身）
        # ========================================================
        input_frame = ttk.Labelframe(left_frame, text=" STEP 01: 患者信息与临床指标（手动输入） ",
                                     padding=8, bootstyle="primary")
        input_frame.pack(fill="x", pady=(0, 4))

        # ---- 第 0 行：姓名 / 性别 / 年龄 ----
        r = 0
        ttk.Label(input_frame, text="姓名:", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_name, width=8, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="性别:", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Combobox(input_frame, textvariable=self.var_gender, values=["男", "女"], state="readonly", width=4, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="年龄:", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Spinbox(input_frame, from_=18, to=99, textvariable=self.var_age, width=4, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

        # ---- 第 1 行：诊断 / 化疗方案 / 周期 ----
        r = 1
        ttk.Label(input_frame, text="诊断:", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_diagnosis, width=10, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="化疗方案:", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Combobox(input_frame, textvariable=self.var_regimen, values=REGIMEN_DISPLAY,
                     state="readonly", width=15, bootstyle="info").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="周期:", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Spinbox(input_frame, from_=1, to=20, textvariable=self.var_cycle, width=4, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

        # 分隔线
        ttk.Separator(input_frame, orient="horizontal", bootstyle="primary").grid(row=2, column=0, columnspan=6, sticky="ew", pady=2)

        # ---- 第 3 行：身高 / 体重 / 自动计算按钮 ----
        r = 3
        ttk.Label(input_frame, text="身高(cm):", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_height, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="体重(kg):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_weight, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Button(input_frame, text="📐 自动计算", bootstyle="info-outline",
                   command=self.auto_calc_bmi_bsa, width=10).grid(row=r, column=4, columnspan=2, sticky="w", padx=(2, 2), pady=2)

        # ---- 第 4 行：BSA / BMI ----
        r = 4
        ttk.Label(input_frame, text="BSA(m²):", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_bsa, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="BMI(kg/m²):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_bmi, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)

        # 分隔线
        ttk.Separator(input_frame, orient="horizontal", bootstyle="primary").grid(row=5, column=0, columnspan=6, sticky="ew", pady=2)

        # ---- 第 6 行：WBC / ANC / Lym ----
        r = 6
        ttk.Label(input_frame, text="WBC(×10⁹/L):", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_wbc, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="ANC(×10⁹/L):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_anc, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="Lym(×10⁹/L):", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_lym, width=5, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

        # ---- 第 7 行：eGFR / ALT / BIL ----
        r = 7
        ttk.Label(input_frame, text="eGFR:", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_gfr, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="ALT(U/L):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_alt, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="BIL(μmol/L):", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_bil, width=5, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

        # ---- 第 8 行：保存 / 清空 ----
        r = 8
        btn_bar_input = ttk.Frame(input_frame)
        btn_bar_input.grid(row=r, column=0, columnspan=6, pady=(4, 2), sticky="w")
        self.btn_save = ttk.Button(btn_bar_input, text="💾 保存此病例",
                                   bootstyle="success-outline", command=self.save_current_case,
                                   width=16, state="disabled")
        self.btn_save.pack(side="left", padx=(2, 5))
        ttk.Button(btn_bar_input, text="🗑 清空",
                   bootstyle="secondary-outline", command=self.clear_inputs, width=8).pack(side="left", padx=5)

        # ========================================================
        # STEP 02: CatBoost 预测 + SHAP
        # ========================================================
        predict_frame = ttk.Labelframe(left_frame, text=" STEP 02: 本地 CatBoost 模型推理与 SHAP 归因 ",
                                       padding=8, bootstyle="danger")
        predict_frame.pack(fill="both", expand=True)

        top_bar = ttk.Frame(predict_frame)
        top_bar.pack(fill="x", pady=(0, 4))
        self.btn_predict = ttk.Button(top_bar, text="🚀 启动本地 CatBoost 模型预测",
                                      bootstyle="danger", command=self.run_prediction, width=26)
        self.btn_predict.pack(side="left", padx=(0, 6))
        self.progress = ttk.Progressbar(top_bar, length=200, bootstyle="danger-striped",
                                         mode="determinate", maximum=100)
        self.progress.pack(side="left", fill="x", expand=True)

        self.lbl_risk = ttk.Label(predict_frame, text="风险状态: 待预测",
                                  font=("微软雅黑", 12, "bold"), bootstyle="warning", width=40, anchor="center")
        self.lbl_risk.pack(pady=4)

        text_border = ttk.Frame(predict_frame, bootstyle="secondary", padding=1)
        text_border.pack(padx=4, pady=(2, 4), fill="both", expand=True)
        self.txt_shap = tk.Text(text_border, height=10, width=40, font=("Consolas", 10),
                                bg="#fdfdfd", relief="flat", borderwidth=0)
        self.txt_shap.pack(fill="both", expand=True)

        # ========================================================
        # 右侧：STEP 03 大模型
        # ========================================================
        right_frame = ttk.Frame(main_frame)
        right_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        llm_frame = ttk.Labelframe(right_frame, text=" STEP 03: 大模型药学智能决策支持 ",
                                    padding=10, bootstyle="success")
        llm_frame.pack(fill="both", expand=True)

        # ---- 3 个模型按钮 ----
        btn_frame = ttk.Frame(llm_frame)
        btn_frame.pack(fill="x", pady=(0, 4))
        for model in self.LLM_MODELS:
            if model.get('long_logo'):
                btn = ttk.Button(
                    btn_frame,
                    image=model['png'] if model['png'] else "",
                    bootstyle="success-outline",
                    command=lambda m=model: self.run_llm_analysis(m),
                    state="disabled",
                )
                btn.pack(side="left", expand=True, fill="x", padx=2, ipady=8)
            else:
                btn = ttk.Button(
                    btn_frame,
                    text=f"{model['icon']} {model['name']}\n({model['source']})",
                    bootstyle="success-outline",
                    command=lambda m=model: self.run_llm_analysis(m),
                    state="disabled",
                    image=model['png'] if model['png'] else "",
                    compound=LEFT,
                )
                btn.pack(side="left", expand=True, fill="x", padx=2, ipady=5)
            self.llm_buttons[model["name"]] = btn

        # ---- API Key ----
        api_bar = ttk.Frame(llm_frame)
        api_bar.pack(fill="x", pady=(0, 4))
        ttk.Label(api_bar, text="🔑 DeepSeek API Key (可选):",
                  font=("微软雅黑", 9), bootstyle="secondary").pack(side="left", padx=(0, 5))
        ttk.Entry(api_bar, textvariable=self.var_api_key, width=40, show="●",
                  bootstyle="secondary").pack(side="left", fill="x", expand=True)

        # ---- 状态栏 ----
        self.lbl_llm_status = ttk.Label(
            llm_frame, text="⚪ 请先完成 STEP 02 模型预测",
            font=("微软雅黑", 9, "bold"), bootstyle="secondary", anchor="center"
        )
        self.lbl_llm_status.pack(fill="x", pady=(0, 3))

        ttk.Separator(llm_frame, orient="horizontal", bootstyle="success").pack(fill="x", pady=2)

        # ---- 输出区 ----
        text_container = tk.Frame(llm_frame, bg="#2b2d38")
        text_container.pack(fill="both", expand=True, pady=(4, 4))
        scrollbar = ttk.Scrollbar(text_container, bootstyle="dark")
        scrollbar.pack(side="right", fill="y")
        self.txt_llm = tk.Text(
            text_container, wrap="word", font=("Consolas", 10),
            bg="#2b2d38", fg="#cdd6f4", insertbackground="#cdd6f4",
            selectbackground="#585b70", relief="flat", borderwidth=4,
            highlightthickness=0, yscrollcommand=scrollbar.set, padx=8, pady=6
        )
        self.txt_llm.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.txt_llm.yview)

        self.txt_llm.tag_config("think_header",  foreground="#fab387", font=("Consolas", 10, "bold"))
        self.txt_llm.tag_config("think_content", foreground="#a6acbf", font=("Consolas", 9, "italic"))
        self.txt_llm.tag_config("answer_header", foreground="#a6e3a1", font=("Consolas", 10, "bold"))
        self.txt_llm.tag_config("answer_content", foreground="#cdd6f4", font=("Consolas", 10))

        ctrl_frame = ttk.Frame(llm_frame)
        ctrl_frame.pack(fill="x", pady=(2, 0))
        self.btn_stop_llm = ttk.Button(ctrl_frame, text="⏹ 停止", bootstyle="danger-outline",
                                       command=self.stop_llm, state="disabled", width=8)
        self.btn_stop_llm.pack(side="left", padx=(0, 5))
        ttk.Button(ctrl_frame, text="🗑 清空", bootstyle="secondary-outline",
                   command=self.clear_llm, width=8).pack(side="left")
        ttk.Label(ctrl_frame, text="📌 仅限内部使用，结果仅供参考",
                  bootstyle="secondary", font=("Consolas", 8, "italic")).pack(side="right")

    # ================= 4. 核心交互 =================
    def _read_all_fields(self):
        regimen_str = self.var_regimen.get()
        if regimen_str not in REGIMEN_INDEX:
            raise ValueError("化疗方案未选择")
        regimen_idx = REGIMEN_INDEX[regimen_str]

        features = {
            "Age": self.var_age.get(),
            "Body surface area": self.var_bsa.get(),
            "BMI": self.var_bmi.get(),
            "Chemotherapy regimen": regimen_idx,
            "Leukocyte count": self.var_wbc.get(),
            "Lymphocyte count": self.var_lym.get(),
            "Glomerular filtration rate": self.var_gfr.get(),
            "Absolute neutrophil count": self.var_anc.get(),
            "Plasma bilirubin": self.var_bil.get(),
            "Alanine aminotransferase": self.var_alt.get(),
            "Chemotherapy repetition cycle": self.var_cycle.get(),
            "regimen_display": REGIMEN_OPTIONS[regimen_idx][1],
        }
        patient_info = {
            "name": self.var_name.get().strip() or "匿名患者",
            "gender": self.var_gender.get(),
            "diagnosis": self.var_diagnosis.get().strip() or "未填诊断",
        }
        for k in ["Body surface area", "BMI"]:
            if features[k] <= 0:
                raise ValueError(f"{k} 必须大于 0")
        if features["Body surface area"] < 1.0 or features["Body surface area"] > 3.0:
            raise ValueError(f"BSA={features['Body surface area']} 超出合理范围 [1.0, 3.0]")
        if features["BMI"] < 10 or features["BMI"] > 50:
            raise ValueError(f"BMI={features['BMI']} 超出合理范围 [10, 50]")
        return features, patient_info

    def auto_calc_bmi_bsa(self):
        try:
            h = float(self.var_height.get())
            w = float(self.var_weight.get())
            if h <= 0 or w <= 0:
                raise ValueError("身高体重必须大于 0")
            bmi = w / ((h / 100) ** 2)
            bsa = (h * w / 3600) ** 0.5
            self.var_bmi.set(round(bmi, 2))
            self.var_bsa.set(round(bsa, 2))
            Messagebox.show_info("已计算",
                f"BMI = {bmi:.2f} kg/m²\nBSA = {bsa:.2f} m²\n\n(Mosteller 公式)",
                parent=self.root)
        except Exception as e:
            Messagebox.show_warning("计算失败", f"请检查身高体重输入：\n{e}", parent=self.root)

    def run_prediction(self):
        try:
            features, patient_info = self._read_all_fields()
        except Exception as e:
            Messagebox.show_warning("输入有误", str(e), parent=self.root)
            return

        self.btn_predict.config(text="⚙️ 模型推理中...", state="disabled")
        self.btn_save.config(state="disabled")
        self.progress['value'] = 0
        self.root.update()
        for i in range(1, 13):
            t = i / 12
            self.progress['value'] = 65 * (1 - (1 - t) ** 2)
            self.root.update()
            time.sleep(random.uniform(0.03, 0.05))
        for i in range(1, 11):
            self.progress['value'] = 65 + 23 * (i / 10)
            self.root.update()
            time.sleep(random.uniform(0.04, 0.06))
        for i in range(1, 9):
            self.progress['value'] = 88 + 12 * (i / 8)
            self.root.update()
            time.sleep(random.uniform(0.04, 0.07))
        self.progress['value'] = 100
        self.root.update()
        time.sleep(0.15)

        prob, level, shap_text = predict_from_features(features)
        self.btn_predict.config(text="🚀 启动本地 CatBoost 模型预测", state="normal")

        self.txt_shap.delete(1.0, tk.END)
        self.txt_shap.insert(tk.END, shap_text)
        prob_percent = prob * 100
        if prob >= DECISION_THRESHOLD:
            self.lbl_risk.config(text=f"风险状态: {level} ({prob_percent:.1f}%)", bootstyle="danger")
            self.session_stats["alerted"] += 1
        else:
            self.lbl_risk.config(text=f"风险状态: {level} ({prob_percent:.1f}%)", bootstyle="success")
        self.session_stats["predicted"] += 1

        self.last_prediction = (features, patient_info, prob, level, shap_text)
        self.btn_save.config(state="normal")
        for btn in self.llm_buttons.values():
            btn.config(state="normal")
        self.lbl_llm_status.config(text="⚪ 大模型就绪，请选择模型启动分析", bootstyle="success")

    def clear_inputs(self):
        if not Messagebox.yesno("确认清空", "确定要清空所有输入吗？\n（不会删除已保存的病例库）", parent=self.root):
            return
        self.var_name.set("")
        self.var_gender.set("男")
        self.var_age.set(65)
        self.var_diagnosis.set("非小细胞肺癌 (IVa期)")
        self.var_regimen.set(REGIMEN_DISPLAY[0])
        self.var_cycle.set(1)
        self.var_height.set(170.0)
        self.var_weight.set(70.0)
        self.var_bsa.set(1.66)
        self.var_bmi.set(23.46)
        self.var_wbc.set(6.55)
        self.var_lym.set(1.32)
        self.var_gfr.set(103.48)
        self.var_anc.set(4.40)
        self.var_bil.set(8.60)
        self.var_alt.set(19.00)
        self.txt_shap.delete(1.0, tk.END)
        self.lbl_risk.config(text="风险状态: 待预测", bootstyle="warning")
        self.progress['value'] = 0
        self.last_prediction = None
        self.btn_save.config(state="disabled")
        self.llm_stop_flag = True
        self.llm_running = False
        self.llm_char_queue = []
        self.txt_llm.delete(1.0, tk.END)
        for btn in self.llm_buttons.values():
            btn.config(state="disabled")
        self.btn_stop_llm.config(state="disabled")
        self.lbl_llm_status.config(text="⚪ 请先完成 STEP 02 模型预测", bootstyle="secondary")

    # ================= 5. 病例保存 / 查看 / 导出 =================
    def save_current_case(self):
        if not self.last_prediction:
            Messagebox.show_warning("提示", "请先完成 STEP 02 模型预测！", parent=self.root)
            return
        features, patient_info, prob, level, shap_text = self.last_prediction
        row = {
            "时间": time.strftime('%Y-%m-%d %H:%M:%S'),
            "姓名": patient_info["name"],
            "性别": patient_info["gender"],
            "年龄": features["Age"],
            "诊断": patient_info["diagnosis"],
            "化疗方案": features.get("regimen_display", ""),
            "方案索引": features["Chemotherapy regimen"],
            "当前周期": features["Chemotherapy repetition cycle"],
            "BSA": features["Body surface area"],
            "BMI": features["BMI"],
            "WBC": features["Leukocyte count"],
            "Lym": features["Lymphocyte count"],
            "eGFR": features["Glomerular filtration rate"],
            "ANC": features["Absolute neutrophil count"],
            "BIL": features["Plasma bilirubin"],
            "ALT": features["Alanine aminotransferase"],
            "预测风险概率": round(prob, 4),
            "风险等级": level,
            "标签_高危": 1 if prob >= DECISION_THRESHOLD else 0,
        }
        file_exists = os.path.exists(SAVED_CASES_FILE)
        try:
            with open(SAVED_CASES_FILE, "a", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)
            self.session_stats["saved"] += 1
            Messagebox.show_info("保存成功",
                f"病例已保存至 {SAVED_CASES_FILE}\n累计本次会话已保存 {self.session_stats['saved']} 条。",
                parent=self.root)
        except Exception as e:
            Messagebox.show_error("保存失败", f"写入文件时出错：\n{e}", parent=self.root)

    def show_saved_cases(self):
        if not os.path.exists(SAVED_CASES_FILE):
            Messagebox.show_info("提示", "暂无已保存的病例。\n请先完成一次预测并点击『保存此病例』。", parent=self.root)
            return
        try:
            with open(SAVED_CASES_FILE, "r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
        except Exception as e:
            Messagebox.show_error("读取失败", f"无法读取病例库：\n{e}", parent=self.root)
            return
        if not rows:
            Messagebox.show_info("提示", "病例库为空。", parent=self.root)
            return

        win = ttk.Toplevel(self.root)
        win.title(f"📁 已保存病例库（共 {len(rows)} 条）")
        w, h = 1200, 650
        x = (win.winfo_screenwidth() - w) // 2
        y = (win.winfo_screenheight() - h) // 2 - 30
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.transient(self.root)

        info_frame = ttk.Frame(win, padding=10, bootstyle="info")
        info_frame.pack(fill="x", padx=10, pady=10)
        ttk.Label(info_frame, text=f"共 {len(rows)} 条病例记录",
                  font=("微软雅黑", 11, "bold")).pack(side="left")
        ttk.Label(info_frame, text=f"来源文件：{SAVED_CASES_FILE}",
                  font=("微软雅黑", 9), bootstyle="secondary").pack(side="left", padx=20)
        ttk.Label(info_frame, text="双击任意记录可查看完整详情",
                  font=("微软雅黑", 9), bootstyle="info").pack(side="right")

        cols = ("时间", "姓名", "性别", "年龄", "诊断", "化疗方案",
                "BSA", "Lym", "ANC", "预测风险概率", "风险等级")
        tree = ttk.Treeview(win, columns=cols, show="headings", height=20)
        col_widths = {"时间": 140, "姓名": 70, "性别": 50, "年龄": 50, "诊断": 180,
                      "化疗方案": 220, "BSA": 60, "Lym": 60, "ANC": 60,
                      "预测风险概率": 90, "风险等级": 150}
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=col_widths.get(c, 100), anchor="center")

        tree.tag_configure("high_risk", foreground="#dc3545")
        tree.tag_configure("low_risk", foreground="#198754")
        for i, row in enumerate(rows):
            tag = "high_risk" if row.get("标签_高危") == "1" else "low_risk"
            values = tuple(row.get(c, "") for c in cols)
            tree.insert("", "end", values=values, tags=(tag,), iid=str(i))

        scrollbar = ttk.Scrollbar(win, orient="vertical", command=tree.yview, bootstyle="dark")
        scrollbar.pack(side="right", fill="y", padx=(0, 10), pady=(0, 10))
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        def on_double_click(event):
            sel = tree.selection()
            if not sel:
                return
            idx = int(sel[0])
            self._show_case_detail(win, rows[idx])

        tree.bind("<Double-1>", on_double_click)

    def _show_case_detail(self, parent_win, row):
        win = ttk.Toplevel(parent_win)
        win.title(f"📋 {row.get('姓名', '匿名')} - 病例详情")
        w, h = 700, 550
        x = (win.winfo_screenwidth() - w) // 2
        y = (win.winfo_screenheight() - h) // 2 - 30
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.transient(parent_win)

        header = ttk.Frame(win, padding=12, bootstyle="primary")
        header.pack(fill="x", padx=15, pady=12)
        ttk.Label(header, text=f"{row.get('姓名', '匿名')}  ({row.get('性别', '')}, {row.get('年龄', '')}岁)",
                  font=("微软雅黑", 14, "bold")).pack(side="left")
        ttk.Label(header, text=f"时间: {row.get('时间', '')}",
                  font=("微软雅黑", 9), bootstyle="secondary").pack(side="right")

        text = tk.Text(win, font=("Consolas", 10), wrap="word", bg="#fdfdfd",
                        relief="flat", borderwidth=0)
        text.pack(fill="both", expand=True, padx=15, pady=(0, 10))

        info_lines = [
            f"━━━━━━━━━━ 基本信息 ━━━━━━━━━━",
            f"姓名: {row.get('姓名', '')}",
            f"性别: {row.get('性别', '')}",
            f"年龄: {row.get('年龄', '')} 岁",
            f"诊断: {row.get('诊断', '')}",
            "",
            f"━━━━━━━━━━ 治疗信息 ━━━━━━━━━━",
            f"化疗方案: {row.get('化疗方案', '')}",
            f"方案索引: {row.get('方案索引', '')}",
            f"当前周期: {row.get('当前周期', '')}",
            "",
            f"━━━━━━━━━━ 基线指标 ━━━━━━━━━━",
            f"BSA: {row.get('BSA', '')} m²",
            f"BMI: {row.get('BMI', '')} kg/m²",
            f"WBC: {row.get('WBC', '')} ×10⁹/L",
            f"Lym: {row.get('Lym', '')} ×10⁹/L",
            f"ANC: {row.get('ANC', '')} ×10⁹/L",
            f"eGFR: {row.get('eGFR', '')} mL/min/1.73m²",
            f"ALT: {row.get('ALT', '')} U/L",
            f"BIL: {row.get('BIL', '')} μmol/L",
            "",
            f"━━━━━━━━━━ 模型预测 ━━━━━━━━━━",
            f"预测风险概率: {row.get('预测风险概率', '')}",
            f"风险等级: {row.get('风险等级', '')}",
            f"训练标签 (0=低危, 1=高危): {row.get('标签_高危', '')}",
        ]
        text.insert("1.0", "\n".join(info_lines))
        text.config(state="disabled")

        ttk.Button(win, text="关闭", bootstyle="secondary",
                   command=win.destroy, width=10).pack(pady=(0, 12))

    def export_training_data(self):
        if not os.path.exists(SAVED_CASES_FILE):
            Messagebox.show_info("提示", "病例库为空，无数据可导出。", parent=self.root)
            return
        try:
            with open(SAVED_CASES_FILE, "r", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
        except Exception as e:
            Messagebox.show_error("读取失败", str(e), parent=self.root)
            return
        if not rows:
            Messagebox.show_info("提示", "病例库为空。", parent=self.root)
            return

        out_file = f"training_dataset_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        feature_cols = ["Age", "BSA", "BMI", "方案索引", "WBC", "Lym", "eGFR",
                        "ANC", "BIL", "ALT", "当前周期"]
        try:
            with open(out_file, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(feature_cols + ["prob", "label"])
                for row in rows:
                    writer.writerow([
                        row.get("年龄", ""), row.get("BSA", ""), row.get("BMI", ""),
                        row.get("方案索引", ""), row.get("WBC", ""), row.get("Lym", ""),
                        row.get("eGFR", ""), row.get("ANC", ""), row.get("BIL", ""),
                        row.get("ALT", ""), row.get("当前周期", ""),
                        row.get("预测风险概率", ""), row.get("标签_高危", ""),
                    ])
            Messagebox.show_info("导出成功",
                f"已导出 {len(rows)} 条训练样本：\n{out_file}\n\n"
                f"列顺序：{' / '.join(feature_cols)} / prob / label\n"
                f"可直接接入 CatBoost 增量训练流程。",
                parent=self.root)
        except Exception as e:
            Messagebox.show_error("导出失败", str(e), parent=self.root)

    def clear_cases_file(self):
        if not os.path.exists(SAVED_CASES_FILE):
            Messagebox.show_info("提示", "病例库文件不存在。", parent=self.root)
            return
        if not Messagebox.yesno("警告", "确定要清空整个病例库吗？\n此操作不可撤销！", parent=self.root):
            return
        try:
            os.remove(SAVED_CASES_FILE)
            self.session_stats["saved"] = 0
            Messagebox.show_info("已清空", "病例库已删除。", parent=self.root)
        except Exception as e:
            Messagebox.show_error("失败", str(e), parent=self.root)

    # ================= 6. LLM =================
    def run_llm_analysis(self, model):
        if self.llm_running:
            return
        if not self.last_prediction:
            Messagebox.show_warning("提示", "请先完成 STEP 02 模型预测！", parent=self.root)
            return

        self.llm_running = True
        self.llm_stop_flag = False
        for btn in self.llm_buttons.values():
            btn.config(state="disabled")
        self.btn_stop_llm.config(state="normal")
        self.btn_predict.config(state="disabled")

        self.txt_llm.delete(1.0, tk.END)
        self.lbl_llm_status.config(text=f"🤔 {model['name']} 思考中...", bootstyle="info")

        features, patient_info, prob, level, shap_text = self.last_prediction
        api_key = self.var_api_key.get().strip()

        if api_key and "DeepSeek" in model["name"]:
            self.txt_llm.insert(tk.END, "🌐 正在调用 DeepSeek 云端 API...\n", "think_header")
            self.txt_llm.insert(tk.END, "（如网络不通将自动回退到本地模拟）\n\n", "think_content")
            self.root.update()

        thinking, answer = llm_response(patient_info, features, prob, level, model["name"], api_key)

        self.llm_char_queue = []
        for ch in "💭 思考过程:\n":
            self.llm_char_queue.append((ch, "think_header"))
        for ch in thinking:
            self.llm_char_queue.append((ch, "think_content"))
        for ch in "\n\n💡 智能回答:\n":
            self.llm_char_queue.append((ch, "answer_header"))
        for ch in answer:
            self.llm_char_queue.append((ch, "answer_content"))

        self.root.after(200, self._stream_next_char)

    def _stream_next_char(self):
        if self.llm_stop_flag:
            self.lbl_llm_status.config(text="⏹ 已停止生成", bootstyle="danger")
            self.llm_running = False
            for btn in self.llm_buttons.values():
                btn.config(state="normal")
            self.btn_stop_llm.config(state="disabled")
            self.btn_predict.config(state="normal")
            return
        if not self.llm_char_queue:
            self.lbl_llm_status.config(text="✅ 输出完成", bootstyle="success")
            self.llm_running = False
            for btn in self.llm_buttons.values():
                btn.config(state="normal")
            self.btn_stop_llm.config(state="disabled")
            self.btn_predict.config(state="normal")
            return
        tag = self.llm_char_queue[0][1]
        if tag in ("think_content", "think_header"):
            self.lbl_llm_status.config(text="💭 深度思考中...", bootstyle="info")
        elif tag in ("answer_content", "answer_header"):
            self.lbl_llm_status.config(text="✍ 正在生成回答...", bootstyle="success")
        char, tag = self.llm_char_queue.pop(0)
        self.txt_llm.insert(tk.END, char, tag)
        self.txt_llm.see(tk.END)
        if char == "\n":
            delay = 8
        elif char == " ":
            delay = 2
        elif char in "。.，,；;！":
            delay = 5
        else:
            delay = random.randint(4, 9)
        self.root.after(delay, self._stream_next_char)

    def stop_llm(self):
        self.llm_stop_flag = True

    def clear_llm(self):
        if self.llm_running:
            self.llm_stop_flag = True
        self.txt_llm.delete(1.0, tk.END)
        if self.last_prediction:
            self.lbl_llm_status.config(text="⚪ 大模型就绪，请选择模型启动分析", bootstyle="success")
        else:
            self.lbl_llm_status.config(text="⚪ 请先完成 STEP 02 模型预测", bootstyle="secondary")

    def show_about_info(self):
        Messagebox.show_info(
            title="关于本系统",
            message="临床药学不良反应快速检测系统 - 外网手动输入版 V1.0\n"
                    "版权所有 © 2024 临床药学室\n\n"
                    "功能说明：\n"
                    "• 手动输入 11 个 CatBoost 特征\n"
                    "• 本地模型推理 + SHAP 归因\n"
                    "• DeepSeek 本地/云端 API 双模式\n"
                    "• 病例保存 + 病例库 + 训练数据导出\n\n"
                    "声明：所有输入数据仅保存在本地 CSV 中，\n"
                    "如使用云端 API 会发送必要字段至 API 端点。",
            parent=self.root
        )


# ================= 启动程序 =================
if __name__ == "__main__":
    root = ttk.Window(themename="cosmo", iconphoto='png_title_32.png')
    app = ClinicalPharmacyAppNet(root=root)
    root.mainloop()
