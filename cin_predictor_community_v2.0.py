# -*- coding: utf-8 -*-
# =====================================================================
#  临床药学 CIN 风险智能评估系统（在线协同版 V2.0）
#  1127-2.py
# ---------------------------------------------------------------------
#  1127-2 修订（在 1127 版基础上，仅界面微调，其余功能不变）：
#  1. STEP 03 移除“导出本次分析报告 (txt)”按钮（该功能暂时弃用）；
#  2. STEP 03 模型按钮行调整为 3 个按钮：
#     · 第 1 个：仅显示 png_deepseek_128.png 图标，不显示任何文字
#       （仍为在线 DeepSeek-V3 · deepseek-chat，点击即调用在线 API）；
#     · 第 2 个：png_chatGPT_64.png 图标 + “GPT-6 Astra” 文本（预留接口）；
#     · 第 3 个：png_deepseek_64.png 图标 + “DeepSeek-r1:14b (Ollama)”
#       文本（预留接口）；预留按钮仅作展示，始终禁用；
# ---------------------------------------------------------------------
#  由 ttkb_clinic_wnet_1116-5.py（本地演示版）升级而来，主要改动：
#
#  1. STEP 02 不再使用本地 CatBoost 模型/模拟推理，而是实时对接在线
#     预测服务 http://39.96.172.15/（天津医大总医院 CIN CatBoost 模型，
#     Cancer Medicine 2026;15:e72020）：
#        - 将界面输入的 11 个指标打包为表单 POST 到该网站；
#        - 从响应 HTML 中抓取预测概率 "The probability of CIN is [x]"；
#        - 预测成功后立即抓取该网站动态生成的 SHAP 瀑布图
#          (static/shap.png，每次预测均重新绘制) 并在本机显示。
#  2. STEP 02 进度条改为指示真实的网络连接/推理/抓图阶段进度，
#     网络操作全部在后台线程执行，界面不再卡顿。
#  3. STEP 03 右侧大模型改为在线 DeepSeek API：
#        - deepseek-chat   (DeepSeek-V3，常规分析报告)
#        - deepseek-reasoner (DeepSeek-R1，输出真实推理链)
#        - 真·流式 SSE 输出；提示词包含患者基本信息、11 项指标、
#          CatBoost 输出与文献阈值方向，要求模型先核对再出报告；
#        - 支持 API Key 本机记忆、报告导出为 txt。
#  4. 其余主界面布局、病例保存 / 病例库 / 训练数据导出 / 菜单等
#     功能与风格保持不变；保存病例时同步存档 SHAP 瀑布图。
# ---------------------------------------------------------------------
#  依赖：ttkbootstrap、requests（Pillow 可选，用于 SHAP 图缩放显示）
#  仅限内部临床研究使用，预测结果不构成医疗决策依据。
# =====================================================================

import json
import os
import re
import csv
import time
import queue
import random
import base64
import threading
from datetime import datetime

import tkinter as tk
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from ttkbootstrap.dialogs import Messagebox

import requests

# PIL 用于 SHAP 图等比缩放显示；缺失时回退到 tkinter 原生 PNG 支持
try:
    from PIL import Image, ImageTk
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

# ================= 0. 常量定义 =================
APP_VERSION = "V2.0 (Online)"
APP_TITLE = "临床药学不良反应快速检测系统（在线协同版）CIN-Risk-Predictor-Community v2.0"

SAVED_CASES_FILE = "saved_cases.csv"
SHAP_SAVE_DIR = "shap_images"          # 病例存档时 SHAP 图保存目录
API_KEY_FILE = ".deepseek_key.json"    # 本机记忆的 DeepSeek API Key
LLM_ICON_H = 36                        # STEP03 模型按钮图标统一显示高度(px)，调小则整行更矮

# ---- 在线 CatBoost 预测服务 ----
SERVER_URL = "http://39.96.172.15/"
SHAP_URL = SERVER_URL + "static/shap.png"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/120.0.0.0 Safari/537.36")
REQ_TIMEOUT = 15          # 单次请求超时（秒）
REQ_RETRIES = 3           # 失败重试次数
SHAP_TIMEOUT = 20         # SHAP 图下载超时（秒）

# ---- DeepSeek 在线 API ----
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DECISION_THRESHOLD = 0.348   # 论文最优 Youden 阈值

# 从响应 HTML 抓取概率（形如  The probability of CIN is <strong>[0.62751]</strong>）
RE_PROB = re.compile(r"\[([0-9.eE+-]+)\]")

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

# 论文 SHAP 分析中的高风险方案族（紫杉醇+铂类为核心）
HIGH_RISK_REGIMENS = {0, 1, 2, 5, 8, 9, 10, 11, 12, 15, 17, 18, 22, 25, 27, 28, 29, 30, 32, 35, 36, 41, 51}

# 文献公开的关键特征阈值方向（Cancer Medicine 2026;15:e72020）
THR_BSA = 1.624     # BSA 超过该值风险上升
THR_LYM = 1.070     # 淋巴细胞低于该值风险上升
THR_BMI = 25.344    # BMI 低于该值风险上升
THR_ANC = 4.410     # 基线 ANC 低于该值风险上升

# 病例库字段（在 1116 版基础上最后新增 SHAP图 存档路径列）
CASE_FIELDS = [
    "时间", "姓名", "性别", "年龄", "诊断", "化疗方案", "方案索引", "当前周期",
    "BSA", "BMI", "WBC", "Lym", "eGFR", "ANC", "BIL", "ALT",
    "预测风险概率", "风险等级", "标签_高危", "SHAP图",
]


# ================= 1. 在线 CatBoost 预测客户端 =================
_thread_local = threading.local()


def _get_session():
    """每个线程独立的 requests 会话（与 v12 爬虫一致的连接复用策略）"""
    if not hasattr(_thread_local, "sess"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html"})
        _thread_local.sess = s
    return _thread_local.sess


def build_payload(features):
    """
    将界面特征字典打包为在线服务表单。
    数值字段统一 4 位小数字符串，分类字段为整数字符串
    （与 replicate_catboost_model-v12.py 中验证过的格式完全一致）。
    """
    return {
        "Age":                           f"{float(features['Age']):.4f}",
        "Body surface area":             f"{float(features['Body surface area']):.4f}",
        "BMI":                           f"{float(features['BMI']):.4f}",
        "Chemotherapy regimen":          str(int(round(float(features['Chemotherapy regimen'])))),
        "Leukocyte count":               f"{float(features['Leukocyte count']):.4f}",
        "Lymphocyte count":              f"{float(features['Lymphocyte count']):.4f}",
        "Glomerular filtration rate":    f"{float(features['Glomerular filtration rate']):.4f}",
        "Absolute neutrophil count":     f"{float(features['Absolute neutrophil count']):.4f}",
        "Plasma bilirubin":              f"{float(features['Plasma bilirubin']):.4f}",
        "Alanine aminotransferase":      f"{float(features['Alanine aminotransferase']):.4f}",
        "Chemotherapy repetition cycle": str(int(round(float(features['Chemotherapy repetition cycle'])))),
    }


def online_predict(features, timeout=REQ_TIMEOUT, max_retry=REQ_RETRIES):
    """
    向在线 CatBoost 服务提交 11 项指标并抓取预测概率。
    返回 (prob, elapsed_seconds, response_html)。
    失败时经过指数退避重试后抛出异常。
    """
    payload = build_payload(features)
    s = _get_session()
    last_err = None
    for attempt in range(1, max_retry + 1):
        try:
            t0 = time.time()
            r = s.post(SERVER_URL, data=payload, timeout=timeout)
            r.raise_for_status()
            elapsed = time.time() - t0
            m = RE_PROB.search(r.text)
            if not m:
                raise ValueError("服务器响应中未找到预测概率值（可能服务正在维护）")
            prob = float(m.group(1))
            if not (0.0 <= prob <= 1.0):
                raise ValueError(f"返回概率值异常: {prob}")
            return prob, elapsed, r.text
        except Exception as e:
            last_err = e
            if attempt < max_retry:
                time.sleep(0.5 * attempt + 0.2 * random.random())
    raise ConnectionError(
        f"在线预测服务连接失败（已重试 {max_retry} 次）：{last_err}\n"
        f"请检查本机网络，或稍后访问 {SERVER_URL} 确认服务状态。")


def fetch_shap_image(timeout=SHAP_TIMEOUT):
    """
    抓取在线服务在最近一次预测后动态生成的 SHAP 瀑布图 PNG 字节流。
    注意：该图为“最后一次预测”对应的结果，因此必须在预测成功后
    立即抓取，且多用户并发使用时可能互相覆盖（服务端单文件）。
    """
    s = _get_session()
    r = s.get(SHAP_URL, params={"t": str(int(time.time() * 1000))}, timeout=timeout)
    r.raise_for_status()
    ctype = r.headers.get("Content-Type", "")
    if "image" not in ctype:
        raise ValueError(f"SHAP 图返回内容异常（Content-Type={ctype}）")
    return r.content


# ================= 2. DeepSeek 在线 API 客户端 =================
def check_api_key(api_key):
    if not api_key or not api_key.strip():
        raise ValueError("请先在右侧输入 DeepSeek API Key（可在 platform.deepseek.com 申请）")
    return api_key.strip()


def deepseek_stream(api_key, model_id, system_prompt, user_prompt,
                    on_chunk, should_stop,
                    max_tokens=2400, temperature=0.4):
    """
    调用 DeepSeek 在线 API（流式 SSE），逐段回调输出。

    on_chunk(tag, text):  tag = "think"（R1 推理链） / "answer"（正式回答）
    should_stop():        返回 True 时中断生成
    返回 (answer_full, think_full)
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": True,
        "max_tokens": max_tokens,
    }
    # deepseek-reasoner (R1) 不接受 temperature 等采样参数
    if model_id == "deepseek-chat":
        body["temperature"] = temperature

    answer_full, think_full = [], []
    with requests.post(DEEPSEEK_URL, headers=headers, json=body,
                       stream=True, timeout=(10, 300)) as r:
        if r.status_code != 200:
            detail = r.text[:300]
            if r.status_code == 401:
                raise RuntimeError("API Key 无效或未充值（HTTP 401），请检查 Key。")
            raise RuntimeError(f"DeepSeek API 调用失败 HTTP {r.status_code}: {detail}")
        for raw in r.iter_lines(decode_unicode=True):
            if should_stop():
                break
            if not raw or not raw.startswith("data:"):
                continue
            data = raw[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            if rc:
                think_full.append(rc)
                on_chunk("think", rc)
            if ct:
                answer_full.append(ct)
                on_chunk("answer", ct)
    return "".join(answer_full), "".join(think_full)


def build_prompts(features, patient_info, prob, level):
    """
    构造发给 DeepSeek 的系统提示词 + 用户提示词。
    内容包括：患者基本信息、11 项基线指标、CatBoost 在线模型输出、
    决策阈值与文献阈值方向，并要求模型先核对再输出五段式报告。
    """
    sys_p = (
        "你是在三甲医院肿瘤内科与临床药学领域有 20 年经验的资深临床药师，"
        "擅长肺癌化疗的骨髓抑制风险管理。请基于用户提供的真实数据输出专业、"
        "严谨、可执行的中文药学分析报告：观点明确、逐条可落地、不虚构数据；"
        "凡超出给定数据范围的判断需明确标注为推测。报告面向医务工作者内部参考。"
    )

    regimen_name = features.get("regimen_display", "未选择")
    regimen_idx = features["Chemotherapy regimen"]
    risk_regimen = "属于" if regimen_idx in HIGH_RISK_REGIMENS else "不属于"
    bsa_flag = "高于阈值（风险↑）" if features["Body surface area"] > THR_BSA else "未超阈值"
    lym_flag = "低于阈值（风险↑）" if features["Lymphocyte count"] < THR_LYM else "未低于阈值"
    bmi_flag = "低于阈值（风险↑）" if features["BMI"] < THR_BMI else "未低于阈值"
    anc_flag = "低于阈值（风险↑）" if features["Absolute neutrophil count"] < THR_ANC else "未低于阈值"

    user_p = f"""请针对以下真实患者，核对 CatBoost 在线模型的风险预测并生成结构化药学分析报告。

【患者基本信息】
姓名: {patient_info.get('name', '未填')}；性别: {patient_info.get('gender', '未填')}；
年龄: {features['Age']} 岁；诊断: {patient_info.get('diagnosis', '未填')}；
化疗方案: {regimen_name}（方案编号 {regimen_idx}，文献高风险方案族判定：{risk_regimen}）；
当前化疗周期: 第 {features['Chemotherapy repetition cycle']} 周期。

【基线检验指标（CatBoost 模型输入，11 项）】
体表面积 BSA: {features['Body surface area']:.2f} m²（文献阈值 1.624，本例{bsa_flag}）
体质指数 BMI: {features['BMI']:.2f} kg/m²（文献阈值 25.344，本例{bmi_flag}）
白细胞 WBC: {features['Leukocyte count']:.2f} ×10⁹/L
中性粒细胞绝对值 ANC: {features['Absolute neutrophil count']:.2f} ×10⁹/L（文献阈值 4.410，本例{anc_flag}）
淋巴细胞 Lym: {features['Lymphocyte count']:.2f} ×10⁹/L（文献阈值 1.070，本例{lym_flag}）
肾小球滤过率 eGFR: {features['Glomerular filtration rate']:.2f} mL/min/1.73m²
总胆红素 BIL: {features['Plasma bilirubin']:.2f} μmol/L
丙氨酸转氨酶 ALT: {features['Alanine aminotransferase']:.2f} U/L

【在线 CatBoost 模型预测输出（Cancer Medicine 2026;15:e72020，AUC=0.849）】
预测 ≥3 度 CIN（ANC<1.0×10⁹/L）发生概率: {prob:.4f}（即 {prob*100:.1f}%）
决策阈值: 0.348（测试集最优 Youden 阈值）
模型风险分层: {level}

【任务要求】
第一步（核对）：结合上述指标与文献阈值方向，核验模型分层是否与临床直觉一致；
若认为存在偏差请说明理由与你的修正意见，不可盲从模型。
第二步（报告）：按以下结构输出，总长不超过 600 字：
一、风险核对与综合判断（含概率、阈值对比结论）
二、关键驱动因素分析（对照四个文献阈值逐项判断本例）
三、化疗方案与干预建议（剂量强度/RDI、G-CSF 预防时机与指征、营养支持）
四、监测与随访计划（血常规复查节点、升级干预的触发条件）
五、患者教育要点（预警信号与就医指征）
要求：专业、简洁、可直接执行；本报告仅供医务内部参考。"""
    return sys_p, user_p


# ================= 3. 主界面 =================
class ClinicalPharmacyAppOnline:
    def __init__(self, root):
        self.root = root
        self.root.title(f"{APP_TITLE} {APP_VERSION}")
        self.root.geometry("1200x700")
        self.root.resizable(False, False)
        self.root.pack_propagate(False)

        # 图片加载（带 fallback：缺失时回退到同系列图标，再失败则置 None）
        self.img_deepseek_128 = self._load_icon(
            (("png_deepseek_128.png", None), ("png_deepseek_64.png", 2)))
        self.img_chatgpt_64 = self._load_icon((("png_chatGPT_64.png", None),))
        self.img_deepseek_64 = self._load_icon((("png_deepseek_64.png", None),))

        # ---- 事件队列（后台线程 → UI）----
        self.q = queue.Queue()

        # ---- 模型按钮定义 ----
        #  icon_only: True=按钮仅显示图标不显示文字；
        #  reserved:  True=预留接口，仅作展示、始终禁用；
        #  btn_text:  按钮上显示的文字（可含 \n 换行），缺省用 name
        self.LLM_MODELS = [
            {"name": "DeepSeek-V3", "source": "在线 API · deepseek-chat",
             "model_id": "deepseek-chat", "png": self.img_deepseek_128,
             "icon_only": True, "reserved": False},
            {"name": "GPT-6 Astra", "source": "预留接口",
             "model_id": None, "png": self.img_chatgpt_64,
             "icon_only": False, "reserved": True,
             "btn_text": "GPT-6 Astra"},
            {"name": "DeepSeek-r1:14b (Ollama)", "source": "预留接口",
             "model_id": None, "png": self.img_deepseek_64,
             "icon_only": False, "reserved": True,
             "btn_text": "DeepSeek-r1:14b\n(Ollama)"},
        ]

        # 特征变量（默认值 = 论文 Table 1 中位基线）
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
        self.var_remember_key = ttk.BooleanVar(value=False)
        self._load_saved_key()

        # 状态
        self.last_prediction = None      # dict: features/patient_info/prob/level/summary/shap_bytes
        self.llm_running = False
        self.llm_stop_flag = threading.Event()
        self.llm_buttons = {}
        self._predicting = False

        # 进度条缓动目标
        self._prog_target = 0.0
        self._prog_hold = False          # True 时缓动不超过 target（等待阶段）
        self._prog_anim_on = False

        # SHAP 图显示引用（防 GC）
        self._shap_photo_small = None
        self._shap_photo_big = None
        self._shap_bytes = None

        self.session_stats = {"predicted": 0, "alerted": 0, "saved": 0}

        self.create_widgets()
        self._poll_queue()               # 启动队列轮询
        self._log_line(f"系统就绪。在线预测服务: {SERVER_URL}")

    @staticmethod
    def _load_icon(candidates, icon_h=LLM_ICON_H):
        """按候选顺序加载 PNG 图标，候选项为 (文件名, subsample倍数)；全部失败返回 None。
        有 PIL 时把图标等比缩放到统一高度 icon_h（不管源文件实际多大），
        使按钮行高由文字决定、保持紧凑一致；无 PIL 时退回 subsample 逐级减半（近似）"""
        for fname, sub in candidates:
            try:
                if _HAS_PIL:
                    pil = Image.open(fname)
                    w = max(1, round(pil.width * icon_h / pil.height))
                    pil = pil.resize((w, icon_h), Image.LANCZOS)
                    return ImageTk.PhotoImage(pil)
                img = tk.PhotoImage(file=fname)
                if sub:
                    img = img.subsample(sub, sub)
                while img.height() > icon_h:
                    img = img.subsample(2, 2)
                return img
            except Exception:
                continue
        return None

    # ------------------------------------------------ ----------
    #                    界 面 构 建
    # ------------------------------------------------ ----------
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

        mbtn_srv = ttk.Menubutton(menu_frame, text="服务", bootstyle="secondary")
        mbtn_srv.pack(side="left", padx=2, pady=2)
        menu_srv = tk.Menu(mbtn_srv, tearoff=0)
        menu_srv.add_command(label="🌐 测试在线预测服务连通性", command=self.test_server)
        menu_srv.add_command(label="🔗 在浏览器打开预测网站", command=self.open_server_page)
        mbtn_srv["menu"] = menu_srv

        # 会话统计（右侧）
        self.lbl_stats = ttk.Label(menu_frame, text="本次会话: 预测 0 | 高危 0 | 存档 0",
                                   bootstyle="secondary", font=("微软雅黑", 9))
        self.lbl_stats.pack(side="right", padx=8)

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
        # STEP 01: 患者信息与临床指标（布局与 1116 版一致）
        # ========================================================
        input_frame = ttk.Labelframe(left_frame, text=" STEP 01: 患者信息与临床指标（手动输入） ",
                                     padding=8, bootstyle="primary")
        input_frame.pack(fill="x", pady=(0, 4))

        r = 0
        ttk.Label(input_frame, text="姓名:", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_name, width=8, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="性别:", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Combobox(input_frame, textvariable=self.var_gender, values=["男", "女"], state="readonly", width=4, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="年龄:", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Spinbox(input_frame, from_=18, to=99, textvariable=self.var_age, width=4, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

        r = 1
        ttk.Label(input_frame, text="诊断:", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_diagnosis, width=10, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="化疗方案:", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Combobox(input_frame, textvariable=self.var_regimen, values=REGIMEN_DISPLAY,
                     state="readonly", width=15, bootstyle="info").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="周期:", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Spinbox(input_frame, from_=1, to=20, textvariable=self.var_cycle, width=4, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

        ttk.Separator(input_frame, orient="horizontal", bootstyle="primary").grid(row=2, column=0, columnspan=6, sticky="ew", pady=2)

        r = 3
        ttk.Label(input_frame, text="身高(cm):", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_height, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="体重(kg):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_weight, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Button(input_frame, text="📐 自动计算", bootstyle="info-outline",
                   command=self.auto_calc_bmi_bsa, width=10).grid(row=r, column=4, columnspan=2, sticky="w", padx=(2, 2), pady=2)

        r = 4
        ttk.Label(input_frame, text="BSA(m²):", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_bsa, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="BMI(kg/m²):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_bmi, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)

        ttk.Separator(input_frame, orient="horizontal", bootstyle="primary").grid(row=5, column=0, columnspan=6, sticky="ew", pady=2)

        r = 6
        ttk.Label(input_frame, text="WBC(×10⁹/L):", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_wbc, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="ANC(×10⁹/L):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_anc, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="Lym(×10⁹/L):", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_lym, width=5, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

        r = 7
        ttk.Label(input_frame, text="eGFR:", bootstyle="secondary").grid(row=r, column=0, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_gfr, width=5, bootstyle="secondary").grid(row=r, column=1, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="ALT(U/L):", bootstyle="secondary").grid(row=r, column=2, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_alt, width=5, bootstyle="secondary").grid(row=r, column=3, sticky="w", padx=(0, 4), pady=2)
        ttk.Label(input_frame, text="BIL(μmol/L):", bootstyle="secondary").grid(row=r, column=4, sticky="e", padx=(2, 1), pady=2)
        ttk.Entry(input_frame, textvariable=self.var_bil, width=5, bootstyle="secondary").grid(row=r, column=5, sticky="w", padx=(0, 2), pady=2)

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
        # STEP 02: 在线 CatBoost 预测 + SHAP 瀑布图抓取
        # ========================================================
        predict_frame = ttk.Labelframe(left_frame, text=" STEP 02: 在线 CatBoost 预测 (39.96.172.15) 与 SHAP 归因 ",
                                       padding=8, bootstyle="danger")
        predict_frame.pack(fill="both", expand=True)

        top_bar = ttk.Frame(predict_frame)
        top_bar.pack(fill="x", pady=(0, 2))
        self.btn_predict = ttk.Button(top_bar, text="🚀 上传指标至在线模型预测",
                                      bootstyle="danger", command=self.run_prediction, width=26)
        self.btn_predict.pack(side="left", padx=(0, 6))
        self.progress = ttk.Progressbar(top_bar, length=200, bootstyle="danger-striped",
                                        mode="determinate", maximum=100, value=0)
        self.progress.pack(side="left", fill="x", expand=True)
        self.lbl_progress = ttk.Label(top_bar, text="待开始", width=26,
                                      bootstyle="secondary", font=("微软雅黑", 8))
        self.lbl_progress.pack(side="left", padx=(6, 0))

        self.lbl_risk = ttk.Label(predict_frame, text="风险状态: 待预测",
                                  font=("微软雅黑", 12, "bold"), bootstyle="warning",
                                  width=40, anchor="center")
        self.lbl_risk.pack(pady=2)

        # 左：连接日志 / 结果摘要 ；右：SHAP 瀑布图
        result_row = ttk.Frame(predict_frame)
        result_row.pack(fill="both", expand=True)
        result_row.grid_columnconfigure(0, weight=1)
        result_row.grid_columnconfigure(1, weight=0)

        text_border = ttk.Frame(result_row, bootstyle="secondary", padding=1)
        text_border.grid(row=0, column=0, sticky="nsew", padx=(2, 4))
        self.txt_shap = tk.Text(text_border, height=9, width=34, font=("Consolas", 9),
                                bg="#fdfdfd", relief="flat", borderwidth=0,
                                state="disabled", wrap="word")
        self.txt_shap.pack(fill="both", expand=True)
        self.txt_shap.tag_config("log", foreground="#555555", font=("Consolas", 9))
        self.txt_shap.tag_config("ok", foreground="#198754", font=("Consolas", 9, "bold"))
        self.txt_shap.tag_config("err", foreground="#dc3545", font=("Consolas", 9, "bold"))
        self.txt_shap.tag_config("hint", foreground="#0d6efd", font=("Consolas", 9))
        self.txt_shap.tag_config("head", foreground="#212529", font=("Consolas", 9, "bold"))

        shap_border = ttk.Frame(result_row, bootstyle="secondary", padding=1)
        shap_border.grid(row=0, column=1, sticky="ns")
        self.lbl_shap = ttk.Label(shap_border, text="SHAP 瀑布图\n\n完成在线预测后\n自动从服务端抓取\n\n（点击查看大图 / 保存）",
                                  anchor="center", bootstyle="secondary",
                                  font=("微软雅黑", 9), width=22)
        self.lbl_shap.pack(ipadx=4, ipady=4, fill="both", expand=True)
        self.lbl_shap.bind("<Button-1>", self.show_shap_window)

        # ========== 右侧：STEP 03 在线大模型 ==========
        right_frame = ttk.Frame(main_frame)
        right_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))

        llm_frame = ttk.Labelframe(right_frame, text=" STEP 03: DeepSeek 在线药学智能决策支持 ",
                                   padding=10, bootstyle="success")
        llm_frame.pack(fill="both", expand=True)

        # ---- 模型按钮 ----
        #  第 1 个：仅 png_deepseek_128.png 图标（在线 DeepSeek-V3，可点击）；
        #  第 2/3 个：图标+文字（GPT-6 Astra / DeepSeek-r1:14b Ollama），
        #  预留接口仅展示、始终禁用；图标缺失时回退为纯文本按钮。
        #  按钮使用专用样式 Model.TButton（克隆 success-outline 配色、
        #  字号略小），保证长文本 “DeepSeek-r1:14b (Ollama)” 不被截断。
        st = ttk.Style()
        base = "success.Outline.TButton"
        cfg, mp = {}, {}
        for opt in ("foreground", "background", "bordercolor", "lightcolor",
                    "darkcolor", "focuscolor", "focuswidth", "padding",
                    "borderwidth", "embossed", "width"):
            v = st.lookup(base, opt)
            if v:
                cfg[opt] = v
            try:
                m = st.map(base, opt)
            except Exception:
                m = None
            if m:
                mp[opt] = m
        st.configure("Model.TButton", font=("微软雅黑", 8), **cfg)
        if mp:
            st.map("Model.TButton", **mp)

        btn_frame = ttk.Frame(llm_frame)
        btn_frame.pack(fill="x", pady=(0, 4))
        for model in self.LLM_MODELS:
            btn = ttk.Button(
                btn_frame,
                style="Model.TButton",
                state="disabled",           # 预测完成前统一禁用
            )
            if not model["reserved"]:
                btn.config(command=lambda m=model: self.run_llm_analysis(m))
            if model["png"] is not None and model["icon_only"]:
                btn.config(image=model["png"])
                btn.pack(side="left", expand=True, fill="both", padx=2, ipady=4)
            elif model["png"] is not None:
                btn.config(image=model["png"],
                           text=model.get("btn_text", model["name"]),
                           compound="left")
                btn.pack(side="left", expand=True, fill="both", padx=2, ipady=4)
            else:
                btn.config(text=f"{model.get('btn_text', model['name'])}\n({model['source']})")
                btn.pack(side="left", expand=True, fill="both", padx=2, ipady=4)
            self.llm_buttons[model["name"]] = btn

        # ---- API Key ----
        api_bar = ttk.Frame(llm_frame)
        api_bar.pack(fill="x", pady=(0, 2))
        ttk.Label(api_bar, text="🔑 API Key:",
                  font=("微软雅黑", 9), bootstyle="secondary").pack(side="left", padx=(0, 5))
        ttk.Entry(api_bar, textvariable=self.var_api_key, width=34, show="●",
                  bootstyle="secondary").pack(side="left", fill="x", expand=True)
        ttk.Checkbutton(api_bar, text="本机记住", variable=self.var_remember_key,
                        bootstyle="secondary").pack(side="left", padx=(5, 0))

        # ---- 状态栏 ----
        self.lbl_llm_status = ttk.Label(
            llm_frame, text="⚪ 请先完成 STEP 02 在线预测",
            font=("微软雅黑", 9, "bold"), bootstyle="secondary", anchor="center"
        )
        self.lbl_llm_status.pack(fill="x", pady=(0, 3))

        ttk.Separator(llm_frame, orient="horizontal", bootstyle="success").pack(fill="x", pady=2)

        # ---- 流式输出区 ----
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

    # ------------------------------------------------ ----------
    #                 日志 / 进度 辅助（UI 线程内调用）
    # ------------------------------------------------ ----------
    def _log_line(self, text, tag="log"):
        self.txt_shap.configure(state="normal")
        ts = datetime.now().strftime("%H:%M:%S")
        self.txt_shap.insert(tk.END, f"[{ts}] {text}\n", tag)
        self.txt_shap.see(tk.END)
        self.txt_shap.configure(state="disabled")

    def _clear_log(self):
        self.txt_shap.configure(state="normal")
        self.txt_shap.delete(1.0, tk.END)
        self.txt_shap.configure(state="disabled")

    def _set_progress(self, pct, msg=None):
        """设置进度目标（缓动动画在 _animate_progress 中完成）"""
        self._prog_target = float(pct)
        if msg is not None:
            self.lbl_progress.config(text=msg)
        self._ensure_anim()

    def _snap_progress(self, pct, msg=None):
        """进度条直接归位（用于失败/重置，不做缓动）"""
        self._prog_target = float(pct)
        self.progress.config(value=pct)
        if msg is not None:
            self.lbl_progress.config(text=msg)

    def _animate_progress(self):
        """进度条向目标值缓动；到达目标后停止（新阶段事件会经 _ensure_anim 重启）"""
        cur = float(self.progress["value"])
        tgt = self._prog_target
        if abs(tgt - cur) > 0.4:
            self.progress["value"] = cur + (tgt - cur) * 0.14
            self.root.after(40, self._animate_progress)
        else:
            self.progress["value"] = tgt
            self._prog_anim_on = False

    def _ensure_anim(self):
        if not self._prog_anim_on:
            self._prog_anim_on = True
            self.root.after(40, self._animate_progress)

    def _update_stats(self):
        self.lbl_stats.config(text=("本次会话: 预测 %d | 高危 %d | 存档 %d"
                                    % (self.session_stats["predicted"],
                                       self.session_stats["alerted"],
                                       self.session_stats["saved"])))

    def _set_llm_buttons_state(self, state):
        """统一设置模型按钮状态；预留接口按钮始终保持禁用（仅展示）"""
        for model in self.LLM_MODELS:
            btn = self.llm_buttons.get(model["name"])
            if btn is None:
                continue
            btn.config(state="disabled" if model.get("reserved") else state)

    # ------------------------------------------------ ----------
    #                STEP 02：在线预测（后台线程）
    # ------------------------------------------------ ----------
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
        for k, lo, hi in [("Age", 18, 99), ("Leukocyte count", 0.1, 60),
                          ("Lymphocyte count", 0.01, 20),
                          ("Absolute neutrophil count", 0.01, 40),
                          ("Glomerular filtration rate", 1, 250),
                          ("Plasma bilirubin", 0, 100),
                          ("Alanine aminotransferase", 0, 1000)]:
            if not (lo <= features[k] <= hi):
                raise ValueError(f"{k}={features[k]} 超出合理范围 [{lo}, {hi}]")
        return features, patient_info

    def run_prediction(self):
        if self._predicting:
            return
        try:
            features, patient_info = self._read_all_fields()
        except Exception as e:
            Messagebox.show_warning("输入有误", str(e), parent=self.root)
            return

        self._predicting = True
        self.btn_predict.config(text="⚙️ 在线推理中...", state="disabled")
        self.btn_save.config(state="disabled")
        self._set_llm_buttons_state("disabled")
        self.lbl_llm_status.config(text="⚪ 等待在线预测完成...", bootstyle="secondary")

        self._clear_log()
        self._shap_bytes = None
        self.lbl_shap.config(text="SHAP 瀑布图抓取中...",
                             image="", bootstyle="secondary")
        self._shap_photo_small = None
        self._shap_photo_big = None

        self.progress.config(bootstyle="danger-striped")
        self._set_progress(5, "校验输入...")
        self._log_line(f"患者: {patient_info['name']} | 方案: {features['regimen_display']}")

        t = threading.Thread(target=self._worker_predict,
                             args=(features, patient_info), daemon=True)
        t.start()

    def _worker_predict(self, features, patient_info):
        """后台线程：上传 → 等待推理 → 解析概率 → 抓取 SHAP 图"""
        try:
            self.q.put(("prog", 12, "连接 39.96.172.15 ..."))
            self.q.put(("log", f"已建立参数包（11 项指标），正在连接在线预测服务...", "log"))
            self.q.put(("prog", 45, "上传指标，等待服务器推理..."))

            prob, elapsed, html = online_predict(features)
            self.q.put(("prog", 70, "解析预测结果..."))
            self.q.put(("log", f"服务器响应耗时 {elapsed:.2f}s，预测概率 = {prob:.5f}", "ok"))

            level = "高危 (重度骨髓抑制风险)" if prob >= DECISION_THRESHOLD else "低危"
            self.q.put(("prog", 75, "抓取 SHAP 瀑布图..."))
            try:
                shap_bytes = fetch_shap_image()
                self.q.put(("log", f"SHAP 瀑布图抓取成功（{len(shap_bytes) // 1024} KB）", "ok"))
            except Exception as e:
                shap_bytes = None
                self.q.put(("log", f"SHAP 图抓取失败（不影响概率结果）: {e}", "err"))
            self.q.put(("prog", 95, "生成结果摘要..."))
            self.q.put(("pred_done", features, patient_info, prob, level, shap_bytes))
        except Exception as e:
            self.q.put(("pred_fail", str(e)))

    def _finish_prediction(self, features, patient_info, prob, level, shap_bytes):
        """UI 线程：预测结果落地"""
        prob_pct = prob * 100
        self._predicting = False
        self.btn_predict.config(text="🚀 上传指标至在线模型预测", state="normal")

        if prob >= DECISION_THRESHOLD:
            self.lbl_risk.config(text=f"风险状态: {level} ({prob_pct:.1f}%)", bootstyle="danger")
            self.session_stats["alerted"] += 1
        else:
            self.lbl_risk.config(text=f"风险状态: {level} ({prob_pct:.1f}%)", bootstyle="success")
        self.session_stats["predicted"] += 1
        self._update_stats()

        # ---- 结果摘要 + 文献阈值方向提示 ----
        gap = (prob - DECISION_THRESHOLD) * 100
        lines = [
            ("【在线 CatBoost 预测结果】", "head"),
            (f"≥3度 CIN 发生概率: {prob:.5f} ({prob_pct:.1f}%)", "head"),
            (f"决策阈值: 0.348 | 分层: {level}", "head"),
            (f"距阈值: {gap:+.1f} 个百分点", "log"),
            ("", "log"),
            ("【文献阈值方向提示（供核对）】", "hint"),
        ]
        if features["Body surface area"] > THR_BSA:
            lines.append((f"· BSA {features['Body surface area']:.2f} > 1.624 → 风险↑", "hint"))
        if features["Lymphocyte count"] < THR_LYM:
            lines.append((f"· Lym {features['Lymphocyte count']:.2f} < 1.070 → 风险↑", "hint"))
        if features["BMI"] < THR_BMI:
            lines.append((f"· BMI {features['BMI']:.2f} < 25.344 → 风险↑", "hint"))
        if features["Absolute neutrophil count"] < THR_ANC:
            lines.append((f"· ANC {features['Absolute neutrophil count']:.2f} < 4.410 → 风险↑", "hint"))
        if int(features["Chemotherapy regimen"]) in HIGH_RISK_REGIMENS:
            lines.append((f"· 方案 {features['regimen_display']} 属高风险族 → 风险↑", "hint"))
        lines.append(("", "log"))
        lines.append(("精确逐特征贡献请见右侧 SHAP 瀑布图。", "log"))

        self.txt_shap.configure(state="normal")
        for txt, tag in lines:
            self.txt_shap.insert(tk.END, txt + "\n", tag)
        self.txt_shap.configure(state="disabled")

        # ---- SHAP 图显示 ----
        if shap_bytes:
            self._show_shap_image(shap_bytes)

        self.last_prediction = {
            "features": features, "patient_info": patient_info,
            "prob": prob, "level": level, "shap_bytes": shap_bytes,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.btn_save.config(state="normal")
        self._set_llm_buttons_state("normal")
        self.lbl_llm_status.config(text="⚪ 大模型就绪，请选择 DeepSeek 模型启动分析", bootstyle="success")
        self._set_progress(100, "完成 ✓")

    def _fail_prediction(self, err):
        self._predicting = False
        self.btn_predict.config(text="🚀 上传指标至在线模型预测", state="normal")
        self.progress.config(bootstyle="danger")
        self._snap_progress(0, "连接失败 ✗")
        self._log_line(err, "err")
        self.lbl_risk.config(text="风险状态: 在线预测失败", bootstyle="danger")
        self.lbl_llm_status.config(text="⚪ 请先完成 STEP 02 在线预测", bootstyle="secondary")
        Messagebox.show_error("在线预测失败", err, parent=self.root)

    # ------------------------------------------------ ----------
    #                  SHAP 图显示 / 大图窗口
    # ------------------------------------------------ ----------
    def _show_shap_image(self, png_bytes):
        self._shap_bytes = png_bytes
        try:
            if _HAS_PIL:
                img = Image.open(__import__("io").BytesIO(png_bytes)).convert("RGBA")
                w = 300
                h = int(img.height * w / img.width)
                small = img.resize((w, h), Image.LANCZOS)
                self._shap_photo_small = ImageTk.PhotoImage(small)
            else:
                self._shap_photo_small = tk.PhotoImage(
                    data=base64.b64encode(png_bytes).decode("ascii"))
            self.lbl_shap.config(image=self._shap_photo_small, text="",
                                 bootstyle="secondary")
        except Exception as e:
            self.lbl_shap.config(text=f"SHAP 图解码失败: {e}", image="",
                                 bootstyle="secondary")

    def show_shap_window(self, event=None):
        if not self._shap_bytes:
            return
        win = ttk.Toplevel(self.root)
        win.title("SHAP 瀑布图（本次在线预测）")
        win.transient(self.root)
        try:
            if _HAS_PIL:
                img = Image.open(__import__("io").BytesIO(self._shap_bytes))
                self._shap_photo_big = ImageTk.PhotoImage(img)
            else:
                self._shap_photo_big = tk.PhotoImage(
                    data=base64.b64encode(self._shap_bytes).decode("ascii"))
            ttk.Label(win, image=self._shap_photo_big, bootstyle="secondary").pack(padx=10, pady=10)
        except Exception as e:
            ttk.Label(win, text=f"图片显示失败: {e}", bootstyle="danger").pack(padx=20, pady=20)

        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(bar, text="💾 另存为 PNG", bootstyle="success-outline",
                   command=lambda: self._save_shap_png(win)).pack(side="left", padx=(0, 8))
        ttk.Label(win, text="提示：该图为服务端针对最近一次预测动态生成",
                  bootstyle="secondary", font=("微软雅黑", 8)).pack(side="left")

    def _save_shap_png(self, parent):
        if not self._shap_bytes:
            return
        os.makedirs(SHAP_SAVE_DIR, exist_ok=True)
        fname = os.path.join(SHAP_SAVE_DIR,
                             f"shap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        try:
            with open(fname, "wb") as f:
                f.write(self._shap_bytes)
            Messagebox.show_info("保存成功", f"SHAP 瀑布图已保存至:\n{fname}", parent=parent)
        except Exception as e:
            Messagebox.show_error("保存失败", str(e), parent=parent)

    # ------------------------------------------------ ----------
    #                     事件队列轮询（UI 主循环）
    # ------------------------------------------------ ----------
    def _poll_queue(self):
        try:
            while True:
                ev = self.q.get_nowait()
                kind = ev[0]
                if kind == "log":
                    self._log_line(ev[1], ev[2])
                elif kind == "prog":
                    self._set_progress(ev[1], ev[2])
                elif kind == "pred_done":
                    self._finish_prediction(*ev[1:])
                elif kind == "pred_fail":
                    self._fail_prediction(ev[1])
                elif kind == "llm_chunk":
                    self._append_llm_chunk(ev[1], ev[2])
                elif kind == "llm_done":
                    self._finish_llm(ev[1])
                elif kind == "llm_fail":
                    self._fail_llm(ev[1])
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    # ------------------------------------------------ ----------
    #                  测试在线服务连通性
    # ------------------------------------------------ ----------
    def test_server(self):
        self._clear_log()
        self._log_line("正在测试在线预测服务连通性（金标准样例，期望 0.62751）...", "log")
        self.btn_predict.config(state="disabled")

        def worker():
            gold = {
                "Age": 68.0, "Body surface area": 2.11, "BMI": 18.36,
                "Chemotherapy regimen": 10, "Leukocyte count": 6.38,
                "Lymphocyte count": 1.18, "Glomerular filtration rate": 79.55,
                "Absolute neutrophil count": 3.62, "Plasma bilirubin": 11.5,
                "Alanine aminotransferase": 14.83,
                "Chemotherapy repetition cycle": 3.0,
            }
            try:
                prob, elapsed, _ = online_predict(gold)
                ok = abs(prob - 0.62751) < 0.01
                verdict = "一致，服务正常" if ok else "存在偏差，请谨慎使用"
                self.q.put(("log",
                            f"金标准期望 0.62751 | 实测 {prob:.5f} | 耗时 {elapsed:.2f}s → {verdict}",
                            "ok" if ok else "err"))
            except Exception as e:
                self.q.put(("log", str(e), "err"))

        def waiter(task):
            if task.is_alive():
                self.root.after(400, waiter, task)
            else:
                self.btn_predict.config(state="normal")

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.root.after(500, waiter, t)

    def open_server_page(self):
        import webbrowser
        webbrowser.open(SERVER_URL)

    # ------------------------------------------------ ----------
    #           自动计算 BMI / BSA（Mosteller 公式）
    # ------------------------------------------------ ----------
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
        self._clear_log()
        self._log_line("输入已清空。", "log")
        self.lbl_risk.config(text="风险状态: 待预测", bootstyle="warning")
        self.progress.config(bootstyle="danger-striped")
        self._snap_progress(0, "待开始")
        self._shap_bytes = None
        self._shap_photo_small = None
        self.lbl_shap.config(text="SHAP 瀑布图\n\n完成在线预测后\n自动从服务端抓取\n\n（点击查看大图 / 保存）",
                             image="", bootstyle="secondary")
        self.last_prediction = None
        self.btn_save.config(state="disabled")
        self.txt_llm.delete(1.0, tk.END)
        self._set_llm_buttons_state("disabled")
        self.btn_stop_llm.config(state="disabled")
        self.lbl_llm_status.config(text="⚪ 请先完成 STEP 02 在线预测", bootstyle="secondary")

    # ------------------------------------------------ ----------
    #                病例保存 / 查看 / 导出（含 SHAP 存档）
    # ------------------------------------------------ ----------
    def save_current_case(self):
        if not self.last_prediction:
            Messagebox.show_warning("提示", "请先完成 STEP 02 在线预测！", parent=self.root)
            return
        p = self.last_prediction
        features, patient_info = p["features"], p["patient_info"]
        prob, level = p["prob"], p["level"]

        # 存档 SHAP 图
        shap_path = ""
        if p.get("shap_bytes"):
            os.makedirs(SHAP_SAVE_DIR, exist_ok=True)
            safe_name = re.sub(r'[\\/:*?"<>| ]', "_", patient_info["name"])[:20]
            shap_path = os.path.join(
                SHAP_SAVE_DIR,
                f"shap_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}.png")
            try:
                with open(shap_path, "wb") as f:
                    f.write(p["shap_bytes"])
            except Exception:
                shap_path = ""

        row = {
            "时间": p.get("time", time.strftime('%Y-%m-%d %H:%M:%S')),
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
            "预测风险概率": round(prob, 5),
            "风险等级": level,
            "标签_高危": 1 if prob >= DECISION_THRESHOLD else 0,
            "SHAP图": shap_path,
        }
        file_exists = os.path.exists(SAVED_CASES_FILE)
        try:
            with open(SAVED_CASES_FILE, "a", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=CASE_FIELDS, restval="")
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)
            self.session_stats["saved"] += 1
            self._update_stats()
            msg = (f"病例已保存至 {SAVED_CASES_FILE}\n"
                   f"累计本次会话已保存 {self.session_stats['saved']} 条。")
            if shap_path:
                msg += f"\nSHAP 图已存档:\n{shap_path}"
            Messagebox.show_info("保存成功", msg, parent=self.root)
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
        w, h = 700, 600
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

        body = ttk.Frame(win)
        body.pack(fill="both", expand=True, padx=15)

        text = tk.Text(body, font=("Consolas", 10), wrap="word", bg="#fdfdfd",
                       relief="flat", borderwidth=0, height=22)
        text.pack(side="left", fill="both", expand=True)

        # 若存档了 SHAP 图则尝试显示
        shap_file = row.get("SHAP图", "")
        if shap_file and os.path.exists(shap_file) and _HAS_PIL:
            try:
                img = Image.open(shap_file)
                w0 = 400
                img = img.resize((w0, int(img.height * w0 / img.width)), Image.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                ttk.Label(body, image=photo, bootstyle="secondary").pack(
                    side="right", padx=(10, 0), anchor="n")
                win._case_shap_photo = photo  # 防 GC
            except Exception:
                pass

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
            f"SHAP 瀑布图: {row.get('SHAP图', '(未存档)')}",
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
            self._update_stats()
            Messagebox.show_info("已清空", "病例库已删除。", parent=self.root)
        except Exception as e:
            Messagebox.show_error("失败", str(e), parent=self.root)

    # ------------------------------------------------ ----------
    #          STEP 03：DeepSeek 在线 API（真流式输出）
    # ------------------------------------------------ ----------
    def _load_saved_key(self):
        try:
            if os.path.exists(API_KEY_FILE):
                with open(API_KEY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                key = data.get("api_key", "")
                if key:
                    self.var_api_key.set(key)
                    self.var_remember_key.set(True)
        except Exception:
            pass

    def _save_or_clear_key(self):
        try:
            if self.var_remember_key.get():
                with open(API_KEY_FILE, "w", encoding="utf-8") as f:
                    json.dump({"api_key": self.var_api_key.get().strip()}, f)
            else:
                if os.path.exists(API_KEY_FILE):
                    os.remove(API_KEY_FILE)
        except Exception:
            pass

    def run_llm_analysis(self, model):
        if self.llm_running:
            return
        if not self.last_prediction:
            Messagebox.show_warning("提示", "请先完成 STEP 02 在线预测！", parent=self.root)
            return
        try:
            api_key = check_api_key(self.var_api_key.get())
        except ValueError as e:
            Messagebox.show_warning("缺少 API Key", str(e), parent=self.root)
            return
        self._save_or_clear_key()

        p = self.last_prediction
        sys_p, user_p = build_prompts(p["features"], p["patient_info"], p["prob"], p["level"])

        self.llm_running = True
        self.llm_stop_flag.clear()
        self._set_llm_buttons_state("disabled")
        self.btn_stop_llm.config(state="normal")
        self.btn_predict.config(state="disabled")
        self.btn_save.config(state="disabled")

        self.txt_llm.delete(1.0, tk.END)
        self.lbl_llm_status.config(text=f"🌐 {model['name']} 连接中（在线 API 流式输出）...", bootstyle="info")
        self.txt_llm.insert(tk.END, f"── {model['name']} · {model['source']} ──\n", "think_header")

        if model["model_id"] == "deepseek-reasoner":
            self.txt_llm.insert(tk.END, "💭 思考过程 (R1 实时推理链):\n", "think_header")

        t = threading.Thread(target=self._worker_llm,
                             args=(api_key, model, sys_p, user_p), daemon=True)
        t.start()

    def _worker_llm(self, api_key, model, sys_p, user_p):
        """后台线程：调用 DeepSeek 流式 API，通过队列向 UI 逐段推送"""
        try:
            def on_chunk(tag, text):
                self.q.put(("llm_chunk", tag, text))

            t0 = time.time()
            answer, think = deepseek_stream(
                api_key, model["model_id"], sys_p, user_p,
                on_chunk=on_chunk, should_stop=self.llm_stop_flag.is_set)
            dt = time.time() - t0
            self.q.put(("llm_done", {"model": model["name"], "seconds": dt,
                                     "answer": answer, "think": think,
                                     "stopped": self.llm_stop_flag.is_set()}))
        except Exception as e:
            self.q.put(("llm_fail", str(e)))

    def _append_llm_chunk(self, tag, text):
        ui_tag = "think_content" if tag == "think" else "answer_content"
        self.txt_llm.insert(tk.END, text, ui_tag)
        self.txt_llm.see(tk.END)
        if tag == "think":
            self.lbl_llm_status.config(text="💭 R1 深度思考中（实时推理链）...", bootstyle="info")
        else:
            # R1 首段正式回答输出前插入标题分隔
            if not getattr(self, "_answer_header_written", False):
                self._answer_header_written = True
                self.txt_llm.insert(tk.END, "\n\n💡 正式分析报告:\n", "answer_header")
            self.lbl_llm_status.config(text="✍ 正在生成正式报告...", bootstyle="success")

    def _finish_llm(self, info):
        self.llm_running = False
        self._answer_header_written = False
        self._set_llm_buttons_state("normal")
        self.btn_stop_llm.config(state="disabled")
        self.btn_predict.config(state="normal")
        self.btn_save.config(state="normal")
        state_txt = "已手动停止" if info.get("stopped") else "输出完成"
        self.lbl_llm_status.config(
            text=f"✅ {state_txt} · 用时 {info['seconds']:.1f}s · {info['model']}",
            bootstyle="success" if not info.get("stopped") else "warning")

    def _fail_llm(self, err):
        self.llm_running = False
        self._answer_header_written = False
        self.txt_llm.insert(tk.END, f"\n\n[调用失败] {err}\n", "think_header")
        self._set_llm_buttons_state("normal")
        self.btn_stop_llm.config(state="disabled")
        self.btn_predict.config(state="normal")
        self.btn_save.config(state="normal")
        self.lbl_llm_status.config(text="✗ DeepSeek API 调用失败", bootstyle="danger")

    def stop_llm(self):
        self.llm_stop_flag.set()

    def clear_llm(self):
        if self.llm_running:
            self.llm_stop_flag.set()
        self.txt_llm.delete(1.0, tk.END)
        self._answer_header_written = False
        if self.last_prediction:
            self.lbl_llm_status.config(text="⚪ 大模型就绪，请选择 DeepSeek 模型启动分析", bootstyle="success")
        else:
            self.lbl_llm_status.config(text="⚪ 请先完成 STEP 02 在线预测", bootstyle="secondary")

    # ------------------------------------------------ ----------
    #                          关于
    # ------------------------------------------------ ----------
    def show_about_info(self):
        Messagebox.show_info(
            title="关于本系统",
            message=(f"临床药学不良反应快速检测系统 - 在线协同版 {APP_VERSION}\n"
                     "版权所有 © 2024 蚌埠医科大学第二附属医院临床药学室\n\n"
                     "功能说明：\n"
                     "• 手动输入 11 个特征，实时上传至在线 CatBoost 模型\n"
                     f"  （{SERVER_URL}，Cancer Medicine 2026;15:e72020）\n"
                     "• 自动抓取服务端动态生成的 SHAP 瀑布图\n"
                     "• DeepSeek 在线 API 流式药学分析报告"
                     "（GPT-6 Astra / Ollama 按钮为预留接口）\n"
                     "• 病例保存 + SHAP 图存档 + 病例库 + 训练数据导出\n\n"
                     "声明：所有输入数据仅保存在本地 CSV 中；使用在线预测\n"
                     "会将 11 项指标发送至预测服务器；使用云端 API 会发送\n"
                     "必要字段至 DeepSeek API。结果仅供临床参考。"),
            parent=self.root
        )


# ================= 启动程序 =================
if __name__ == "__main__":
    root = ttk.Window(themename="cosmo")
    try:
        root.iconphoto(True, tk.PhotoImage(file="png_title_32.png"))
    except Exception:
        pass
    app = ClinicalPharmacyAppOnline(root=root)
    root.mainloop()
