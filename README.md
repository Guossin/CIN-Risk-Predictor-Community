CIN Risk Predictor — Community Edition
基于 CatBoost + SHAP + LLM 的化疗致中性粒细胞减少（CIN）风险预测工具（外网手动输入版）。

https://img.shields.io/badge/License-MIT-yellow.svg
https://img.shields.io/badge/python-3.9%2B-blue
https://img.shields.io/badge/status-research%20artifact-orange

⚠️ Research Artifact Notice
本项目为学术研究工件（research artifact），未经过任何监管机构审批，
不得作为临床诊断、治疗或用药决策的唯一依据。
任何临床决策应由具备资质的医疗专业人员结合完整临床信息做出。

🌟 项目简介
本项目源自临床药学实践中对肺癌化疗患者 CIN（Chemotherapy-Induced Neutropenia）风险的预测与干预探索。工具不连接任何院内 HIS 系统，用户手动输入 11 个临床特征，即可获得：

风险概率（基于 CatBoost 模型推理）

SHAP 归因 Top-5（识别核心驱动因素）

LLM 辅助决策报告（本地模拟 / DeepSeek API 双模式）

同时支持病例保存与训练数据导出，可持续累积本地病例库，为模型增量学习提供数据基础。

核心流程
text
手动输入 11 特征
       ↓
CatBoost 模型推理
       ↓
SHAP 归因 Top-5
       ↓
LLM 智能决策报告
       ↓
病例保存 → 可导出为训练集 → 增量学习
✨ 功能特性
功能	说明
🔢 11 特征手动输入	覆盖年龄、体型、血常规、肝肾功能、化疗方案等关键临床维度
🧮 自动计算 BMI/BSA	输入身高体重后，一键按 Mosteller 公式推算
🌲 CatBoost 推理	本版本为规则化模拟实现，便于演示；真实部署可替换为 .cbm 模型
🔬 SHAP 归因	展示 Top-5 风险驱动因素，方向、幅度一目了然
🧠 LLM 双模式	支持本地模拟（离线可用）与 DeepSeek API（真实云端调用）
💾 病例保存	预测结果一键保存至 saved_cases.csv，支持查看/导出
📊 训练数据导出	病例库可一键导出为 CSV，直接接入 CatBoost 增量训练
🚀 快速开始
环境要求
Python 3.9 或更高版本

支持 Windows / macOS / Linux

安装
bash
# 1. 克隆仓库
git clone https://github.com/YOUR_USERNAME/CIN-Risk-Predictor-Community.git
cd CIN-Risk-Predictor-Community

# 2. 安装依赖（推荐使用虚拟环境）
pip install -r requirements.txt

# 3. 运行工具
python cin_predictor_community.py
可选资源
以下图标文件为可选，缺失时按钮自动降级为纯文字，不影响功能：

文件名	用途	建议尺寸
png_deepseek_128.png	DeepSeek 按钮长条 logo	128×32
png_chatGPT_64.png	GPT 按钮图标	64×64
png_qwen_64.png	Qwen 按钮图标	64×64
png_title_32.png	窗口标题栏图标	32×32
📋 输入特征说明
工具基于以下 11 个 CatBoost 特征进行推理（列顺序与公开模型编码一致）：

#	特征名	单位	正常参考范围
1	Age	岁	18 ~ 99
2	Body surface area (BSA)	m²	1.0 ~ 3.0
3	BMI	kg/m²	10 ~ 50
4	Chemotherapy regimen	索引 (0~51)	52 种方案
5	Leukocyte count (WBC)	×10⁹/L	3.5 ~ 9.5
6	Lymphocyte count (Lym)	×10⁹/L	1.1 ~ 3.2
7	Glomerular filtration rate (eGFR)	mL/min/1.73m²	> 90
8	Absolute neutrophil count (ANC)	×10⁹/L	1.8 ~ 6.3
9	Plasma bilirubin (BIL)	μmol/L	3.4 ~ 20.5
10	Alanine aminotransferase (ALT)	U/L	7 ~ 40
11	Chemotherapy repetition cycle	次	1 ~ 20
📁 文件结构
text
CIN-Risk-Predictor-Community/
├── cin_predictor_community.py    # 主程序
├── README.md                      # 本文件
├── LICENSE                        # MIT 许可
├── requirements.txt               # 依赖清单
└── .gitignore                     # Git 忽略规则
运行时自动生成（已被 .gitignore 排除，不会上传）：

saved_cases.csv — 本地病例库

training_dataset_*.csv — 导出的训练数据集

🔒 数据与隐私
✅ 本地优先：所有输入数据仅保存在本地 saved_cases.csv 中，不上传任何服务器

⚠️ 云端可选：若用户填写 DeepSeek API Key，会将必要的临床字段发送至 https://api.deepseek.com 端点

📋 合规提示：使用云端 API 前请评估所在机构的合规要求与患者知情同意

🛠️ 接入真实 CatBoost 模型
本版本的 predict_from_features() 函数为规则化模拟实现，便于演示完整流程。接入真实模型时，只需替换该函数主体逻辑：

python
from catboost import CatBoostRegressor
import shap

# 1. 加载已训练的 CatBoost 模型
model = CatBoostRegressor()
model.load_model("cin_catboost.cbm")

# 2. 构造特征向量
X = [[features[f] for f in FEATURE_ORDER]]

# 3. 推理
prob = float(model.predict(X)[0])

# 4. SHAP 归因
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
🤝 贡献与反馈
欢迎通过以下方式参与共建：

🐛 报告问题：在 Issues 区提交

💡 提出建议：发起讨论

🔧 提交代码：Fork + Pull Request

📊 分享病例样本：脱敏后的训练数据可助力模型迭代

协作愿景：多中心共享脱敏病例样本，持续迭代模型，让 CIN 风险预测能力从一家医院扩展到整个行业。

📄 许可
本项目采用 MIT License — 详见 LICENSE 文件。

⚠️ 最终免责声明
本工具仅供学术研究与教学使用，不构成任何医疗建议、诊断或治疗方案。
使用本工具产生的任何后果，作者与贡献者不承担任何法律责任。
在用于任何临床场景之前，须经过独立验证、伦理审查与监管审批。
