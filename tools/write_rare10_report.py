"""Write a Chinese research report from the completed audited experiment grid."""
import csv
import json
from collections import Counter
from pathlib import Path

from run_rare10_study import DATA, LARGE, OUT, VARIANTS
from run_multiseed import DATASETS, SEEDS

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    macro = {r["method"]: r for r in rows(OUT / "main/macro_summary.csv")}
    per = rows(OUT / "main/per_run.csv")
    assert len(per) == 700
    assert all(int(r["datasets"]) == 20 for r in macro.values())
    large = rows(OUT / "large/dataset_summary.csv")
    assert all(int(r["seeds"]) == 3 for r in large)
    assert len(large) == 20
    paired = rows(OUT / "paired_comparisons.csv")
    selection = Counter(r["selected_variant"] for r in per if r["method"] == "NE-GCN")
    transfer = json.loads((OUT / "large_transfer_selection.json").read_text(encoding="utf-8"))
    checks = rows(OUT / "audit_checks.csv")
    assert len(checks) == 785 and all(r["result"] == "pass" for r in checks)
    result = ["# NE-GCN 低异常比例配置与方法优化实验报告", "",
              "## 实验结论", "",
              "本次区分两个问题：异常样本是否稀少，以及传播机制是否改善检测。"
              "全部方法在相同的新样本上比较；方法改进只与同一新样本上的固定原始传播对照计算，"
              "不把降低异常比例前后的指标差异解释为方法收益。",
              "", "| 方法 | F1@B | ROC AUC | AUPRC（AP） |", "|---|---:|---:|---:|"]
    methods = ["NE-GCN", "NE-GCN-original", "GCN", "GCN-LOF", "NIEOD", "ADFNR", "DASOD"]
    for method in methods:
        r = macro[method]
        result.append(f"| {method} | {float(r['F1_at_B']):.4f} | {float(r['AUC']):.4f} | {float(r['AP']):.4f} |")
    result += ["", "每个主数据集先对五个划分取平均，再对 20 个数据集等权平均；"
               "NE-GCN-original 是固定单尺度、无额外保留的对照。表内不显示标准差，逐次运行记录完整保留。",
               "", "| 比较对象 | 指标 | NE-GCN − 对照 | 数据集 bootstrap 95% 区间 | 胜/平/负 |",
               "|---|---|---:|---|---|"]
    for r in paired:
        result.append(f"| {r['comparator']} | {r['metric']} | {float(r['difference']):+.4f} | "
                      f"[{float(r['low']):+.4f}, {float(r['high']):+.4f}] | {r['wins']}/{r['ties']}/{r['losses']} |")
    result += ["", "这些区间描述所选数据集的差异；区间包含零时，不能据此声称稳定的整体优势。"
               "平均领先也不意味着每个数据集最佳。优化后 NE-GCN 额外进行了训练标签内部的候选搜索，"
               "对比方法没有相同的搜索预算，因此这里比较的是完整验证流程，不能把差异全部归因于单个组件。",
               "", "## 数据配置", "",
              "配置入口：`experiment_config_rare10.json`；数据集配置表：`datasets_rare10/datasets_config.csv`；主数据：`datasets_rare10/`；"
               "大样本数据：`datasets_rare10/large/`。保留原始快照，记录源文件与新文件哈希、保留行号及抽样种子。",
               "", "规则：保留所有正常样本；保留异常数 `min(原异常数, floor(正常数/9))`。"
               "异常均匀无放回抽样，固定总种子 20261104，并由数据集名称哈希产生确定的偏移。"
               "二元标签映射不变；原本低于上限的数据不删样本。",
               "", "| 数据集 | 样本数 | 正常数 | 异常数 | 异常比例 |", "|---|---:|---:|---:|---:|"]
    for r in rows(DATA / "manifest.csv"):
        result.append(f"| {r['dataset']} | {r['objects']} | {r['normals']} | {r['anomalies']} | {100*float(r['anomaly_ratio']):.2f}% |")
    result += ["", "这是受控的低异常比例任务，不能称为数据源的自然异常率。稀少是异常检测的常见条件，"
               "但仅仅下采样不会证明二元映射中的少数类具有真实异常语义。"
               "小数据集异常总数有限，保留 10% 上限是为了在稀少性与可用标注数量之间折中。",
               "", "## 方法改动与五个方向的判断", "",
               "| 方向 | 本次处理 | 判断 |", "|---|---|---|",
               "| 异常感知消息传递 | 实现常量自保留与熵条件自保留，控制邻居消息强度 | 最适合当前框架，开销小；高邻域熵不必然代表异常，因此称为熵条件传播，不声称已识别异常的门控 |",
               "| 动态联合图学习 | 未实现，未报告效果 | 可在固定稀疏候选边上学习非负残差边权并约束偏离先验；少量标注下容易过拟合，稠密邻接学习不适合大数据 |",
               "| 节点—属性值异构图 | 未实现，未报告效果 | 适合类别语义关系研究，但需要连续值离散化/属性编码、类型传播和新对照，属于较大重构 |",
               "| 对比邻域学习 | 未实现，未报告效果 | 高 NMI 可以辅助选正对，但零/负 NMI 不能直接当作异类负对；需假负样本处理、采样和损失消融 |",
               "| 多尺度 NMI | 实现半径倍率 0.5、1、2，分别归一化后平均传播 | 仅改变边关联尺度，保留同一候选边和节点特征；纯类别数据三个尺度相同，不应声称存在多尺度增益 |",
               "", "本次不把上述组合宣称为文献中的首次创新；新颖性仍需围绕残差传播、多尺度图学习等已有工作进行专门检索。",
               "", "传播规则：`P = sqrt(I-R) S sqrt(I-R) + R`，其中 S 为单尺度或三尺度平均算子。"
               "常量保留时为 `(1-alpha)S + alpha I`。熵条件候选使用 `r_i=0.5*归一化邻域熵_i`。"
               "保留系数不参与梯度训练；GCN 网络参数数量、层数、隐藏宽度和输入特征保持一致。",
               "", "候选顺序：`original, retain025, retain050, retain075, entropy_gate, multiscale, multiscale_retain050`。"
               "各外层划分只在 20% 已标注对象内做两折验证，按两折 AP 平均值选择，精确并列时按上述顺序优先简单方案。"
               "再用全部已标注对象重训。每个外层运行需要 14 次内部训练及 1 次最终训练。",
               "", "| 传播候选 | 被选择次数（100 次运行） |", "|---|---:|"]
    for variant in VARIANTS:
        result.append(f"| {variant} | {selection[variant]} |")
    result += ["", "## 公平评估和实现核验", "",
               "- 三个半监督方法均为两层卷积、128 维隐藏层、200 轮、dropout 0.5、Adam 学习率 0.01、"
               "weight decay 0.0005、k=10；GCN-LOF 保留原方法的标量输出与 LOF 消息规则。",
               "- 主实验五个种子：42、7、123、2024、31。划分为 20% 已标注、80% 评估；"
               "无监督基线也只在相同的 80% 对象上计算最终指标。所有对象特征参与无标签构图，属于传导设置。",
               "- F1@B 的预算由已标注异常比例估计，`B=ceil(已标注异常比例×评估对象数)`，不是固定 Top-10%。"
               "低异常比例不会改变这一评估规则。小样本的取整会使完美排序的 F1 仍低于 1。",
               "- 不融合独立 NMI 异常分数，不按评估标签反转分数，不根据评估指标挑选传播候选。",
               "- AUPRC 表中实际使用 average precision（AP），不是梯形积分 PR 面积。",
               "- `implementation_verification.json` 的 10 项核验通过，包括七种生产/实验算子一致、"
               "训练得分一致、稀疏对称性与有限值、固定划分后翻转评估标签不影响训练输出。",
               "- `audit_checks.csv` 的 785 项检查通过：25 组数据快照、700 组主实验、60 组大样本实验。"
               "检查保留行、类别数、低异常比例、数据哈希、评估对象、指标重算及标签内部选择。",
               "", "## 大样本结果", "",
               f"统一迁移传播候选为 `{transfer['selected_variant']}`，只由 100 个主实验的内部验证 AP 平均值选择。"
               "大样本的评估标签不参与选择；这是统一迁移设计，不等同于每个大数据集都做嵌套选择。",
               "", "| 数据集 | 样本数 | 异常数 | 异常比例 |", "|---|---:|---:|---:|"]
    for r in rows(DATA / "large/manifest.csv"):
        result.append(f"| {r['dataset']} | {r['objects']} | {r['anomalies']} | {100*float(r['anomaly_ratio']):.2f}% |")
    result += ["", "| 数据集 | 方法 | F1@B | ROC AUC | AP |", "|---|---|---:|---:|---:|"]
    idx = {(r["method"], r["dataset"]): r for r in large}
    for ds in LARGE:
        for method in ("NE-GCN", "GCN", "GCN-LOF"):
            r = idx[(method, ds)]
            result.append(f"| {ds} | {method} | {float(r['F1_at_B']):.4f} | {float(r['AUC']):.4f} | {float(r['AP']):.4f} |")
    result += ["", "大样本每项为三个相同划分的均值。保持不变的 creditcard/covertype "
               "在精确核对数据、标签、划分、配置后复用既有得分，改变的样本重新训练。"
               "这些是从固定 50,000 行样本进一步处理后的实验，不声称覆盖全量源数据。",
               "", "统一迁移的保留系数并未在所有大样本上带来优势，不能据主实验均值声称 NE-GCN 在所有数据集都最佳。"
               "若需要针对大样本选择保留强度，应另行在其训练标签内部开展验证；不能事后用当前大样本测试结果改选参数。",
               "", "## 复现入口和后续建议", "",
               "所有 Python 命令需使用包含 PyTorch、NumPy、pandas、SciPy、scikit-learn 的环境，"
               "运行依赖见 `requirements.txt`。",
               "", "```text", "python tools/prepare_rare_benchmarks.py",
               "python tools/run_rare10_study.py optimize", "python tools/run_rare10_study.py baselines",
               "python tools/run_paper_baselines.py --methods NIEOD ADFNR DASOD --data-root datasets_rare10 --output results_rare10/unsupervised",
               "python tools/select_rare10_transfer.py",
               "python tools/run_rare10_study.py large --methods GCN GCN-LOF NE-GCN-original",
               f"python tools/run_rare10_study.py large-variant --variant {transfer['selected_variant']}",
               "python tools/audit_rare10_study.py --unsupervised",
               "python tools/run_rare10_study.py summarize", "python tools/build_rare10_paper.py",
               "python tools/draw_rare10_curves.py", "python tools/write_rare10_report.py", "```", "",
               "论文采用 IEEEtran，使用 `latexmk -pdf`（pdfLaTeX）编译；"
               "最终 PDF 同时经过页面渲染与视觉核对。",
               "",
               "优先保留易解释的自特征保留路线；目前证据支持到什么程度，应以配对差异及其区间为准。"
               "下一步建议对小样本验证稳定性开展重复异常抽样与更稳健的选择研究，"
               "并在独立的新数据上固定当前选择规则验证，避免在同一评估集反复改方法。"
               "若进一步研究动态图，先做稀疏候选边上的先验约束学习，并把图学习、保留、熵特征分别消融。",
               "", "原有不同异常比例下的 k=5/15/20 结果没有移入新论文，避免混用协议。"
               "本轮 k 固定为 10；若论文仍需声称 k 稳健性，需要在当前低异常比例样本上另行完整复验。",
               "", "完整逐数据集指标：`results_rare10/main/dataset_summary.csv`；"
               "逐划分指标：`results_rare10/main/per_run.csv`；大样本指标：`results_rare10/large/dataset_summary.csv`。"
               "论文的实验表格由这些结果自动生成，摘要不写最终指标。", ""]
    path = ROOT / "reports/rare10_method_revision.md"
    path.write_text("\n".join(result), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
