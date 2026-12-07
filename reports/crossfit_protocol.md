# 折外校准实验协议

`tools/crossfit_eval.py` 比较 GCN、GCN-LOF 和命令行中标为 NMIGOD 的固定传播模型。这套折外协议与 NE_GCN 的低异常率实验使用不同的数据和校准方式。

## 划分与选择

1. 对每个数据集和随机种子，分层抽取 20% 带标签对象；其余 80% 保留作最终评估。
2. 若带标签异常数不少于 10，在 20% 内做四折分层训练。每个对象只使用未在该折训练损失中出现过的预测分数校准。三个模型均按折外 F1 选择分数排名的前百分比。
3. 若带标签异常数少于 10，预算比例固定为带标签异常比例。
4. 选择完成后，在全部 20% 带标签对象上重新训练模型；只在预留的 80% 上计算 F1、AUC、AUPRC、精确率和召回率。GCN 分数固定为异常类 softmax 概率，不根据评估标签翻转方向。

全图特征参与预处理、LOF 和图构造，因此仍是传导式评估；评估标签不参与训练损失或前百分比选择。

## 运行

从仓库根目录执行：

```powershell
python tools/test_crossfit_eval.py
python tools/crossfit_eval.py --methods GCN GCN-LOF NMIGOD --datasets iris banknote --seeds 42 --epochs 200 --output results_crossfit_check
python tools/crossfit_eval.py --methods GCN GCN-LOF NMIGOD --epochs 200 --output results_crossfit_full
python tools/plot_crossfit.py --input results_crossfit_full/per_run.csv
```

完整运行命令覆盖 `tools/run_multiseed.py` 列出的 20 个数据集与 5 个随机种子。每个方法、种子、数据集的 `metrics.json` 和 `detection_results.csv` 单独保存；`per_run.csv` 汇总结果，`mode` 区分四折校准和稀有异常回退。相同参数的已完成运行会跳过，`--force` 可重跑。

绘图脚本默认要求三个方法、20 个数据集、5 个种子齐全，生成 `comparison.png`。仅检查局部运行时可加 `--allow-partial`；图片标题会标明这只是局部诊断。
