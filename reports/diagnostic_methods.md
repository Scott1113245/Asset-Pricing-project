# 复算预测组合和补充检验

[实证复刻报告](replication_report.md) · [复算结果与差异](replication_checks.md) · [未解决问题](open_issues.md)

## 直接核对已有结果

在仓库根目录运行以下命令。只读已有 CSV 时，无需下载个股面板或安装 R。第一行运行不依赖原始股票数据的测试，后两行用同一份预测结果重画 Figure 9、Figure 15 并重建索引。

```bash
python -m unittest discover -s tests -p "test_diagnostics.py" -v
python src/cross_sections/comparisons.py
python src/cross_sections/catalog.py --index-only
```

[预测组合](../results/tables/prediction_benchmarks.csv)和[月度收益](../results/tables/prediction_monthly.csv)用 `key` 对齐。Figure 9 使用 36 组 × 4 种策略，Figure 15 使用 46 个 K × 4 种策略。另有 184 行直接分组的敏感性结果。两张主图均只取 `fixed`。检查五因子截距还需按 [README](../README.md) 放置 `original/demo/Data.zip`。默认的 `catalog.py` 仍须核对完整参考缓存，`--index-only` 只校验公开文件并生成索引。

| 核对主题 | 逐项结果 | 月度数据或原始依据 |
|---|---|---|
| Table I | [发表精度](../results/tables/TableI.csv) · [标准误](../results/tables/diagnostics/t_detail.csv) | [第 16 组收益](../results/tables/diagnostics/test_returns.csv) |
| Table III | [102 项差异](../results/tables/diagnostics/table_III_comparison.csv) · [60 行重估](../results/tables/diagnostics/size_results.csv) | [主设定与敏感性](../results/tables/diagnostics/size_returns.csv) · [股票池与权重互换](../results/tables/diagnostics/screen_cross_returns.csv) |
| Figure 9 | [曲线估读](../results/tables/diagnostics/fig9_readback.csv) · [逐组排名](../results/tables/diagnostics/fig9_ranks.csv) | [两种估权窗口](../results/tables/diagnostics/ap_window_monthly.csv) |
| Figure 13 | [216 组对照](../results/tables/diagnostics/rolling_groups.csv) | [滚动与静态组合](../results/tables/diagnostics/rolling_test.csv) |
| Figure 15 | [逐设定均值](../results/tables/diagnostics/ml_fig15_summary.csv) · [同步配对区间](../results/tables/diagnostics/ml_paired.csv) | [各轮训练设置](../results/tables/diagnostics/ml_training.csv) |

## 结果文件的字段

- `key` 对应月收益矩阵中的同名列。日期采用 YYYYMM，月收益用小数，带 `pct` 的列用百分数。月度 SR 使用样本标准差。表 I、表 III 的 `alpha_FF5` 为截距除以样本均值，`t_FF5` 为归一化序列的截距 t。若样本均值为负，归一化 t 与 `t_raw` 符号相反。
- `rank_market40` 表示先建组合，在有市值的全部股票中算分位，再以 0.4 为门槛。`rank_complete40` 表示在三特征齐全且有收益记录的股票内排名。后缀 30、50 对应 0.3、0.5。组合分位按市值加权，取测试前 360 个月的均值。
- `market100` 表示先筛市值超过全市场 0.01% 的股票。`market50` 至 `market200` 对应 0.005% 至 0.02%。`returns100` 和 `complete100` 改变总市值分母。`top6000` 是程序给“每月最多 600 只”的编码。筛选后的少数传统排序空组按零超额收益处理，[空组计数](../results/tables/diagnostics/empty_assets.csv)显示主设定没有空组。
- `screen_counterfactual.csv` 中的 `universe` 指构造节点收益的股票池，`weights` 表示选取节点和估计权重时使用的股票池。`full` 表示未做额外市值筛选，`screened` 表示执行 0.01% 的筛选。`ff5_robust.csv` 的 `first` 和 `last` 为测试期前后各 138 个月。Newey–West 使用 Bartlett 权重，无有限样本修正。
- 预测结果中 `group=0` 对应十特征，1 至 36 对应三特征。原设定 `old` 从 12 万个股票月估计 28 棵树和两个网络。`240k` 和 `full` 对应 24 万条及完整训练池。`short` 使用 28 棵树和两个网络，`more` 使用 64 棵树和四个网络，二者均用 16 组估权参数。`grid` 使用同一批较大集成的预测和 247 组估权参数，主结果是 `full_grid`。
- 每种森林在两种候选特征数中按验证误差选择，同一配置的 28 棵树使用 64 棵中的前 28 棵。神经网络使用 scikit-learn 的三层 MLP、Adam、10 轮训练、批量 2,048，随机种子为 13477、2025、815、2026。只对第 16 组和十特征额外保存单个网络的结果。预测并列时维持原记录顺序。
- `fixed` 表示图 9 的十分位，或图 15 中均值方差策略的 50 组候选池及多空策略固定十分位。`direct` 表示直接按 K 分组。[4,704 行预测结果](../results/tables/diagnostics/ml_results.csv)包含不同 K 下相同的多空收益，以及不同参数网格下相同的多空收益。它们不构成相互独立的观测。
- 配对区间固定已经估计的策略，对全部月份、模型和特征组同步抽取长度为 12 个月的循环区块，重复 10,000 次。先在每次抽样中算每条序列的 SR，再对同一组或同一 K 的差取均值。区间不包含重新训练的不确定性，也没有校正多重比较。

## 从逐股面板重估

原项目的三个作者输入位置、环境和 SHA-256 校验规则见 [README](../README.md)。`./run_replication.sh predictions` 复用标准的 648 个月度面板，从可用训练记录中拟合随机森林与三隐层网络，再选择组合权重。`model_comparison` 和 `high_dimensional` 共用这个阶段。预测器依赖 scikit-learn，编译阶段需要支持 C++17 的 g++。每个进程限制为单线程，进程数可通过 `AP_WORKERS` 调整。

补充检验使用 [src/diagnostics](../src/diagnostics/) 中的独立实现。主图按标准程序生成。下列命令重建 36 组候选收益和附加实验，要求已有标准流程的 `cross_sections.csv`、`TableIII.csv` 和 `rolling_SR.csv`。月度股票缓存与标准程序共享，其他中间文件位于 `data/cache/diagnostics/`。

```bash
./run_replication.sh predictions
python src/diagnostics/run.py --jobs 3
python src/diagnostics/size_study.py
python src/diagnostics/table3.py
python src/diagnostics/check_r.py
python src/diagnostics/robust.py
python src/diagnostics/rolling_windows.py
python src/diagnostics/prediction.py --sample 120k
python src/diagnostics/prediction.py --sample 240k
python src/diagnostics/ml_evaluate.py
python src/diagnostics/compare_windows.py
python src/diagnostics/plot.py
```

主阶段已完成完整训练池的拟合。如果只保留了已发布的 CSV、缺少对应的中间文件，可在 `ml_evaluate.py` 前执行 `python src/diagnostics/compile.py` 和 `python src/diagnostics/prediction.py --sample full`。若 Rscript 未在系统路径，请配置 `AP_RSCRIPT`。R 核对需要 lars，使用作者的 LASSO 与回归函数，候选组合矩阵和 Python 共用。补充图使用微软雅黑或 Noto Sans CJK SC 等中文字体。

原图核验另需 PyMuPDF 和本地发表版 PDF。将文件放在 `original/`，保留文件名中的 `Forest through the Trees`，运行 `python src/diagnostics/figure_readback.py`。如需核验 102 个发表数字，运行 `python src/diagnostics/table3.py "原文文件路径"`。位置和分辨率对应期刊第 2481、2490 页。PDF、个股数据、原始因子和训练缓存不随仓库发布。

本次补充实验使用 Windows x64、Python 3.11.9、NumPy 2.4.6、pandas 3.0.5、SciPy 1.17.1、scikit-learn 1.9.0、Matplotlib 3.11.1、R 4.5.3 和 lars 1.3。跨平台的矩阵计算、并列预测排序和模型实现可能带来细小差异。期刊附件时间核对、交易成本、估计起点及缺失收益实验随附结果表，未接入从头运行入口。
