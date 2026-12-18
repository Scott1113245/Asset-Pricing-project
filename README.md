# Asset Pricing Trees 实证复刻

本项目研究公司特征的条件排序能否构造比传统三重排序更有信息的测试资产。复刻对象为 Svetlana Bryzgalova、Markus Pelger、Jason Zhu（2025），*Forest through the Trees: Building Cross-Sections of Stock Returns*，*The Journal of Finance* 80(5)，2447–2506。[论文](https://doi.org/10.1111/jofi.13477) · [作者代码与数据](https://mpelger.people.stanford.edu/data-and-code)

**阅读结果**请从[中文实证复刻报告](reports/replication_report.md)开始。[结果总索引](results/result_index.csv)每行对应一个论文目标，记录实验主题、原文位置、作者包版本、数据来源、样本、参数、代码、产物及核验程度。[面板对照表](results/tables/panel_index.csv)给出各面板的实测摘要与出版对照依据。四张论文表的原值、复算值和误差保存在表格 CSV 中，18 张图各有 PNG 和同名作图数据。 [补充复算与差异](reports/replication_checks.md)按研究问题列明已经完成的实验和仍未解决的差异。[复算说明](reports/diagnostic_methods.md)提供数据列、运行方法和适用范围。

**中国市场拓展**　[沪深 A 股样本外检验](extensions/china/README.md)覆盖 2000–2025 年，比较 AP Trees 和三重排序，并检验剔除小市值股票对相对表现的影响。[研究报告](extensions/china/reports/china_extension.md)与[结果表](extensions/china/results/tables/)可直接查阅。

## 直接查阅与核对

Figure 9 和 Figure 15 已补入随机森林（RF）及三隐层神经网络（DL）的多空与均值方差策略。预测为本组按论文描述重新训练的结果。作者逐股预测和当时的训练配置仍不可得。

| 目标 | 新增结果 | 核对入口 |
|---|---|---|
| [Figure 9](results/figures/Figure9.png) | 36 组特征、六种策略。AP10 的月均 SR 为 0.437，缩短至十年估权后为 0.392 | [作图数据](results/figures/Figure9.csv) · [原图读数](results/tables/diagnostics/fig9_readback.csv) · [估权窗口](results/tables/diagnostics/ap_window_intervals.csv) |
| [Figure 15](results/figures/Figure15.png) | 46 个资产数量、八条曲线。同一套神经网络预测下，改为直接分 K 组后，MV 平均 SR 从 0.370 降至 0.292 | [作图数据](results/figures/Figure15.csv) · [分组对照](results/figures/diagnostics/Figure15_sorting.png) |
| [Table III](results/tables/TableIII.csv) | 15 套市值规则、四种组合。剔除小市值后，AP10 五因子截距 t 为 0.229，原文为 3.87 | [102 项对照](results/tables/diagnostics/table_III_comparison.csv) · [因子分解](results/tables/diagnostics/factor_attribution.csv) |
| [Figure 13](results/figures/Figure13.png) | 补算四种组合及两种节点固定时点。AP10、AP40 滚动估权分别有 30、32 组改善 | [分组结果](results/tables/diagnostics/rolling_groups.csv) · [区间](results/tables/diagnostics/rolling_summary.csv) |

已有 NumPy、pandas、Matplotlib 和 Pillow 时，可不下载股票面板，直接回算月度 SR、重绘两张预测比较图并重建索引。缺少作者 Data.zip 时，仅跳过下列测试中的因子回归。

```bash
python -m unittest discover -s tests -p "test_diagnostics.py" -v
python -m unittest discover -s tests -p "test_publication.py" -v
python src/cross_sections/comparisons.py
python src/cross_sections/catalog.py --index-only
```

## 在已有项目运行

在本目录执行以下命令。默认复用经过内容校验的中间估计，实际重新生成各主题图表并运行数值检查。首次核对三个作者包需要读取约 5.5 GB 的文件。

```bash
./run_replication.sh all
```

| 单独运行 | 实验范围与完成状态 |
|---|---|
| `./run_replication.sh prepare` | 从作者股票宽表生成 648 个月度面板，编译 C++ 构树程序 |
| `./run_replication.sh baseline` | Table I 的 SR、alpha、XS-R² 达到出版精度，部分 t 残留差异。Figure 6 的跨组排序近似吻合。Table B.II 的 36 组均已计算，19 个 SR 对到两位小数 |
| `./run_replication.sh sparsity` | Figure 7 已生成，AP10 保留 AP40 的组内 SR 比例中位数为 92.9% |
| `./run_replication.sh interactions` | Figure 8 已生成，移除交互后 36 组 AP40 的 SR 均下降 |
| `./run_replication.sh predictions` | 训练 36 组三特征和一组十特征的 RF/DL 模型，生成 512 行主设定与分组对照结果及对应月收益 |
| `./run_replication.sh model_comparison` | Figure 9 使用 AP10、V10 和四种预测策略。保留 AP40、V40 作为节点数量敏感性对照 |
| `./run_replication.sh cases` | Figure 10–12 已生成。Table II 的十个 AP 节点身份全部一致，TS 前十重合八个 |
| `./run_replication.sh robustness` | Figure 13 的滚动结果已生成。Table III 全部八列已估计，规模限制下部分 SR 排序和 alpha 显著性与原表有实质差异 |
| `./run_replication.sh high_dimensional` | Figure 14 的六组前沿及 Figure 15 的四种树、四种预测组合均已估计 |
| `./run_replication.sh appendix` | C.1–C.8 均有实际计算数据。C.5、C.6、C.8 分别共享高维、滚动、案例实验，因此会执行相应依赖 |
| `./run_replication.sh test` | 对已有产物运行单元测试、原 R 回归函数对照、批量 SR 和索引检查 |

`./run_replication.sh list` 列出目标。`./run_replication.sh cases --plan` 打印单项实验实际调用的命令和依赖顺序。可将 `cases` 换为表中其他目标。

## 环境与安装

首版已验证环境为 Linux x86-64、Python 3.12.3、R 4.3.3、lars 1.3、dplyr 1.1.4、OpenBLAS 0.3.34、支持 C++17 的 g++。首版使用上一级 Python 虚拟环境、项目内的补充 Python 包和 R 前缀。入口会自动识别。迁移至其他路径或机器时，从锁文件重建环境，R 安装前缀中含有安装时的绝对路径。[R 锁文件](environment/r-linux-64.explicit.txt) · [Python 锁文件](environment/requirements.txt) · R 会话版本（本地 `data/cache/reference/sessionInfo.txt`）

在已安装 Python 3.12、venv、g++ 和 micromamba 的 Linux 机器上，在项目根目录运行。已有同名环境时可使用其他新目录，并通过环境变量指定解释器。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r environment/requirements.txt
micromamba create -y -p "$PWD/.runtime/r" -f environment/r-linux-64.explicit.txt
export AP_PYTHON="$PWD/.venv/bin/python"
export AP_RSCRIPT="$PWD/.runtime/r/bin/Rscript"
```

显式指定的 Python 需包含完整锁定依赖。R 的年度组合生成及基准拟合默认最多使用六个工作进程，可用 `AP_WORKERS` 限制；入口将 BLAS 和 OpenMP 的线程数设为一。跨组估计按组保存检查点。

## 作者输入与从头运行

从作者页面的 **Forest Through the Trees** 条目下载三个完整 ZIP。对应关系如下。下载本地版本时可重命名 ZIP，自行解压再重新压缩会改变档案校验值。[Stanford 数据与代码页](https://mpelger.people.stanford.edu/data-and-code)

| 作者下载项 | 在项目中的路径 | 用途 |
|---|---|---|
| Code | `original/code/Code.zip` | 作者原 R 代码、绘图程序、说明文档 |
| Data for Code | `original/demo/Data.zip` | 无风险收益、交易因子及加噪演示数据、归档权重 |
| AP-Tree Portfolios and Characteristic Data | `original/panels/AP_Tree_Portfolios.zip` | 正式股票收益、公司特征宽表、已发布节点收益 |

按上表放置文件后，以下命令会验证三个档案，并从中恢复缺少的 45 个作者代码包成员及 1 个独立发布的 AP10 CSV。全部成员名、大小和 CRC 另有清单。[作者输入 SHA-256](environment/original_sha256.csv) · [ZIP 成员清单](archive/docs/archive_members.csv)

```bash
python3 environment/prepare_sources.py
./run_replication.sh all --work-dir ../ap_trees_rebuild
```

`--work-dir` 首次指定一个不存在或空的目录。程序仅共享已校验的作者输入，将代码、设计文件复制到该目录，在其下建立新的 `data/cache/`、`results/` 和 `runs/`。该命令从原始作者宽表开始构造候选资产并拟合所有可实现的模型。下载数据之外，还需要本地磁盘容纳月度面板、候选矩阵和参数网格。当前一套中间产物约 1 GB。全量 R 路径、三折及高维估计的耗时显著高于缓存复跑。

中断后重复相同命令、指定相同目录即可恢复。阶段使用源文件、设计与上游检查点标识核对来源，逐文件检查 SHA-256。无效或不完整的阶段在重算前把原有文件移至该次运行的 `previous/`。每次运行的 `runs/<时间与标识>/stages.tsv` 记录缓存命中、执行和失败，实际执行命令及标准输出在同目录的阶段日志里。上游失败会终止该次流程。[执行依赖与阶段产物](experiments/workflow.json)

## 从数据读到结果

| 目录 | 内容 |
|---|---|
| `paper/` | 出版表转录值及基准历史哈希，出版正文见 DOI |
| `original/{code,demo,panels}/` | 作者发布材料，按来源隔离 |
| `experiments/` | 固定样本和参数范围、研究主题与执行依赖 |
| `src/` | 数据适配、作者 R 调用、演示回放、基准评价与统一调度 |
| `src/cross_sections/` | 共享面板、构树、剪枝、因子回归，以及滚动、高维、三折和作图程序 |
| `src/diagnostics/` | 预测模型、组合估计、规模筛选、滚动与核验脚本 |
| `results/tables/diagnostics/`、`results/figures/diagnostics/` | 补充实验结果和作图数据 |
| `data/cache/reference/` | Size/OP/Investment 股票年度文件、候选矩阵、两种窗口的权重和测试收益 |
| `data/cache/cross_sections/` | 月度股票面板、g01–g36 的收益与参数、g38 大市值股票实验、规模筛选与高维候选 |
| `results/{tables,figures}/` | 正式表、诊断表，以及 PNG 与同名 CSV |
| `reports/` | 中文报告、整理前后哈希对照、测试与未解决问题 |
| `tests/`、`environment/` | 自动化核验、依赖锁、发布缓存指纹及输入恢复工具 |
| `runs/`、`archive/` | 当前执行记录、检查点，以及旧报告、历史日志和整理前清单 |

计算顺序为股票月对齐、特征分位与市值加权组合、条件树与传统候选、验证选参和 AP Pruning、最终 SDF 权重、样本外评价、图表。参考横截面的原 R 路径字典和权重也用于批量检验、案例图和稳健性实验。各主题共享这条计算链。[样本和网格配置](experiments/design.csv) · [基准拟合](src/fit_clean_table1.R) · [跨组拟合](src/cross_sections/fit.R)

## 核验结论与使用边界

Table I 中 `replication_value` 为冻结 240 月训练权重，`author_refit_value` 为验证选参后用前 360 月重估，`archive_value` 为演示档案回放。原列名和全部有效数值均已保留。按 AP10、AP40、TS32、TS64 顺序，360 月重估测试 SR 为 **0.646327、0.690008、0.506873、0.527756**。16 个 alpha 对到两位小数，15 个可估 XS-R² 对到整数百分点，16 个 t 值中有 14 个在两位小数上仍有差异。[完整对照](results/tables/TableI.csv)

22 项目标中，Table I 的主要指标吻合，16 张图按趋势、排序或节点身份近似核对。Figure 9 和 Figure 15 的预测策略为独立重估，Table II、Table III、Table B.II 仍有数值或排序差异。期刊加噪示例的年份错位与正式股票面板分开核查。本次增量验证未在 Linux 空目录重跑全部 R 网格和三折估计。[测试记录](reports/validation.md) · [未解决问题](reports/open_issues.md) · [首版结果哈希对照](reports/result_integrity.csv) · [归档清单](archive/README.md)

原作者程序和数据归原作者及相应权利人所有。使用这些材料请引用原论文并遵循数据提供方的使用条件。本项目自己的适配、批量估计、核验和作图程序位于 `src/`。原作者的说明文档随代码包保留。作者数据说明（本地 `original/code/readme_data.docx`）
