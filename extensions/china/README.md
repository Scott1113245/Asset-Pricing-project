# 中国 A 股拓展

我们沿用[美国实证复刻](../../README.md)的估计方法，比较资产定价树和传统三重排序在沪深 A 股的样本外表现，并检验每月剔除最小 30% 的股票是否改变 AP40 对 TS64 的相对优势。

**主要结果**　2017–2025 年，AP40 与 TS64 的月度夏普比率分别为 0.3811 和 0.3525，剔除后分别为 0.2682 和 0.1738。以全样本差距减去剔除组差距，得到 −0.0658，95% 配对区间为 [−0.2216, 0.0648]。尚无充分证据表明 AP40 更依赖小市值股票。

## 阅读入口

| 文档 | 内容 |
|---|---|
| [中国市场研究报告](reports/china_extension.md) | 研究问题、五张图、月度 SR、显著性和逐年剔除检验 |
| [数据字典](reports/data_description.md) | CSMAR 表名、因子、字段、筛选和日期处理 |
| [估计方法](reports/methodology.md) | 与美国程序的对应关系、参数、公式和检验 |
| [研究局限](reports/limitations.md) | 样本选择、估计不确定性与复现范围 |

![AP40 与 TS64 的差距](results/figures/02_difference_ci.png)

## 复现

在仓库根目录运行。以下命令使用 Python 3.13，已验证的依赖版本见 [requirements.txt](requirements.txt)。第一次使用建议在独立虚拟环境中安装。

```bash
python -m pip install -r extensions/china/requirements.txt
python extensions/china/run.py check
python extensions/china/run.py figures
```

默认命令相当于 `check`。只需 NumPy 和 pandas 即可离线检查已发布的结果，不需要 CSMAR、WRDS、R 或原作者数据包。`figures` 另需 Matplotlib，会更新五张图的 PNG、SVG 和同名 CSV 后复查结果。美国数值直接读取[根目录的 Table I](../../results/tables/TableI.csv)。

### 完整估计

把六张 CSMAR 表和因子工作簿按[数据字典](reports/data_description.md)放在同一个仓库外目录。请将示例中的 `../china_inputs` 和 `../china_work` 替换为自己的路径。相对路径以执行命令时的目录为准。

```bash
python extensions/china/run.py full --data-dir ../china_inputs --work-dir ../china_work
```

`--data-dir` 支持用环境变量 `CSMAR_DIR` 代替，默认输入目录为 `extensions/china/local/inputs`。工作目录默认使用受忽略规则保护的 `extensions/china/local`。程序会在工作目录写入个股面板、因子、候选收益、模型估计和新生成的 `results/`，不会覆盖仓库中用于审阅的正式表。请为不同数据版本使用不同的工作目录。完整估计需要本仓库的美国估计程序，默认自动定位根目录。若单独复制该模块，需指定 `US_REPO` 指向包含上游源码和表格的检出目录。

### 可选交叉核验

默认完整估计使用 NumPy 和 Numba。安装 g++、clang++ 或 Zig 后，可以复算美国项目中的原生函数。编译器可通过 `CXX` 或 `ZIG` 指定。先执行上面的完整估计，再运行以下命令。

```bash
python extensions/china/run.py verify-native --work-dir ../china_work
python extensions/china/run.py full --native --data-dir ../china_inputs --work-dir ../china_native
python extensions/china/run.py compare --work-dir ../china_work --other ../china_native
```

`verify-native` 从已有面板校验候选节点，再对已有候选矩阵重新拟合。`compare` 对照两个已有工作目录的 14 类结果。两者各自在第一个工作目录写入核验记录。不要用 Python 的 `-O` 模式运行。

## 结果索引

| 数据 | 用途 |
|---|---|
| [table.csv](results/tables/table.csv) | 五种股票池 × 四模型的主表，含 FF3、FF5、常规与稳健 t 值 |
| [intervals.csv](results/tables/intervals.csv) | 3、6、12 月区块区间，主行取 block=6、contrast=refit_D |
| [cross.csv](results/tables/cross.csv) 和 [robust.csv](results/tables/robust.csv) | 固定路径与权重交叉、滚动、缺失及异常收益检查 |
| [periods.csv](results/tables/periods.csv) 和 [omit_year.csv](results/tables/omit_year.csv) | 三年分段与逐年删除，omit_year=0 为完整测试期 |
| [expanded.csv](results/tables/expanded.csv) 和 [expanded_ci.csv](results/tables/expanded_ci.csv) | 775 组参数检验 |
| [参数](results/diagnostics/params.csv)、[节点](results/diagnostics/nodes.csv)、[系数](results/diagnostics/weights.csv) | 路径、网格选取与估权结果，系数对应组合而非个股 |
| [覆盖情况](results/diagnostics/coverage.csv) 和 [持仓汇总](results/diagnostics/holdings.csv) | 每月覆盖与 2,160 项组合月收益核对 |
| [原生核验](results/diagnostics/native_check.csv) 和 [复跑核验](results/diagnostics/rerun_check.csv) | 当前 94 组原生拟合核验，以及迁移前后 14 类结果对照 |

## 文件边界

本目录只保留研究代码、文档、汇总统计、组合参数和图表。授权输入、个股面板、因子及月收益、完整搜索网格、编译缓存和二进制文件保留在私有工作目录。复现入口采用显式文件清单导出汇总表。根目录美国模型和美国结果无需改写。
