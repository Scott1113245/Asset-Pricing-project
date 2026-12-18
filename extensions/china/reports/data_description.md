# 数据来源与变量字典

分析期为 2000 年 1 月至 2025 年 12 月。完整复跑需要自行取得授权数据，快速核验与重绘不需要原始数据。输入放在仓库外的独立目录，运行时传入 `--data-dir`。每张 CSMAR 表提供一个按表名命名的 UTF-8 CSV，或在任意命名的 ZIP 中放置该 CSV。允许压缩包内有子目录。若同一表同时出现两个版本，程序会停止并要求选定一个版本。表头为英文字段，去掉单独的中文说明行与单位行。

| 来源 | 覆盖及筛选 | 必要字段 |
|---|---|---|
| CSMAR 月个股回报率 TRD_Mnth | 1999-12 至 2025-12，含历史证券 | Stkcd, Trdmnt, Msmvttl, Mretwd, Markettype, Ndaytrd |
| CSMAR 公司文件 TRD_Co | 每只股票一条，包含历史退市代码 | Stkcd, Listdt, Nnindcd |
| CSMAR 资产负债表 FS_Combas | 1997–2024 合并年报 | Stkcd, Accper, Typrep, IfCorrect, DeclareDate, A001000000, A003100000 |
| CSMAR 利润表 FS_Comins | 1997–2024 合并年报 | Stkcd, Accper, Typrep, IfCorrect, DeclareDate, B001101000, B001201000, B001209000, B001210000, B001211000 |
| CSMAR 年中季报基本情况 IAR_Rept | 覆盖上述年报，程序选择 Reptyp=4 | Stkcd, Accper, Reptyp, Annodt |
| CSMAR 无风险利率 TRD_Nrrate | 1999-12 至 2025-12，NRI01 备用序列 | Nrr1, Clsdt, Nrrmtdt |
| [北京大学中国市场因子](https://www.gsm.pku.edu.cn/finvc/info/1027/1147.htm) | `factors_monthly_2025.xlsx`，首张表，2000-01 至 2025-12 共 312 行 | trdmnt, monthlyrf, mkt, smbff3, hmlff3, smbff5, hmlff5, rmw, cma |

## 计量与时点

- Stkcd 保留前导零，月份统一为 YYYY-MM。Mretwd 是含现金红利再投资的月回报，小数计。Msmvttl 使用总市值（千元），只用于排序和市值权重。北大因子与无风险利率为月度小数，mkt 已为市场超额收益。CSMAR 的 Nrrmtdt 按百分数转为小数，仅作备用。
- 形成月取持有月的上一个自然月，要求 Markettype 属于 1、4、16、32，Ndaytrd 与总市值为正，上市已满六个月。按静态行业代码排除 J 类。筛选后再匹配持有月收益。主设定剔除缺失回报记录，稳健性实验按无风险收益填补。
- 两张报表都限定 Typrep=A、12 月 31 日、每个证券每个报告期唯一。年报按公告日期和已标记更正的披露日期中较晚者确定可用性。无法判断时点的记录排除。每年六月末审核当期、上期报表，七月至次年六月使用上一财年信息。
- OP = (B001101000 − B001201000 − B001209000 − B001210000 − B001211000) / A003100000，要求归母权益为正。财务费用代理利息费用。INV = 当年 A001000000 / 上年 A001000000 − 1，要求两期总资产为正。两期财报经过利润表与资产负债表合并，所以上期也需要合并成功。
- 以三个特征均有效的股票为筛选母集。同值按代码破同，每月删除数量为股票数乘剔除比例后向下取整。分母不使用当月未来收益是否可得的信息。

[源码](../src/prepare.py)生成的面板、原始因子序列和每月个股回报仅保留在私有目录。[月度覆盖统计](../results/diagnostics/coverage.csv)的 eligible、kept、used 依次为合格、通过规模筛选和实际用于建仓的数量。
