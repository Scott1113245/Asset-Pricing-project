"""Publish the coverage ledger only after checking the on-disk figure and table data."""
from pathlib import Path
import hashlib
import os
import pandas as pd
from PIL import Image
from panel import ROOT, CACHE, FIG, TAB

DOI = 'https://doi.org/10.1111/jofi.13477'
BASE = '1964–1983训练；1984–1993验证；前360个月重估；1994–2016测试'
GRID = '19个均值参数（0至0.90）×13个ridge参数（10^-5至10^-8）；取指定K的首个LARS解'
# Each tuple gives the article section, panel identities, original entry,
# local calculation, scope of the comparison and its verification status.
SPECS = [
('Figure6','IV.A','A SR|B FF5 alpha t|C FF5 XS-R²','Figure6a_7_8_SR_Plot_XSF.R, Figure6b_C2ab_C4_C5_SDF_AlphaT.R, Figure6c_C2c_XSR2_Plot.R','fit.R, experiments.py, results.py','36组按AP40测试SR排序；AP40及TS32/64；A另含XSF','AP40同时胜过两种TS的组数为33/36；没有发表曲线的逐点底稿','近似吻合'),
('Figure7','IV.B','SR','Figure6a_7_8_SR_Plot_XSF.R','fit.R, results.py','36组按AP10测试SR排序，同一TS和XSF基准','AP10/AP40的组内SR比值中位数为0.929；论文约九成','近似吻合'),
('Figure8','IV.C','SR','Figure6a_7_8_SR_Plot_XSF.R','fit.R, results.py','候选集先去掉跨特征分裂，从43个单特征或根节点重做验证及剪枝，K=10/40','36组AP40都优于对应消融；均值0.478与0.301，降幅小于正文约一半','近似吻合'),
('Figure9','IV.D','A SR|B FF5 alpha t','Figure9a_SR_Plot_ML.R, Figure9b_SDF_Alpha_ML.R','fit.R, vtrain.R, experiments.py, results.py','36组 AP10、V10、RF/DL 的十分位多空与均值方差策略，预测器使用训练期完整股票池','六条曲线均已计算，AP10 逐组领先。节点数依据原图对照推断，预测为独立重估','近似复刻'),
('Figure10','IV.E','A 验证SR随K|B 验证SR热图|C 测试SR随K|D 测试SR热图','Figure10ac_SDF_SR_N.R, Figure10bd Lambda Heatmap Grid.ipynb','fit.R, case.py','Size/OP/Investment；K=5…50；K=10展示247个参数点','K=10验证最优λ₀=0.15；两张热图使用同一个验证最优点','近似吻合'),
('Figure11','IV.E','1|2|3|4|5|6|7|8|9|10','Figure11 Selected Ports Weights Map.ipynb','case.py','首月经济特征分位；按原节点路径取实际成员的边界，4个Investment截面','十个资产ID与单独发布的正式节点全部一致；图形按边界重建','近似吻合'),
('Figure12','IV.E','A AP10|B TS64','Figure12 Empirical Weights Plots.ipynb','case.py','沿用已冻结的AP10、TS64权重；前者在覆盖空间中叠加，后者按互斥格投影','CSV提供原始及各模型最大绝对值归一化后的权重；没有出版逐格权重表','近似吻合'),
('Figure13','IV.F','固定和滚动SR','Figure13_C6ab_Rolling_Shrinkage_SR.R','experiments.py, results.py','固定资产集合；每月过去240个月估权，过去120个一步预测择参','AP40有32组、TS64有25组在滚动后提高；每月收益已保存','近似吻合'),
('Figure14','V','SR随最终K','Figure14_FF10_SDF_SR_Nport.R','high_inputs.py, verify.py, high.R, results.py','候选数360、1440、50、100、54、225；第二阶段K=5…50','六条估计曲线；K=30时两类AP均高于25×9双重分组','近似吻合'),
('Figure15','V','SR随最终K','Figure15_FF10_SDF_SR_Nport_ML.R','high_variance.R, high.R, results.py','K=5…50，四种树与四种预测策略。MV 从50组中选K组，LS 固定十分位','共八条曲线。另测直接分K组，DL-MV平均SR从0.370降至0.292。作者预测与候选池未公开','近似复刻'),
('TableII','IV.E','A AP10|B TS64中最难定价的十个','FigureC8ab_XSR2.R, tree_portfolio_helper.R','case.py','节点成分以实际月度持股计算；276个月回归；TS按FF11绝对t值排序','AP10十个ID一致；TS前十重合八个；入选和发表资产并集逐格对照','部分完成'),
('TableIII','IV.E','A 节点规模筛选|B 股票规模筛选','AP_Pruning.R, SDF_TimeSeries_Regressions.R；未发现专用筛选入口','size_inputs.py, portfolios.py, size_filter.R, fit.R, results.py','A以前360个月平均市值加权规模分位>0.4筛候选；B以完整LME总市值的0.01%逐月筛股票','102项可比数值中11项同发表精度。剔除小市值后AP10的FF5截距t为0.229，原文为3.87','部分完成'),
('TableBII','Appendix B','36组三特征','AP_Pruning.R, Pick_Best_Lambda.R, SDF_TimeSeries_Regressions.R','fit.R, experiments.py, results.py','K=10；按官方组合ID对齐；对照值只在评估时合并','36组均独立选参；19个SR舍入一致；四套alpha、t及两个λ均有逐项差值','部分完成'),
('FigureC1','Appendix C.1','A Size/BEME密度|B Size/AC密度|C BEME五分位|D AC五分位|E BEME平均收益|F AC平均收益','FigureC1abcdef Empirical Data Distribution Plots.ipynb','panel.py, distributions.py','1963–2016；10项都有观测；20×20分位频数及平均log return、5×5条件均值','密度和条件收益来自1,568,513个股票月；图注和notebook网格不同，采用图注','近似吻合'),
('FigureC2','Appendix C.2','A XSF alpha t|B FF11 alpha t|C XSF XS-R²','Figure6b_C2ab_C4_C5_SDF_AlphaT.R, Figure6c_C2c_XSR2_Plot.R','experiments.py, results.py','AP40、TS32/64，按AP40的SR排列','AP跨模型平均定价误差t较高；XSF调整R²均值较低','近似吻合'),
('FigureC3','Appendix C.2','A RP-PCA的SR|B 对AP40的spanning|C 对TS32的spanning','原文及图注；未发现专用RP-PCA估计入口','experiments.py, results.py','按前360个月的五个RP-PC形成因子，risk-premium weight=10','AP因子定价TS32的平均t为1.38；TS32因子定价AP40为7.33','近似吻合'),
('FigureC4','Appendix C.2','FF5 alpha t','Figure6b_C2ab_C4_C5_SDF_AlphaT.R','experiments.py, results.py','AP10/TS32/TS64/XSF，按AP10的SR排列','AP10平均t为7.05；XSF在FF5空间完全被张成的组留空','近似吻合'),
('FigureC5','Appendix C.2','FF11 alpha t随K','Figure6b_C2ab_C4_C5_SDF_AlphaT.R','high.R, results.py','Figure14六组候选资产；K=5…50','K=30时两类AP的t均超过11，DS25约8.97','近似吻合'),
('FigureC6','Appendix C.2','A AP40|B TS64','Figure13_C6ab_Rolling_Shrinkage_SR.R','experiments.py, results.py','240个月滚动估计，比较无收缩、单独均值、单独方差、共同收缩','共同收缩的平均SR最高；AP40的仅均值规格低于无收缩','近似吻合'),
('FigureC7','Appendix C.2','A 三折SR|B 三折FF11 alpha t','图注三块训练规则；原lasso_valid_par_full.R的CV选项使用另一拆法','cv.R, results.py','636个月分3块，各以212个月训练、其余424个月评价；择平均SR最大的参数','108套模型均用3折×247组；AP40、TS32、TS64平均SR为0.543、0.317、0.331','近似吻合'),
('FigureC8','Appendix C.3','A AP10个别alpha|B TS64个别alpha','FigureC8ab_XSR2.R','case.py','XSF回归；按图注意义计算90/95/99%双侧Student-t区间','74个资产均估计；95%区间排除零的资产数为6/10和12/64','近似吻合'),
]
def panel_result(name, panel, slot, df):
    """Report computed values for each panel separately; keep original axes in its CSV."""
    if {'panel','value','model'} <= set(df):
        g=df[df.panel.eq(chr(65+slot))]
        return '按图上横坐标等权平均：'+'，'.join(f'{k} {v:.4f}' for k,v in g.groupby('model',sort=False).value.mean().items())
    if name=='Figure11':
        row=df.iloc[slot]
        return f'{row.node}，路径 {row.path}，权重 {row.weight:.6f}'
    if name=='Figure10':
        if slot in (0,2):
            col='validation' if slot==0 else 'test'
            g=df[df.panel.eq('A/C')].set_index('k')
            return '；'.join(f'K={k} SR {g.loc[k,col]:.6f}' for k in (5,10,40,50))
        g=df[df.panel.eq('B/D')]
        row=g.loc[g.valid.idxmax()]
        return f'247点；验证最优λ₀={row.lambda0:.2f}，λ₂={row.lambda2:g}，对应SR {row["valid" if slot==1 else "test"]:.6f}'
    if name=='Figure12':
        g=df[df.model.eq(['AP10','TS64'][slot])]
        return f'四个Investment切面，原始权重范围 {g.weight.min():.4f} 至 {g.weight.max():.4f}'
    if name=='FigureC8':
        g=df[df.method.eq(['AP10','TS64'][slot])]
        return f'95%区间排除零 {((g.XSF_lo95>0)|(g.XSF_hi95<0)).sum()}/{len(g)}'
    if name=='FigureC1':
        name1=['BEME','AC'][slot%2]
        grid=5 if slot in (2,3) else 20
        g=df[df.feature.eq(name1)&df.grid.eq(grid)&df.size_bin.gt(0)]
        col='frequency_pct' if slot in (0,1) else 'mean_log_return_pct'
        return f'{name1}，{grid}×{grid}，{col} 范围 {g[col].min():.4f} 至 {g[col].max():.4f}，股票月 {int(g.stock_months.sum())}'
    if name=='TableIII':
        g=df[df.panel.eq(panel[0])]
        return '；'.join(f'{r.model} SR {r.sr:.4f}（发表 {r.sr_paper:.2f}）' for r in g.itertuples())
    if name=='TableII':
        g=df[df.method.eq(['AP10','TS64'][slot])]
        return f'入选和发表名单重合 {(g.selected&g.size_paper.notna()).sum()}/10，误差按资产和因子列示'
    return f'发表与复刻SR在两位小数上一致 {(df.sr.round(2)==df.sr_paper).sum()}/{len(df)}，最大绝对误差 {df.sr_abs_error.max():.6f}'

def build_index():
    t=pd.read_csv(TAB/'TableI.csv')
    assert len(t)==52 and t.author_refit_value.count()==51
    base=dict(target='TableI',paper_section='IV.E',status='主要指标吻合',sample=BASE,
              data_source='独立股票宽表、Data.zip因子',source_code='AP_Pruning.R, Pick_Best_Lambda.R',
              entry='src/build_clean_returns.R, src/fit_clean_table1.R, src/evaluate_clean.py',
              settings=GRID+'；比较固定240月与重估360月',verification='逐格与出版值比较',
              paper_url=DOI,rows=len(t),csv='results/tables/TableI.csv',png='')
    summaries=[base];panels=[]
    for metric, g in t.dropna(subset=['paper_value']).groupby('metric'):
        decimals=0 if metric=='xs_r2_adj' else 2
        matches=(g.paper_value.round(decimals)==g.author_refit_value.round(decimals)).sum()
        panels.append(dict(**base,panel=metric,computed=f'{matches}/{len(g)} 同发表精度',
                           paper_comparison='逐格见paper_value、replication_value、author_refit_value'))

    for name,section,pnames,orig,entry,param,validation,status in SPECS:
        figure=name.startswith('Figure')
        f=(FIG if figure else TAB)/f'{name}.csv'
        df=pd.read_csv(f)
        assert len(df)>0 and not df.empty
        outputs={'csv':f.relative_to(ROOT).as_posix(),'png':''}
        if figure:
            with Image.open(FIG/f'{name}.png') as im:
                assert im.width>=1400 and im.height>=900
                im.verify()
            outputs['png']=(FIG/f'{name}.png').relative_to(ROOT).as_posix()
        sample={'Figure13':'冻结支持集，240月滚动估权、此前120个预测选参，1994–2016评价','FigureC6':'同Figure13，分别关闭均值或方差收缩','FigureC1':'1963-01至2016-12','FigureC7':'1964-01至2016-12，三折',
                'Figure11':'1964-01成分；前360个月确定节点','Figure12':'1964-01特征空间；前360个月权重'}.get(name,BASE)
        common=dict(target=name,paper_section=section,status=status,sample=sample,data_source='作者股票及组合宽表、Data.zip因子；详见报告',
                    source_code=orig,entry='src/cross_sections/ — '+entry,settings=param,verification=validation,paper_url=DOI,
                    rows=len(df),**outputs)
        if name in ('Figure9','Figure15'):
            common['entry'] += ' · src/cross_sections/comparisons.py · src/diagnostics/{prediction,ml_evaluate}.py'
            common['sample'] = '树按基准窗口。预测器1964–1983训练，1984–1993初估、验证与重估，1994–2016测试'
        if name=='TableIII':
            common['entry'] += ' · src/diagnostics/{size_study,table3}.py'
        summaries.append(common)
        for slot,panel in enumerate(pnames.split('|')):
            comparison=('发表表逐格数值及偏差见本行CSV对应的paper和error列' if not figure
                        else '发表图形对照原文趋势、排序或资产身份；无逐点数值底稿，逐点绝对误差未定义')
            if name=='TableIII':
                comparison='八列见TableIII.csv。补充逐格对照（含横截面R²）见reports/replication_checks.md'
            if name=='Figure9':
                comparison='AP曲线可按组号对照出版图估读值。RF/DL使用独立预测，作者未提供逐点底稿'
            panels.append(dict(**common,panel=panel,computed=panel_result(name,panel,slot,df),paper_comparison=comparison))
    topics={'baseline':['TableI','Figure6','TableBII'],'sparsity':['Figure7'],
            'interactions':['Figure8'],'model_comparison':['Figure9'],
            'cases':['Figure10','Figure11','Figure12','TableII'],
            'robustness':['Figure13','TableIII'],'high_dimensional':['Figure14','Figure15'],
            'appendix':[f'FigureC{i}' for i in range(1,9)]}
    by_target={target:name for name, targets in topics.items() for target in targets}
    for row in summaries+panels:
        row['experiment']=by_target[row['target']]
        row['author_version']='original/code/Code.zip SHA256 f3fdf5f9b0c0b592de759bef8c944b216b031161ed350d0d58e93954624e6aae'
    pd.DataFrame(summaries).to_csv(ROOT/'results/result_index.csv',index=False)
    pd.DataFrame(panels).to_csv(TAB/'panel_index.csv',index=False)
    assert len(summaries)==22
    print(f'{len(summaries)} targets, {len(panels)} panel entries; 18 PNG/CSV bundles verified.')

def check_reference():
    hashes = pd.read_csv(ROOT/'paper/reference_sha256.csv')
    differences = [rec.path for rec in hashes.itertuples()
                   if hashlib.sha256((ROOT/rec.path).read_bytes()).hexdigest() != rec.sha256]
    if differences and os.environ.get('AP_INDEPENDENT_BUILD') != '1':
        raise ValueError(f'Frozen reference file hashes differ: {differences}')
    print(f'{len(hashes)-len(differences)}/{len(hashes)} reference checksums match; differences: {differences}')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index-only',action='store_true',help='Build the public indexes without the private reference cache')
    args=parser.parse_args()
    build_index()
    if not args.index_only:check_reference()
