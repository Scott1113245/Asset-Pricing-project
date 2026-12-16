from common import *
from comparisons import figure9, figure15
def all_groups(file):
    return pd.concat([pd.read_csv(CACHE/f'g{i:02}'/file).assign(id=i) for i in range(1,37)],ignore_index=True)
def cross_sections(topic):
    m=all_groups('empirical.csv')
    # A portfolio formed only from the regressors has zero residual variance.
    for i,pair in enumerate(PAIRS,1):
        f=fmap(pair);mask=m.id.eq(i)&m.model.eq('XSF')
        for lab,cols in f.items():
            if set(f['XSF']).issubset(cols):
                m.loc[mask,'alpha_'+lab]=0.;m.loc[mask,'t_'+lab]=np.nan
    m.to_csv(TAB/'cross_sections.csv',index=False)
    ap40=m.query("model=='AP40'").sort_values(['sr','id']).id
    ap10=m.query("model=='AP10'").sort_values(['sr','id']).id
    trid=['AP40','TS32','TS64']; ten=['AP10','TS32','TS64','XSF']
    if topic == 'baseline':
        model_lines('Figure6',[(m,'sr',trid+['XSF'],'Monthly SR'),(m,'t_FF5',trid,'FF5 alpha t'),(m,'r2_FF5',trid,'Adjusted FF5 XS-R² (%)')],ap40)
        p=pd.read_csv(ROOT/'paper/paper_bii.csv')
        a=m.query("model=='AP10'").merge(p,on='id',suffixes=('','_paper'))
        for col in p.columns[1:]:
            a[col+'_abs_error']=(a[col]-a[col+'_paper']).abs()
        a.sort_values('sr_paper').to_csv(TAB/'TableBII.csv',index=False)
    if topic == 'sparsity':
        model_lines('Figure7',[(m,'sr',ten,'Monthly SR')],ap10)
    if topic == 'interactions':
        model_lines('Figure8',[(m,'sr',['AP10','AP40','No interaction 10','No interaction 40'],'Monthly SR')],ap10)
    if topic == 'model_comparison':
        figure9(m)
    if topic == 'appendix':
        model_lines('FigureC2',[(m,'t_XSF',trid,'XSF alpha t'),(m,'t_FF11',trid,'FF11 alpha t'),(m,'r2_XSF',trid,'Adjusted XSF XS-R² (%)')],ap40)
        model_lines('FigureC4',[(m,'t_FF5',ten,'FF5 alpha t')],ap10)
        p=all_groups('rppca.csv');order=p.query("model=='AP40'").sort_values('sr').id
        model_lines('FigureC3',[(p,'sr',trid,'RP-PCA monthly SR'),(p,'t_AP40',trid,'AP40 alpha t'),(p,'t_TS32',trid,'TS32 alpha t')],order)
    if topic == 'robustness':
        r=all_groups('rolling.csv').groupby(['id','model'])[['both','ridge_only','mean_only','neither']].agg(sr).reset_index()
        rr=r.rename(columns={'both':'sr'}).copy();rr.model+=' rolling'
        model_lines('Figure13',[(pd.concat([rr,m]),'sr',['AP40','TS64','AP40 rolling','TS64 rolling'],'Monthly SR')],ap40)
        roll=[]
        for label in ['AP40','TS64']:
            g=r[r.model.eq(label)].drop(columns='model').melt('id',var_name='model',value_name='sr')
            roll.append((g,'sr',['both','mean_only','ridge_only','neither'],f'{label} rolling monthly SR'))
        model_lines('FigureC6',roll,ap40)
        r.to_csv(TAB/'rolling_SR.csv',index=False)

def high_dimensional():
    labels=['public10','tree40','Quintile','Decile','DS6','DS25','vtree10','vtree40']
    hs=[];d=CACHE/'high'
    for name in labels+['tree10']:
        x=ports(d,name);tag=name+'_selection' if name.startswith('vtree') else name
        w=pd.read_csv(d/f'{tag}_weights.csv')
        for k,wk in w.groupby('k'):
            z=x[:,wk.idx-1];b=wk.weight.to_numpy();m0=wk.lambda0.iloc[0];ridge=wk.lambda2.iloc[0]
            if name.startswith('vtree'):
                ix=pd.read_csv(d/f'{tag}_train.csv').query('k==@k').idx.to_numpy()-1
                _,m0,ridge=regression_grid(x[:,ix],slice(240),slice(240,360),slice(360))
                pre=z[:360];mu=pre.mean(0);D,V=np.linalg.eigh(np.cov(pre,rowvar=False));ok=D>1e-10
                b=V[:,ok]@((V[:,ok].T@(mu+m0*mu.mean()))/(D[ok]+ridge))
            r=z[360:]@b;alpha,e=ols(r/r.mean(),factors[fmap((3,4))['FF11']].iloc[360:])
            hs.append(dict(model=name,k=k,candidates=x.shape[1],sr=sr(r),t_FF11=alpha/e,lambda0=m0,lambda2=ridge))
    h=pd.DataFrame(hs);h.to_csv(TAB/'ten_feature_grid.csv',index=False)
    model_lines('Figure14',[(h,'sr',labels[:6],'Monthly SR')],range(5,51),'k')
    figure15(h)
    model_lines('FigureC5',[(h,'t_FF11',labels[:6],'FF11 alpha t')],range(5,51),'k')

def size_table():
    # Economically specified market-cap filters, both chosen before evaluating OOS values.
    out=[]
    for panel,src,d in [('A','g16','size_filter'),('B','g38','g38')]:
        for name in ['tree','ts32','ts64']:
            w=pd.read_csv(CACHE/d/f'{name}_weights.csv')
            for k,wk in w.groupby('k'):
                x=ports(CACHE/src,name)[360:,wk.idx-1];r=x@wk.weight
                out.append(dict(panel=panel,model=f'AP{k}' if name=='tree' else name.upper(),selected=k,lambda0=wk.lambda0.iloc[0],lambda2=wk.lambda2.iloc[0],**metrics(r,x,(3,4))))
    t=pd.DataFrame(out).merge(pd.read_csv(ROOT/'paper/paper_iii.csv'),on=['panel','model'],suffixes=('','_paper'))
    for c in t.filter(regex='_paper$'):t[c[:-6]+'_abs_error']=abs(t[c[:-6]]-t[c])
    t.to_csv(TAB/'TableIII.csv',index=False)
def cv():
    vals=[]
    for i in range(1,37):
        for label,model in [('tree','AP40'),('ts32','TS32'),('ts64','TS64')]:
            df=pd.read_csv(CACHE/f'g{i:02}/cv_{label}.csv')
            assert len(df)==3*247
            g=df.groupby(['j','i'])[['sr','t']].mean().dropna()
            j,l=g.sr.idxmax();vals.append(dict(id=i,model=model,sr=g.loc[(j,l),'sr'],t=g.loc[(j,l),'t'],lambda0=.05*(l-1),lambda2=10**(-5-.25*(j-1))))
    f=pd.DataFrame(vals);f.to_csv(TAB/'threefold.csv',index=False)
    model_lines('FigureC7',[(f,'sr',['AP40','TS32','TS64'],'Threefold SR'),(f,'t',['AP40','TS32','TS64'],'FF11 alpha t')],f[f.model.eq('AP40')].sort_values('sr').id)

if __name__ == '__main__':
    import sys
    topic = sys.argv[1]
    if topic == 'cv':
        cv()
    elif topic == 'high_dimensional':
        high_dimensional()
    elif topic == 'size_table':
        size_table()
    else:
        cross_sections(topic)
