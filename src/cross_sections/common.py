from plotting import *
with ZipFile(ROOT/'original/demo/Data.zip') as z:
    factors=pd.read_csv(z.open('factor/tradable_factors.csv')).set_index('Date')
assert list(factors.index)==DATES
def fmap(pair):
    alias={'ST_Rev':'ST_REV','LT_Rev':'LT_REV','LTurnover':'Lturnover'}
    xs=['Mkt-RF']+[alias.get(FEATURES[j],FEATURES[j]) for j in (0,*pair)]
    return {'FF3':['Mkt-RF','LME','BEME'],'FF5':['Mkt-RF','LME','BEME','OP','Investment'],
            'XSF':xs,'FF11':list(factors.columns[:11])}
def ports(d,name):
    return np.fromfile(d/f'{name}.bin').reshape(-1,636).T
def sr(y): return y.mean(axis=0)/y.std(axis=0,ddof=1)
def ols(y,F):
    X=np.column_stack([np.ones(len(F)),F]);beta=np.linalg.lstsq(X,y,rcond=None)[0]
    se=np.sqrt(((y-X@beta)**2).sum(axis=0)/(len(X)-X.shape[1])*np.linalg.inv(X.T@X)[0,0])
    return beta[0],se
def metrics(y,x,group):
    out={'sr':sr(y)}
    for key,cols in fmap(group).items():
        f=factors[cols].to_numpy()[360:]
        a,e=ols(y/y.mean(),f);out['alpha_'+key]=a;out['t_'+key]=a/e
        n=x.shape[1];p=len(cols)+1
        if n>p:
            intercepts,_=ols(x,f)
            out['r2_'+key]=100*(1-n/(n-p)*sum(intercepts**2)/sum(x.mean(axis=0)**2))
    return out
def regression_grid(x,train,valid,final):
    # On a fixed support the unpenalized-in-L1 solution is closed form.
    def solution(rows):
        z=x[rows];mu=z.mean(axis=0);D,V=np.linalg.eigh(np.cov(z,rowvar=False))
        v=V[:,D>1e-10];eig=D[D>1e-10]
        targets=mu[:,None]+np.mean(mu)*np.arange(19)[None,:]*.05
        return np.stack([v@((v.T@targets)/(eig[:,None]+l)) for l in np.logspace(-5,-8,13)])
    w=solution(train);ret=np.einsum('tp,jpi->tji',x[valid],w);j,i=np.unravel_index(np.nanargmax(sr(ret)),(13,19))
    w=solution(final)[j,:,i]
    return w/abs(w.sum()),i*.05,np.logspace(-5,-8,13)[j]
