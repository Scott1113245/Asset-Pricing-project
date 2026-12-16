"""Plot published tables without opening the original stock or factor archives."""
from panel import *
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(CACHE/'mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
def export(fig,name,frame):
    fig.savefig(FIG/f'{name}.png',dpi=300,bbox_inches='tight')
    frame.to_csv(FIG/f'{name}.csv',index=False)
    plt.close(fig);print(name,len(frame),flush=True)

def model_lines(name,panels,order,xcol='id'):
    fig,axes=plt.subplots(len(panels),1,figsize=(11,3.4*len(panels)),squeeze=False,layout='constrained')
    data=[]
    for j,(df,metric,models,title) in enumerate(panels):
        ax=axes[j,0]
        for k,model in enumerate(models):
            frame=df[df.model.eq(model)].set_index(xcol).reindex(order)
            legend={'public10':'AP Trees (10)','tree40':'AP Trees (40)','vtree10':'V Trees (10)',
                    'vtree40':'V Trees (40)','DS6':'Double sorts (2×3)','DS25':'Double sorts (5×5)'}
            ax.plot(np.arange(len(order)),frame[metric],label=legend.get(model,model),lw=1.35,marker=['o','s','^','x','+','v','d','*'][k%8],ms=3.3)
            data.append(pd.DataFrame({'panel':chr(65+j),'model':model,xcol:order,'axis_order':np.arange(len(order))+1,'metric':metric,'value':frame[metric].values}))
        take=np.arange(0,len(order),1 if xcol=='id' else 5)
        ax.set_xticks(take,np.asarray(order)[take],fontsize=7);ax.set(xlabel='Cross-section ID' if xcol=='id' else 'Number of selected assets',ylabel=title)
        if len(panels)>1:ax.set_title(chr(65+j),loc='left')
        ax.legend(ncol=min(4,len(models)),fontsize=8);ax.grid(axis='y',alpha=.15)
    export(fig,name,pd.concat(data,ignore_index=True))
