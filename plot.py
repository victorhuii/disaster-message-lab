"""Regenerate figures from recorded evidence without retraining."""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/portfolio-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=['#0F766E','#111827','#0F766E99']),'figure.facecolor':'#F8FAFC','axes.facecolor':'#F8FAFC','font.size':11})
def save(root,fig):
 for ext in ('png','svg'):fig.savefig(root/f'docs/assets/evaluation.{ext}',dpi=150,bbox_inches='tight')

root=Path(__file__).resolve().parent;r=json.loads((root/'docs/evaluation.json').read_text());fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained');results=r['results'];x=[0,1]
for offset,(name,m) in zip([-.18,.18],results.items()):axes[0].bar([v+offset for v in x],[m['micro_F1'],m['macro_F1']],width=.34,label=name)
axes[0].set_xticks(x,['Micro F1','Macro F1']);axes[0].set(title='5,178 held-out message groups',ylabel='F1',ylim=(0,1));axes[0].legend(frameon=False,fontsize=9)
per=results['tfidf_logistic']['per_label'];axes[1].scatter([p['positive_support'] for p in per],[p['F1'] for p in per],color='#0F766E');axes[1].set_xscale('log');axes[1].set(title='All 35 supported labels',xlabel='Test positive examples · logarithmic scale',ylabel='Per-label F1',ylim=(0,1));save(root,fig)
