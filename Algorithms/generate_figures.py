from pathlib import Path
import re
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('source'); (p/'figures').mkdir(parents=True, exist_ok=True); r=pd.read_csv('results/S32_EXACT_OPTIMA.csv')
# New figures use computed results, not copied rounded values.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
cases=[('grafite','grafite','G → G'),('teflon','teflon','P → P'),('grafite','teflon','G → P'),('teflon','grafite','P → G')]
fig,axs=plt.subplots(2,2,figsize=(7.1,5.15),sharex=True,sharey=True,layout='constrained')
Ls=[0.,.5,1.,2.,4.,16.,np.inf]
for ax,(s,t,lab) in zip(axs.flat,cases):
 q=r[(r.source==s)&(r.target==t)&(r.grid=='full')&(r.d_mm==2)&(r.e_mm==.5)].set_index('L').loc[Ls]
 ax.fill_between(range(7),q.best_mm,q.fixed_map_mm,color='#d8e4ed',alpha=.75)
 ax.plot(range(7),q.best_mm,'o-',lw=1.6,color='#225f88',label='Favorable optimum')
 ax.plot(range(7),q.fixed_map_mm,'s--',lw=1.5,color='#a74b27',label='Fixed-map optimum')
 ax.plot(range(7),q.adversarial_refit_mm,'x',ms=5,color='black',label='Adversarial refit')
 ax.set_title(lab,loc='left',fontweight='bold');ax.grid(axis='y',alpha=.23);ax.set_xticks(range(7),['0','0.5','1','2','4','16','∞'])
fig.supxlabel('Declared Lipschitz cap L (scenario grid, not linear scale)');fig.supylabel('Minimum maximum error (nominal mm)');axs[0,0].legend(fontsize=8,loc='upper right');fig.savefig(p/'figures/exact_frontiers.pdf',bbox_inches='tight');plt.close(fig)
# Startup sensitivity plot, exact unrestricted values at d=e=0 and d=2,e=.5.
fig,axs=plt.subplots(1,2,figsize=(7,2.9),sharey=False,layout='constrained')
grids=['full','trim50','trim100','trim1000'];colors=['#397db2','#777777','#cb692f','#187c6e']
for ax,(d,e) in zip(axs,[(0.,0.),(2.,.5)]):
 for (s,t,lab),col in zip(cases,colors):
  q=r[(r.source==s)&(r.target==t)&(r.L==np.inf)&(r.d_mm==d)&(r.e_mm==e)&r.grid.isin(grids)].set_index('grid').loc[grids];ax.plot(range(4),q.best_mm,'o-',color=col,label=lab)
 ax.set_xticks(range(4),['0','50','100','1000']);ax.grid(axis='y',alpha=.24);ax.set_title(f'd={d:g}, e={e:g} mm');ax.set_xlabel('Initial rows omitted')
axs[0].set_ylabel('Exact favorable error (nominal mm)');axs[0].legend(ncol=2,fontsize=8,loc='center right');fig.savefig(p/'figures/startup.pdf',bbox_inches='tight');plt.close(fig)
# Illustrative one-dimensional box example, no real data.
fig,axs=plt.subplots(1,2,figsize=(7,2.65),layout='constrained',sharey=True)
for ax in axs:
 ax.add_patch(plt.Rectangle((-1,-.2),2,.4,facecolor='#d3e5f1',edgecolor='#367aa6',label='Observation 1 box'))
 ax.add_patch(plt.Rectangle((-1,1.8),2,.4,facecolor='#f0d9c7',edgecolor='#a75c2c',label='Observation 2 box'))
 ax.set_xlim(-1.3,1.3);ax.set_ylim(-.55,2.55);ax.set_xlabel('Input');ax.grid(alpha=.18)
axs[0].plot([-1,1],[0,2],color='#1a6e54',lw=2,label='f(x)=x+1');axs[0].scatter([-1,1],[0,2],c=['#367aa6','#a75c2c'],zorder=4);axs[0].set_title('Favorable: error 0');axs[0].set_ylabel('Target');axs[0].legend(fontsize=8,loc='center left')
axs[1].scatter([0,0],[-.2,2.2],c=['#367aa6','#a75c2c'],zorder=4);axs[1].axhline(1,color='#1a6e54',lw=2);axs[1].vlines(0,-.2,2.2,color='#a75c2c',linestyle=':');axs[1].annotate('1.2',xy=(0,.4),xytext=(.27,.4),arrowprops={'arrowstyle':'-'});axs[1].annotate('1.2',xy=(0,1.6),xytext=(.27,1.6),arrowprops={'arrowstyle':'-'});axs[1].set_title('Adversarial refit: error 1.2')
fig.savefig(p/'figures/box_example.pdf',bbox_inches='tight');plt.close(fig)
