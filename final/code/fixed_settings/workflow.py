"""Draw the workflow figure of the report."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('figures');R.mkdir(exist_ok=True)
plt.rcParams['pdf.fonttype']=42
fig,ax=plt.subplots(figsize=(3.44,1.05));fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98);ax.set_xlim(0,10.3);ax.set_ylim(0,3);ax.axis('off')
for x,y,t in [(1,1.5,'Review\ntext'),(4,2.35,'TextCNN'),(4,.65,'DistilBERT'),(7,1.5,'Softmax\n5 classes'),(9.48,1.5,'Top\nrating')]:
    ax.text(x,y,t,ha='center',va='center',fontsize=7.6,color='#102536',bbox=dict(boxstyle='round,pad=.28',fc='#edf4f6',ec='#477589',lw=.65))
for y in [2.35,.65]:
    for p,q in [((1.88,1.5),(2.76,y)),((5.22,y),(5.99,1.5))]:
        ax.annotate('',q,p,arrowprops=dict(arrowstyle='->',lw=.85,color='#224359',shrinkA=0,shrinkB=0))
ax.annotate('',(8.66,1.5),(7.99,1.5),arrowprops=dict(arrowstyle='->',lw=.85,color='#224359',shrinkA=0,shrinkB=0))
fig.savefig(R/'workflow.pdf',bbox_inches='tight',pad_inches=.04)
