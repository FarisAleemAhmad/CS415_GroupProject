import numpy as np,json,subprocess,csv
from statistics import mean
from pathlib import Path
import matplotlib.pyplot as plt
from evaluate import A,R,fields,names,losses
s=json.loads((A/'summary.json').read_text());r=s['results']; c=s['comparisons']
n={m:len(v) for m,v in s['seeds'].items()};full=min(n.values())==3
ctrl=s['controls'];both=all(ctrl.values())
def rate(v):return f'{100*v:.2f}\\%'
def desc(a,b,unit=''):
    return ('fell' if b<a else 'rose')+f' from {a:.3f} to {b:.3f}'+unit
def write(key,val):
    with (R/'values.tex').open('a') as f:f.write('\\newcommand{\\'+key+'}{'+val+'}\n')
(R/'values.tex').write_text('')
write('reportstage','Final report' if full and both else 'Interim analysis')
basis=', '.join(str(v)+' '+names[m]+' run'+('s' if v>1 else '') for m,v in n.items())
write('runprotocol','For CE, OLL and MLL, seed 0 used an RTX 3070 Ti with PyTorch 2.5.1 and mixed FP16 for DistilBERT.'+(' We ran additional seeds on an Apple M3 Pro with PyTorch 2.13, using FP32 for TextCNN and mixed BF16 for DistilBERT. We verified identical split sizes and held-out label order. Differences in software, batch ordering and precision contribute to the observed spread.' if max(n.values())>1 else ' The current comparison uses one seed per objective.'))
write('controlprotocol',r'For the weighted CE (WCE) control, each label $y$ receives weight $n/(5n_y)$, where $n_y$ is the training count for rating $y$ and $n$ is the training size. We ran all WCE seeds on the Mac.' if any(ctrl.values()) else 'The linear baselines provide a separate class-weighting comparison.')
b=json.loads(Path('../results/baselines/baselines.json').read_text())
def cell(v,f):
    z,d=(100,2) if f in [fields[0],fields[-1]] else (1,3)
    a=f'{z*v[f]:.{d}f}'
    return a if v.get(f+'_sd') is None else a+f' $\\pm$ {z*v[f+"_sd"]:.{d}f}'
def row(*cells):return ' & '.join(map(str,cells))+r' \\'+'\n'
main=rare=delta=''; passes=[]; prior=[]; low=[]; controls=[]
for model,k in zip(s['baseline'],['majority','tfidf_unweighted','tfidf_balanced']):
    v=s['baseline'][model]
    if k!='majority':
        for f in fields:v[f+'_sd']=np.std([t['test'][f] for t in b[k]],ddof=1)
    main+=row(model,'Constant' if k=='majority' else 'Logistic',1 if k=='majority' else 3,*[cell(v,f) for f in fields])
for m,name in names.items():
    main+='\\midrule\n'
    if m=='distilbert':rare+='\\midrule\n';delta+='\\midrule\n'
    for l in losses+(['wce'] if ctrl[m] else []):
        v=r[m+'_'+l];label=name if l=='ce' else ''
        main+=row(label,l.upper(),n[m],*[cell(v,f) for f in fields])
        rare+=row(label,l.upper(),*[f'{100*v[k]:.1f}' for k in ['recall1','recall2','ler1','ler2','pred5']])
        if l in ['oll','mll']:
            a=c[m+'_'+l];status='Pending' if n[m]<3 else ('Pass' if a['passed'] else 'Fail')
            delta+=row(name if l=='oll' else '',l.upper(),f'{a["mae"]:+.1f}',f'{a["ler"]:+.1f}',f'{a["f1"]:+.3f}',status)
            if a['passed']:passes.append(l.upper()+' on '+name)
    ce,ol,ml=[r[m+'_'+k] for k in losses]
    prior.append(f'For {name}, switching from CE to OLL changed MAE from {ce["mae"]:.3f} to {ol["mae"]:.3f} and LER from {rate(ce["large_error_rate"])} to {rate(ol["large_error_rate"])}. MLL yielded an MAE of {ml["mae"]:.3f} with a macro-F1 of {ml["macro_f1"]:.3f}.')
    low.append(f'For {name}, OLL changed the share of five-star predictions from {rate(ce["pred5"])} to {rate(ol["pred5"])}. Among two-star reviews, recall {desc(ce["recall2"],ol["recall2"])} and LER changed from {rate(ce["ler2"])} to {rate(ol["ler2"])}.')
    if ctrl[m]:
        w=r[m+'_wce'];better='lower' if w['mae']<ol['mae'] else 'higher'
        controls.append(f'For {name}, weighted CE (WCE) achieved {w["mae"]:.3f} MAE, {abs(ol["mae"]-w["mae"]):.3f} stars {better} than OLL. Its macro-F1 was {w["macro_f1"]:.3f}.')
for k,v in [('mainrows',main),('rare',rare),('deltas',delta)]: (R/(k+'.tex')).write_text(v+r"\bottomrule")
a,d=c['textcnn_oll'],c['distilbert_oll']
write('abstractresults',('Across three seeds' if full else 'In the matched runs')+f', compared with CE, OLL reduced mean absolute error (MAE) by {-a["mae"]:.1f}\\% and errors of at least two stars by {-a["ler"]:.1f}\\% on TextCNN. On DistilBERT, these large errors fell by {-d["ler"]:.1f}\\% while MAE changed by {d["mae"]:+.1f}\\%.')
v=r['distilbert_ce'];w=r['distilbert_oll']
minor=f'DistilBERT with OLL made large errors on {rate(w["ler1"])} of one-star reviews, compared with {rate(v["ler1"])} under CE.'
write('minorabstract',minor)
interpret=[]
for m,model in names.items():
    o=r[m+'_oll'];b=r[m+'_ce']
    interpret.append(f'For {model}, errors of exactly one star changed from {rate(b["dist1"])} to {rate(o["dist1"])}, and four-star gaps from {rate(b["extreme"])} to {rate(o["extreme"])}.')
write('interpretation',' '.join(interpret)+' On DistilBERT, more frequent misses by one star offset the savings from fewer large errors.')
write('primaryresults',' '.join(prior)+f' TextCNN with MLL preserved most of the CE accuracy ({rate(r["textcnn_mll"]["accuracy"])} versus {rate(r["textcnn_ce"]["accuracy"])}).'+' Table~\\ref{tab:deltas} compares the changes with the thresholds.')
write('minorresults',' '.join(low)+' '+minor+f' On TextCNN, OLL reduced one-star recall from {rate(r["textcnn_ce"]["recall1"])} to {rate(r["textcnn_oll"]["recall1"])}, even as LER for that class fell from {rate(r["textcnn_ce"]["ler1"])} to {rate(r["textcnn_oll"]["ler1"])}.')
write('intervals',' and '.join('$[%.4f,%.4f]$ for %s'%(*c[m+'_oll']['mae_ci'],name) for m,name in names.items())+'.')
# Timing and sensitivity checks use only the two matched Apple runs per loss.
if full and both:
    with (A/'verified_runs.csv').open() as fh:
        fitted=list(csv.DictReader(fh))
    def matched(model,loss,metric):
        sample=[row for row in fitted if row['model']==model and row['loss']==loss and row['seed'] in ('1','2')]
        assert sorted(row['seed'] for row in sample)==['1','2'] and all(row['device']=='mps' for row in sample)
        return mean(float(row[metric]) for row in sample)
    t,dw=r['textcnn_wce'],r['distilbert_wce']
    gaps=[matched(model,'WCE','mae')-matched(model,'OLL','mae') for model in names.values()]
    write('controlresults',f'Neural reweighting had a different effect. Relative to CE, WCE raised TextCNN macro-F1 from {r["textcnn_ce"]["macro_f1"]:.3f} to {t["macro_f1"]:.3f}, but also raised MAE from {r["textcnn_ce"]["mae"]:.3f} to {t["mae"]:.3f}. DistilBERT WCE had the largest MAE variation across seeds (mean {dw["mae"]:.3f}, SD {dw["mae_sd"]:.3f}). Restricting the comparison to seeds 1 and 2 on the same Mac, WCE still exceeded OLL in MAE by {gaps[0]:.3f} stars on TextCNN and {gaps[1]:.3f} on DistilBERT.')
    times=['{}, {}, {} and {}'.format(*(f'{matched(model,loss,"minutes"):.1f}' for loss in ('CE','OLL','MLL','WCE'))) for model in names.values()]
    write('runtimes',f'For CE, OLL, MLL and WCE, respectively, training and validation averaged {times[0]} minutes on TextCNN and {times[1]} minutes on DistilBERT (M3 Pro, seeds 1 and 2).')
    write('controlrare',f'WCE gave the lowest large error rates for both low ratings (Table~\\ref{{tab:rare}}). For five-star reviews, however, WCE raised LER from {rate(r["textcnn_ce"]["ler5"])} to {rate(t["ler5"])} on TextCNN and from {rate(r["distilbert_ce"]["ler5"])} to {rate(dw["ler5"])} on DistilBERT.')
else:
    write('controlresults',' '.join(controls) if controls else 'The linear comparison alone cannot establish how much reweighting would help a neural encoder.')
    write('controlrare','')
    write('runtimes','')
write('robustresults','Across the reported neural settings, the largest absolute change in mean MAE is %.5f stars and the largest change in LER is %.3f percentage points.'%(max(abs(x['clean_mae']-x['mae']) for x in r.values()),100*max(abs(x['clean_large_error_rate']-x['large_error_rate']) for x in r.values())))
insight=[]
for m,model in names.items():
    a=c[m+'_oll']
    if a['ler']<0 and a['mae']>0:insight.append(f'{model} illustrates the trade-off. OLL reduced the frequency of large errors, but the average miss grew.')
    elif a['ler']<0 and a['mae']<0:insight.append(f'On {model}, OLL reduced both the frequency of large errors and the average miss.')
write('takeaway',' '.join(insight) if not (both and full) else 'For DistilBERT, OLL reduced large errors overall, but the MAE interval included zero. Class weighting reduced severe mistakes on low ratings at the cost of greater average error in both architectures.')
write('conclusiontext',('Both OLL and MLL met all three targets on TextCNN. Neither met them on DistilBERT.' if passes==['OLL on TextCNN', 'MLL on TextCNN'] else ' and '.join(passes)+' met all three criteria relative to CE.' if passes else 'None of the four ordinal comparisons met all three criteria.') if full else 'The current evidence is preliminary. The three-seed decision remains open.')
plt.rcParams['pdf.fonttype']=42
fig,ax=plt.subplots(figsize=(3.44,1.05));fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98);ax.set_xlim(0,10.3);ax.set_ylim(0,3);ax.axis('off')
for x,y,t in [(1,1.5,'Review\ntext'),(4,2.35,'TextCNN'),(4,.65,'DistilBERT'),(7,1.5,'Softmax\n5 classes'),(9.48,1.5,'Top\nrating')]:
    ax.text(x,y,t,ha='center',va='center',fontsize=7.6,color='#102536',bbox=dict(boxstyle='round,pad=.28',fc='#edf4f6',ec='#477589',lw=.65))
for y in [2.35,.65]:
    for p,q in [((1.88,1.5),(2.76,y)),((5.22,y),(5.99,1.5))]:
        ax.annotate('',q,p,arrowprops=dict(arrowstyle='->',lw=.85,color='#224359',shrinkA=0,shrinkB=0))
ax.annotate('',(8.66,1.5),(7.99,1.5),arrowprops=dict(arrowstyle='->',lw=.85,color='#224359',shrinkA=0,shrinkB=0))
fig.savefig(R/'workflow.pdf',bbox_inches='tight',pad_inches=.04)
subprocess.run(['tectonic','--keep-logs','main.tex'],cwd=R,check=True)
