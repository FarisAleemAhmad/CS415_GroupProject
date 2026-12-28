"""Pool complete matched experiments only. Report variability across seeds and products separately."""
from pathlib import Path
import json,csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.evaluation.metrics import compute_metrics
A=Path('analysis'); R=Path('figures');R.mkdir(exist_ok=True)
names={'textcnn':'TextCNN','distilbert':'DistilBERT'}
losses=['ce','oll','mll']
fields=['accuracy','macro_f1','mae','large_error_rate']
def metrics(y,p):
    v=compute_metrics(y,p)
    e=abs(y-p)
    v.update(pred5=(p==4).mean(),extreme=(e==4).mean())
    for i in range(5):
        v[f'recall{i+1}']=(e[y==i]==0).mean()
        v[f'ler{i+1}']=(e[y==i]>=2).mean()
        v[f'dist{i}']=(e==i).mean()
    return v
def run():
    test=pd.read_csv('data/processed/test.csv'); y=test.label.to_numpy()
    val=pd.read_csv('data/processed/val.csv').label.to_numpy()
    ids=pd.factorize(test.product_id)[0]; G=max(ids)+1
    keep=np.ones(len(y),bool);keep[json.loads((A/'duplicates.json').read_text())['test']['indices']]=False
    groups={}; per=[]; predictions={}; results={}; seeds={}; controls={}
    for m,model in names.items():
        for loss in losses+['wce']:
            groups[m,loss]={}
            for seed in range(3):
                reference = seed == 0 and loss != 'wce'
                root = Path('../results/runs') if reference else Path('results/runs')
                d = root / (f'{m}_{loss}_s{seed}_' + ('v2' if reference else 'mps'))
                if not (d/'metrics.json').exists(): continue
                r=json.loads((d/'metrics.json').read_text())
                if r['status']!='complete':continue
                a=r['args'];cnn=m=='textcnn'
                assert (a['seed'],a['model'],a['loss'],a['alpha'],a['lam'],a['max_len'])==(seed,m,loss,1.,.5,256)
                assert (a['epochs'],a['batch_size'],a['lr'],r['n_train'])==((6,64,.001,314504) if cnn else (2,32,.00003,100000))
                assert a.get('subset_seed',0)==0 and a.get('prediction','argmax')=='argmax'
                best=max(r['history'],key=lambda h:h['val_macro_f1'])
                assert best['epoch']==r['best_epoch'] and len(r['history'])==a['epochs']
                for split,ref in [('val',val),('test',y)]:
                    with np.load(d/(split+'_preds.npz'),allow_pickle=False) as z:
                        assert np.array_equal(z['y_true'],ref)
                        p=z['y_pred']; prob=z['probs'].astype(float)
                        assert prob.shape==(len(ref),5) and np.allclose(prob.sum(1),1,atol=.001)
                        assert (prob.max(1)-prob[np.arange(len(p)),p]).max()<=.001
                        v=metrics(ref,p)
                        for k in fields: assert abs(v[k]-(r['test'][k] if split=='test' else best['val_'+k]))<1e-8
                clean=compute_metrics(y[keep],p[keep])
                v.update({f'clean_{k}':x for k,x in clean.items()})
                v['minutes']=r['train_time_s']/60
                groups[m,loss][seed]=v;predictions[m,loss,seed]=p
                per.append(dict(model=model,loss=loss.upper(),seed=seed,epoch=r['best_epoch'],device=r['gpu'],**v))
        seeds[m]=sorted(set.intersection(*(set(groups[m,l]) for l in losses)))
        controls[m]=set(groups[m,'wce'])=={0,1,2} and len(seeds[m])==3
        for l in losses+(['wce'] if controls[m] else []):
            vals=[groups[m,l][s] for s in seeds[m]]
            results[m+'_'+l]={**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]},**{k+'_sd':float(np.std([v[k] for v in vals],ddof=1)) if len(vals)>1 else None for k in vals[0]}}
    pd.DataFrame(per).to_csv(A/'verified_runs.csv',index=False)
    base=json.loads(Path('../results/baselines/baselines.json').read_text())
    assert base['config']['n_test']==len(y)
    baseline={'Majority':base['majority']['test']}
    for n,k in [('TF-IDF','tfidf_unweighted'),('Balanced TF-IDF','tfidf_balanced')]:
        baseline[n]={f:float(np.mean([v['test'][f] for v in base[k]])) for f in fields}
    comparisons={}; D=np.bincount(ids);mat=[];keys=[]
    for m in names:
        b=results[m+'_ce']
        for l in ['oll','mll']+(['wce'] if controls[m] else []):
            key=m+'_'+l; a=results[key]
            dm=(a['mae']/b['mae']-1)*100;de=(a['large_error_rate']/b['large_error_rate']-1)*100;df=a['macro_f1']-b['macro_f1']
            comparisons[key]=dict(mae=dm,ler=de,f1=df,passed=bool(dm<=-3 and de<=-5 and df>=-.01))
            err=lambda loss:np.array([abs(predictions[m,loss,s]-y) for s in seeds[m]])
            e0=err('ce'); e1=err(l)
            for k,v in [('mae',e1-e0),('ler',(e1>=2)*1.-(e0>=2))]:
                mat.append(np.bincount(ids,weights=v.mean(0)));keys.append((key,k))
    # Draw product IDs together for all objectives and average paired error differences before sampling.
    rng=np.random.default_rng(415); ci=[]
    mat=np.array(mat).T
    for _ in range(20):
        pick=rng.integers(0,G,(100,G))
        weights=np.stack([np.bincount(row,minlength=G) for row in pick])
        ci.append((weights@mat)/(weights@D)[:,None])
    for (key,k),v in zip(keys,np.quantile(np.vstack(ci),[.025,.975],axis=0).T):
        comparisons[key][k+'_ci']=v.tolist()
    out=dict(results=results,seeds=seeds,controls=controls,baseline=baseline,comparisons=comparisons,n=len(per),clean=int(keep.sum()),rating=(np.bincount(y)/len(y)).tolist(),counts=np.bincount(y).tolist())
    (A/'summary.json').write_text(json.dumps(out,indent=2))
    pd.DataFrame(results).T.to_csv(A/'paired_means.csv')
    # Hold the qualitative cases fixed for all report versions.
    for idx in [2673,443]:
        print(idx,test.text[idx],y[idx]+1,[predictions['textcnn',l,0][idx]+1 for l in losses])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(7.05,4.08),layout='constrained')
    for row,(m,model) in enumerate(names.items()):
        for ax,l in zip(axes[row],losses):
            cm=np.mean([np.bincount(5*y+predictions[m,l,s],minlength=25).reshape(5,5) for s in seeds[m]],0)
            cm/=cm.sum(1)[:,None]
            ax.imshow(cm,cmap='Blues',vmin=0,vmax=1,aspect='auto')
            ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
            ax.set_title(model+' / '+l.upper(),fontsize=9,pad=4)
            for i,j in np.ndindex(5,5):ax.text(j,i,f'{100*cm[i,j]:.1f}',color='white' if cm[i,j]>.56 else '#102436',ha='center',va='center',fontsize=7.6)
            for sp in ax.spines.values():sp.set_visible(False)
            ax.tick_params(length=0,pad=2)
            if l=='ce':ax.set_ylabel('True rating')
            if row:ax.set_xlabel('Predicted rating',labelpad=2)
    fig.savefig(R/'confusion.pdf',bbox_inches='tight',pad_inches=.02);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7.02,1.95),layout='constrained')
    for ax,(m,name) in zip(axes,names.items()):
        for j,l in enumerate(losses):
            vals=[100*results[m+'_'+l]['dist'+str(i)] for i in range(1,5)]
            bars=ax.bar(np.arange(4)+(j-1)*.27,vals,.254,color=['#334558','#078479','#91afbf'][j],label=l.upper())
            ax.bar_label(bars,fmt='%.1f',fontsize=6.6,padding=1)
        ax.set_ylim(0,26);ax.set_title(name,fontsize=9,pad=0);ax.set_xticks(range(4),[1,2,3,4]);ax.set_xlabel('Absolute error (stars)',labelpad=1);ax.legend(fontsize=7,frameon=False,ncol=3,loc='upper right',handlelength=1)
        ax.set_ylabel('Test reviews (%)',labelpad=1)
    fig.savefig(R/'errors.pdf',bbox_inches='tight',pad_inches=.025);plt.close(fig)
    print('Verified',len(per),seeds,controls)
if __name__=='__main__':run()
