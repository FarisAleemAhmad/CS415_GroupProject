import tempfile
from pathlib import Path
import numpy as np,torch,json
import mac_training as m
torch.set_num_threads(3)
assert torch.backends.mps.is_available()
for name in ['distilbert','textcnn']:
    path=next(Path('cache').glob(name+'_train_*npy'))
    x=torch.from_numpy(np.load(path,mmap_mode='c')[:160].copy())
    y=torch.from_numpy(m.load_split('train',limit=100000 if name=='distilbert' else None,seed=0).label.to_numpy()[:160].copy())
    # Dry runs only split the training portion. No test data enters these probes.
    parts=[(x[a:b],y[a:b]) for a,b in [(0,96),(96,128),(128,160)]]
    for loss in ['oll','wce']:
        with tempfile.TemporaryDirectory(dir='cache') as tmp:
            cfg=m.config(name,loss,11,[]);cfg['epochs']=1
            d=Path(tmp)
            m.train(cfg,parts,torch.device('mps'),d,stop_at=1)
            assert (d/'resume.pt').exists()
            m.train(cfg,parts,torch.device('mps'),d)
            assert json.loads((d/'metrics.json').read_text())['status']=='complete'
            print('OK',name,loss)
            torch.mps.empty_cache()
