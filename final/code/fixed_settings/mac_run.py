import sys,os,fcntl,time,subprocess,json
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import mac_training as m
import torch, numpy as np
from src.models.textcnn import TextCNN
from src.models.distilbert import DistilBertRater
device=torch.device("mps")
assert torch.backends.mps.is_available()
torch.set_num_threads(4)
def pilot(name):
    cnn=name=='textcnn'
    model=TextCNN(torch.from_numpy(np.load('assets/embedding.npy'))) if cnn else DistilBertRater('cache/distilbert')
    model.to(device)
    mb=64 if cnn else 32
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001 if cnn else 3e-5,foreach=False)
    x=torch.randint(100,25000,(mb,256),device=device)
    y=(torch.arange(mb)%5).to(device)
    for i in range(12):
        if i==3:t=time.monotonic()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('mps',dtype=torch.bfloat16,enabled=not cnn):
            z=m.forward(model,[x])
        loss=m.get_loss(['ce','oll','mll'][i%3]).to(device)(z.float(),y)
        loss.backward()
        opt.step()
        assert np.isfinite(loss.item())
        print(name,i,loss.item(),torch.mps.driver_allocated_memory()//2**20)
    print(name,'seconds per step',(time.monotonic()-t)/9)
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        pilot(sys.argv[2]);sys.exit()
    name,loss,seed=sys.argv[1],sys.argv[2],int(sys.argv[3])
    parts,sigs=m.load_data(name)
    cfg=m.config(name,loss,seed,sigs)
    cfg['hardware']=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    folder=Path(f'results/runs/{name}_{loss}_s{seed}_mps')
    m.train(cfg,parts,device,folder)
