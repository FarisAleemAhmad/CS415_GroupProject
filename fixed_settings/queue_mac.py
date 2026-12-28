import os,sys,time,subprocess,fcntl,json,traceback
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
Path('logs').mkdir(exist_ok=True)
lock=open('.mac.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
Path('logs/pid').write_text(str(os.getpid()))
def log(*a):
    print(time.strftime('%F %T'),*a,flush=True)
failed=set()
models=['textcnn','distilbert']
main=[(m,l,s) for m in models for s in [1,2] for l in ['ce','oll','mll']]
controls=[(m,'wce',s) for m in models for s in [0,1,2]]
for m,l,s in main+controls:
    name=f'{m}_{l}_s{s}_mps'
    meta=Path('results/runs')/name/'metrics.json'
    if meta.exists() and json.loads(meta.read_text())['status']=='complete': continue
    if m in failed:continue
    log('START',name)
    with open('logs/'+name+'.log','a') as out:
        code=subprocess.call([sys.executable,'-u','mac_run.py',m,l,str(s)],stdout=out,stderr=subprocess.STDOUT)
    if code:
        log('Error',name,code);failed.add(m);continue
    log('DONE',name)
log('Queue ended',str(failed))
