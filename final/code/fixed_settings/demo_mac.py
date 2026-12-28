"""Local CPU demo. Only complete seed 1 models participate. No external API."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
import json,torch,sys,webbrowser,os
from src.models.textcnn import encode,TextCNN
os.chdir(Path(__file__).resolve().parent)
if not Path('assets/vocab.json').is_file():
    raise SystemExit('Build the TextCNN vocabulary and supply seed 1 checkpoints, or open slides/Demo.mp4 in the final package.')
vocab=json.loads(Path('assets/vocab.json').read_text())
torch.set_num_threads(3)
models={}
for l in ['ce','oll','mll']:
    d=Path('results/runs/textcnn_'+l+'_s1_mps')
    if not (d/'model.pt').is_file():continue
    if not (d/'metrics.json').exists() or json.loads((d/'metrics.json').read_text())['status']!='complete':continue
    state=torch.load(d/'model.pt',map_location='cpu',weights_only=True)
    model=TextCNN(state['emb.weight']);model.load_state_dict(state);models[l.upper()]=model.eval()
if not models:raise SystemExit('To run the demo, supply model.pt and metrics.json from at least one completed TextCNN seed 1 run. For a recorded example, open slides/Demo.mp4 in the final package.')
@torch.inference_mode()
def predict(t):
    if not t.strip():raise ValueError()
    x=torch.tensor([encode(t,vocab,256)])
    return {k:m(x).softmax(1)[0].tolist() for k,m in models.items()}
class Handler(BaseHTTPRequestHandler):
    def reply(self,content,kind):
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(content)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(content)
    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.reply(Path('demo.html').read_bytes(),'text/html; charset=utf-8')
    def do_POST(self):
        if self.path!='/predict' or self.headers.get_content_type()!='application/json' or self.headers.get('Host')!=host:return self.send_error(403)
        try:
            n=int(self.headers['content-length']);assert 0<n<24000
            req=json.loads(self.rfile.read(n)); t=req['text']; assert isinstance(t,str) and len(t)<=4000
            self.reply(json.dumps(predict(t)).encode(),'application/json')
        except (KeyError,ValueError,AssertionError,TypeError):self.send_error(400)
    def log_message(self,*a):pass
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]!='--capture':
        print(json.dumps(predict(' '.join(sys.argv[1:])),indent=2));sys.exit()
    with HTTPServer(('127.0.0.1',0),Handler) as srv:
        host='127.0.0.1:'+str(srv.server_port)
        url='http://'+host+'/'
        print(url,flush=True)
        if '--capture' not in sys.argv:
            print('Local demo is running. Press Control+C in this window to stop.')
            webbrowser.open(url)
        try:srv.serve_forever()
        except KeyboardInterrupt:pass
