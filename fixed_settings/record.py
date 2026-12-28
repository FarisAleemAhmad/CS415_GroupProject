"""Slide-by-slide local recording. Recording only starts after a direct click."""
import os,sys,re,json,hashlib,shutil,webbrowser,time
from pathlib import Path
from http.server import HTTPServer,BaseHTTPRequestHandler
os.chdir(Path(__file__).resolve().parent)
from video import script,assemble,A
from urllib.parse import urlparse
def signature(t):return hashlib.sha256(t.encode()).hexdigest()
def clips(i):return [q for q in A.glob(f'{i:02d}.*') if q.suffix.lower() in ['.webm','.m4a','.mp3','.mov','.mp4','.ogg','.aac','.wav']]
class Local(BaseHTTPRequestHandler):
    def reply(self,data,kind='application/json',status=200):
        if not isinstance(data,bytes):data=json.dumps(data).encode()
        self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.headers.get('Host')!=host:return self.send_error(403)
        if self.path=='/':return self.reply(Path('record.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/script':
            data=[]
            for i,(title,t) in enumerate(script(),1):
                mark=A/f'{i:02d}.sha256'
                data.append(dict(title=title,text=t,signed=signature(t),saved=bool(clips(i)),outdated=mark.exists() and mark.read_text()!=signature(t)))
            return self.reply(data)
        m=re.fullmatch('/slide/(1[01]|[1-9])',self.path)
        if m:return self.reply(Path('slides/proof/'+m[1]+'.png').read_bytes(),'image/png')
        return self.send_error(404)
    def do_POST(self):
        if self.headers.get('Origin')!='http://'+host or self.headers.get('Host')!=host:return self.send_error(403)
        try:
            if self.path=='/assemble':
                assemble();return self.reply(dict(message='Video hazır. deliverables/CS415_Video.mp4'))
            m=re.fullmatch('/save/(1[01]|[1-9])/(webm|m4a|mov|mp4|ogg|aac|wav|mp3)',self.path)
            if not m:return self.send_error(400)
            i=int(m[1]);n=int(self.headers.get('Content-Length','0'))
            if not 50<n<50000000:raise ValueError('Kayıt boyutu uygun değil.')
            sig=signature(script()[i-1][1])
            if self.headers.get('X-Script')!=sig:raise ValueError('Metin değişti. Sayfayı yenileyin.')
            data=self.rfile.read(n)
            if len(data)!=n:raise ValueError('Dosya eksik.')
            for f in clips(i):
                backup=A/'previous';backup.mkdir(exist_ok=True)
                f.replace(backup/(str(time.time_ns())+'-'+f.name))
            (A/f'{i:02d}.{m[2]}').write_bytes(data)
            (A/f'{i:02d}.sha256').write_text(sig)
            self.reply(dict(message='Kayıt bu Mac’e kaydedildi.'))
        except Exception as e:self.reply(dict(message=str(e)),status=400)
if __name__=='__main__':
    with HTTPServer(('127.0.0.1',0),Local) as h:
        host='127.0.0.1:'+str(h.server_port);url='http://'+host+'/'
        print(url,flush=True)
        if '--test' not in sys.argv:webbrowser.open(url)
        try:h.serve_forever()
        except KeyboardInterrupt:pass
