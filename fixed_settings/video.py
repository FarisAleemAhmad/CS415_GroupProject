"""Generate a silent rehearsal cut. Assemble the submission only with the group's own narration."""
import sys, re, math, json, shutil, subprocess, tempfile
from pathlib import Path
import imageio_ffmpeg
import wave
from PIL import Image
import numpy as np
from hashlib import sha256
F=imageio_ffmpeg.get_ffmpeg_exe()
import os
D=Path(os.environ.get('CS415_PREVIEW_DIR','deliverables')); A=Path('recordings')
narrators=['Efe']*3+['Ege']*2+['Faris']*4+['Ege','Faris']
def interaction(key,typing,prediction):
    return [(f'demo_frames/{key}-{j}.png',typing*.074) for j in range(10)]+[(f'demo_frames/{key}-input.png',typing*.26),(f'demo_frames/{key}-output.png',prediction)]
def sources(number,sec):
    if number==10:
        return [('slides/proof/10.png',sec*.13)]+interaction('a',sec*.10,sec*.29)+interaction('b',sec*.12,sec*.36)
    if number==0:
        return [frame for k in 'abc' for frame in interaction(k,3,7)]
    return [('slides/proof/%d.png'%number,sec)]
def run(args):
    subprocess.run([F,'-loglevel','error','-nostdin','-y',*map(str,args)],check=True)
def make(frames,out,audio=None):
    with tempfile.TemporaryDirectory(dir='cache') as t:
        tmp=Path(t);manifest=tmp/'timeline.ffconcat';video=tmp/'video.mp4'
        paths=[]
        for i,(fn,dur) in enumerate(frames):
            with Image.open(fn) as im:
                assert im.size==(1280,720)
                name=tmp/f'{i}.png'
                im.convert('RGB').save(name,compress_level=1)
                paths.append(name)
        content='ffconcat version 1.0\n'
        for name,(_,dur) in zip(paths,frames):
            content+=f"file {name.name}\nduration {dur:.6f}\n"
        manifest.write_text(content+f"file {paths[-1].name}\n")
        args=['-f','concat','-safe','1','-i',manifest]
        if audio:args+=['-i',audio,'-c:a','aac','-b:a','112k']
        run(args+['-vf','fps=5,format=yuv420p','-c:v','libx264','-threads','3','-preset','veryfast','-crf','18','-g','75','-movflags','+faststart','-t',str(sum(x[1] for x in frames)),video])
        reader=imageio_ffmpeg.read_frames(str(video));meta=next(reader);next(reader);reader.close()
        assert abs(meta['fps']-5)<.01
        pos=0
        for path,(_,dur) in zip(paths,frames):
            if dur>.45:
                raw=subprocess.check_output([F,'-loglevel','error','-nostdin','-ss',str(pos+dur/2),'-i',str(video),'-frames:v','1','-pix_fmt','rgb24','-f','rawvideo','-'])
                captured=np.frombuffer(raw,np.uint8).reshape(720,1280,3)
                ref=np.asarray(Image.open(path),dtype=np.int16)
                diff=np.abs(captured-ref).mean()
                assert diff<2,(path,diff)
            pos+=dur
        print('Checked',len(paths),'scenes at',meta['fps'],'fps')
        assert meta['size']==(1280,720) and abs(meta['duration']-sum(x[1] for x in frames))<.7
        assert meta['duration']<600 and video.stat().st_size<94_000_000
        if audio:assert meta.get('audio_codec')
        print(out,meta['duration'],video.stat().st_size)
        video.replace(out)
def script():
    return [v.strip().split('\n\n',1) for v in (D/'Speaker_Script.md').read_text().split('## ')[1:]]
def preview():
    scenes=script();assert len(scenes)==11
    times=[max(15,math.ceil(len(t.split())/1.95)+2) for _,t in scenes]
    times[9]=40
    make(sources(0,30),D/'Demo.mp4')
    make([fr for i,sec in enumerate(times,1) for fr in sources(i,sec)],D/'Rehearsal_silent.mp4')
    t=0;rows=[]
    for i,dur in enumerate(times,1):
        rows.append(f'{t//60:02}:{t%60:02}   {narrators[i-1]:6}   {scenes[i-1][0]}');t+=dur
    (D/'Timing.txt').write_text('\n'.join(rows)+f'\n{t//60:02}:{t%60:02}   End\n')
def assemble(test=False):
    scenes=script()
    info=json.loads(Path('analysis/summary.json').read_text())
    if not test and not all(len(s)==3 for s in info['seeds'].values()):raise ValueError('Ana eğitimler bitene kadar prova videosunu kullanın.')
    frames=[]
    with tempfile.TemporaryDirectory(dir='cache') as t:
        audio=Path(t)/'narration.wav'
        with wave.open(str(audio),'wb') as stream:
            stream.setparams((1,2,44100,0,'NONE',''))
            for i,(_,txt) in enumerate(scenes,1):
                if test:
                    frames.extend(sources(i,2));stream.writeframes(bytes(44100*4));continue
                prefix='%02d'%i
                files=[q for q in A.glob(prefix+'.*') if q.suffix.lower() in ('.wav','.m4a','.mp3','.webm','.ogg','.mp4','.aac','.mov')]
                if len(files)!=1:raise ValueError(f'{prefix} için tek bir kayıt gerekli.')
                meta=A/(prefix+'.sha256')
                if meta.exists() and meta.read_text()!=sha256(txt.encode()).hexdigest():raise ValueError(f'{prefix} metni güncellendi. Lütfen tekrar kaydedin.')
                raw=Path(t)/'clip.raw'
                run(['-i',files[0],'-vn','-ar','44100','-ac','1','-f','s16le',raw])
                data=raw.read_bytes();sec=len(data)/88200
                if not 2<sec<180:raise ValueError(f'{prefix} süresi uygun değil.')
                import numpy as np
                if np.max(np.abs(np.frombuffer(data,dtype=np.int16).astype(float)))<50:raise ValueError(prefix+' kaydı sessiz.')
                stream.writeframes(data+bytes(44100));frames.extend(sources(i,sec+.5))
        if sum(f[1] for f in frames)>598:raise ValueError('Toplam süre 10 dakikayı aşıyor. Uzun kayıtları kısaltın.')
        make(frames,Path(t)/'test.mp4' if test else D/'CS415_Video.mp4',audio)
if __name__=='__main__':
    if '--assemble' in sys.argv:assemble()
    elif '--test' in sys.argv:assemble(True)
    else:preview()
