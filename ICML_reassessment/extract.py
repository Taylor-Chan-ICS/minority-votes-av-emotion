"""Rebuild an independent lightweight audiovisual representation from local media."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import json, sys, hashlib, time, math, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2, av, onnxruntime as ort
from scipy.fft import rfft
from scipy.signal import resample_poly
cv2.setNumThreads(1)
origin=Path(__file__).resolve().parent
def setup(media,models):
    global detector, encoder, folder, bank, win
    folder=Path(media)
    detector=cv2.FaceDetectorYN.create('onnx',np.fromfile(Path(models)/'face_yunet.onnx',dtype=np.uint8),np.empty(0,np.uint8),(320,240),score_threshold=.65)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    encoder=ort.InferenceSession(str(Path(models)/'hse_embeddings.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    hz=700*(10**(np.linspace(0,2595*np.log10(1+8000/700),50)/2595)-1)
    grid=np.linspace(0,8000,257)[None,:]
    lo,md,hi=hz[:-2,None],hz[1:-1,None],hz[2:,None]
    bank=np.maximum(0,np.minimum((grid-lo)/(md-lo),(hi-grid)/(hi-md))).astype('f')
    win=np.hanning(400).astype('f')
def audio(signal,sr):
    g=math.gcd(sr,16000)
    signal=resample_poly(signal,16000//g,sr//g)
    frames=np.lib.stride_tricks.sliding_window_view(signal,400)[::160]
    mel=np.log(np.maximum(1e-7,abs(rfft(frames*win,n=512,axis=-1))**2 @ bank.T))
    return np.hstack([v for chunk in np.array_split(mel,4) for v in
          (chunk.mean(0),chunk.std(0),np.abs(np.diff(chunk,axis=0)).mean(0))]).astype('f')
def crop(frame):
    bgr=frame.to_ndarray(format='bgr24')
    h,w=bgr.shape[:2]
    detector.setInputSize((w,h))
    _,boxes=detector.detect(bgr)
    found=boxes is not None and len(boxes)>0
    if found:
        a,b,u,v=max(boxes,key=lambda z:z[2]*z[3]*z[-1])[:4]
        x,y,s=a+u/2,b+v/2,.55*max(u,v)
    else:
        x,y,s=w/2,h/2,.41*min(w,h)
    face=bgr[max(0,round(y-s)):min(h,round(y+s)),max(0,round(x-s)):min(w,round(x+s))]
    return cv2.resize(face,(224,224))[:,:,::-1],int(found)
def extract(clip):
    path=folder/(clip+'.flv')
    try:
        with av.open(str(path)) as v:
            vs=v.streams.video[0];ac=v.streams.audio[0]
            vs.thread_count=1;ac.thread_count=1
            samples=[];video=[]
            for x in v.decode(video=0,audio=0):
                if isinstance(x,av.VideoFrame): video.append(x)
                else:samples.append(x.to_ndarray().reshape(-1))
            wav=np.concatenate(samples).astype('f')
            sr=ac.rate
        a=audio(wav,sr)
        picks=[crop(video[min(len(video)-1,int(t*len(video)))]) for t in (.2,.4,.6,.8)]
        batch=np.stack([q[0] for q in picks]).astype('f')/255
        batch=((batch-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')).transpose(0,3,1,2).copy()
        logit,h=encoder.run(None,{'input':batch})
        emb=np.column_stack([h,logit])
        visual=np.hstack([emb.mean(0),emb.std(0)])
        assert a.shape==(576,) and visual.shape==(2576,) and np.isfinite(visual).all() and np.isfinite(a).all()
        return clip,a,visual,sum(x[1] for x in picks),len(video),len(wav),sr
    except Exception as e:
        return clip,str(e)
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--workers',type=int,default=5)
    arg.add_argument('--project',type=Path,default=origin.parent/'analysis/training')
    arg.add_argument('--cache',type=Path,default=origin/'cache')
    arg.add_argument('--limit',type=int,default=None)
    args=arg.parse_args()
    p=args.project
    folder=p/'CREMA-D/VideoFlash'
    models=next((p/'实验结果').rglob('hse_embeddings.onnx')).parent
    rows=json.loads((origin.parent/'analysis/inputs/manifest_crema.json').read_text())['samples']
    clips=sorted(i['clip_id'] for i in rows if i['split']!='test')[:args.limit]
    print('clips',len(clips),'workers',args.workers)
    args.cache.mkdir(exist_ok=True,parents=True)
    t=time.time()
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(str(folder),str(models))) as ex:
        for start in range(0,len(clips),128):
            ids=clips[start:start+128]
            output=args.cache/('x%04d_%04d.npz'%(start,len(ids)))
            if output.exists() and np.array_equal(np.load(output)['ids'],ids): continue
            y=list(ex.map(extract,ids,chunksize=3))
            errs=[i for i in y if len(i)<3]
            if errs:raise ValueError(errs[:4])
            _,a,v,found,frames,nsamp,sr=zip(*y)
            tmp=output.with_suffix('.tmp.npz')
            np.savez(tmp,ids=ids,audio=a,video=v,detected=found,frames=frames,nsamp=nsamp,sr=sr)
            tmp.replace(output)
            print('complete',start+len(ids),round(time.time()-t,1),'s, face detections',sum(found),flush=True)
    print('DONE')
if __name__=='__main__':main()
