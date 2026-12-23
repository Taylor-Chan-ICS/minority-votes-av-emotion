"""Restore actual eight-frame facial detail directly from original videos."""
import concurrent.futures,json,time,os
from pathlib import Path
import numpy as np
import cv2
import av
R=Path(__file__).resolve().parents[1];O=R/'cache/crema_native_face260'
O.mkdir(exist_ok=True,parents=True)
DETECT=str(R/'models/face/face_yunet.onnx')

def one(row):
 cv2.setNumThreads(1)
 dest=O/(row['clip_id']+'.npz')
 if dest.exists():return row['clip_id'],None
 detector=cv2.FaceDetectorYN.create(DETECT,'',(320,240),score_threshold=.65)
 # Decode all frames once, choose eight nearest relative centers.
 frames=[];times=[]
 with av.open(str(R/row['path'])) as c:
  stream=c.streams.video[0];duration=float(stream.duration*stream.time_base) if stream.duration else c.duration/av.time_base
  for i,f in enumerate(c.decode(video=0)):
   frames.append(f.to_ndarray(format='rgb24'));times.append(float(f.time) if f.time is not None else i/float(stream.average_rate or 30))
 times=np.asarray(times);times-=times[0]
 chosen=[int(np.abs(times-(i+.5)*duration/8).argmin()) for i in range(8)]
 crops=[];previous=None;detected=0
 for idx in chosen:
  image=frames[idx];h,w=image.shape[:2];detector.setInputSize((w,h));_,faces=detector.detect(cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
  if faces is not None and len(faces):
   x,y,fw,fh=max(faces,key=lambda x:x[2]*x[3]*x[-1])[:4]
   previous=(x+fw/2,y+fh/2,1.04*max(fw,fh));detected+=1
  if previous is None:previous=(w/2,h/2,min(w,h)*.63)
  x,y,side=previous;l=max(0,round(x-side/2));rr=min(w,round(x+side/2));t=max(0,round(y-side/2));b=min(h,round(y+side/2))
  crops.append(cv2.resize(image[t:b,l:rr],(260,260),interpolation=cv2.INTER_LINEAR))
 temp=dest.with_suffix('.part.npz');np.savez_compressed(temp,faces=np.stack(crops),frame_indices=chosen,detected=detected);temp.replace(dest)
 return row['clip_id'],None

def safe(row):
 try:return one(row)
 except Exception as e:return row['clip_id'],repr(e)
if __name__=='__main__':
 rows=[r for r in json.load(open(R/'manifests/crema_d.json'))['samples'] if r['split'] in ('train','val')]
 start=time.monotonic();fail=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
  for i,(clip,error) in enumerate(ex.map(safe,rows,chunksize=5),1):
   if error:fail.append([clip,error])
   if i%250==0:print(i,len(rows),'seconds',round(time.monotonic()-start,1),'fail',len(fail),flush=True)
 (O/'preparation_report.json').write_text(json.dumps({'clips':len(rows),'failures':fail,'seconds':time.monotonic()-start,'source':'original VideoFlash; YuNet 1.04x face; true eight frames; 260px; no intermediate96px resize','splits':['train','val']},indent=2))
 print('NATIVE_CROPS_COMPLETE',fail,flush=True)
