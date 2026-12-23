import sys,time,json,concurrent.futures,hashlib
from pathlib import Path
import torch,numpy as np,av
from transformers import WavLMModel,AutoFeatureExtractor
R=Path(__file__).resolve().parents[1];D=R/'models/ser/wavlm_large_c1423ed';O=R/'cache/crema_wavlm_large'
def decode(row):
 chunks=[];res=av.AudioResampler(format='s16',layout='mono',rate=16000)
 with av.open(str(R/row['path'])) as c:
  for frame in c.decode(audio=0):chunks.extend(x.to_ndarray().ravel() for x in res.resample(frame))
  chunks.extend(x.to_ndarray().ravel() for x in res.resample(None))
 return row,np.concatenate(chunks).astype('float32')/32768
def main():
 O.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 splits=sys.argv[1:] or ['train','val'];rows=[r for r in json.load(open(R/'manifests/crema_d.json'))['samples'] if r['split'] in splits and not (O/(r['clip_id']+'.npz')).exists()]
 model=WavLMModel.from_pretrained(str(D),local_files_only=True).eval().cuda();processor=AutoFeatureExtractor.from_pretrained(str(D),local_files_only=True);stride,field=1,1
 for k,s in zip(model.config.conv_kernel,model.config.conv_stride):field+=(k-1)*stride;stride*=s
 start=time.monotonic()
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex,torch.inference_mode():
  it=ex.map(decode,rows)
  for i in range(0,len(rows),6):
   batch=[next(it) for _ in range(min(6,len(rows)-i))];waves=[x[1] for x in batch];inputs=processor(waves,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt').to('cuda')
   with torch.autocast('cuda',dtype=torch.float16):h=model(**inputs,output_hidden_states=True).hidden_states
   for j,(r,w) in enumerate(batch):
    length=(len(w)-field)//stride+1;centers=torch.arange(length,device='cuda')*stride+(field-1)/2;edges=np.linspace(0,len(w),9);vals=[]
    for layer in [4,8,12,16,20,24]:
     t=h[layer][j,:length].float();pooled=[]
     for lo,hi in zip(edges[:-1],edges[1:]):
      chosen=t[(centers>=lo)&(centers<hi)]
      if not len(chosen):chosen=t[(centers-(lo+hi)/2).abs().argmin()][None]
      pooled.append(chosen.mean(0))
     vals.append(torch.stack(pooled))
    seq=torch.cat(vals,-1).cpu().numpy();np.savez_compressed(O/(r['clip_id']+'.npz'),audio_seq=seq,audio=seq.mean(0))
   if i%240==0:print('WAVLM_LARGE_FEATURES',i+len(batch),len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
 (O/('extractor_'+'_'.join(splits)+'.json')).write_text(json.dumps(dict(source='microsoft/wavlm-large',revision='c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c',weights_sha256=hashlib.sha256((D/'pytorch_model.bin').read_bytes()).hexdigest(),layers=[4,8,12,16,20,24],windows=8,splits=splits,pretraining='94k hours Libri-Light,GigaSpeech,VoxPopuli; no emotion dataset downstream fine-tuning',precision='fp16',seconds=time.monotonic()-start),indent=2));print('WAVLM_LARGE_EXTRACTION_COMPLETE',flush=True)
if __name__=='__main__':main()
