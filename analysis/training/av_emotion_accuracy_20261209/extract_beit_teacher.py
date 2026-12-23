"""Frozen image-emotion teacher features, no semantic assumption about LABEL_i order."""
import argparse,concurrent.futures,json,sys,time
from pathlib import Path
import numpy as np,torch
from PIL import Image
from transformers import BeitForImageClassification,BeitImageProcessor
R=Path(__file__).resolve().parents[1];D=R/'models/face/beit_emotion_large';C=R/'cache/crema_beit_emotion_large'
TOKENS=None
torch.set_num_threads(2)

def main():
    global TOKENS
    parser=argparse.ArgumentParser();parser.add_argument('splits',nargs='*');parser.add_argument('--gpu',action='store_true');parser.add_argument('--ids',nargs='+');parser.add_argument('--tokens')
    args=parser.parse_args()
    if args.tokens:TOKENS=Path(args.tokens)
    if not (D/'provenance.json').is_file(): raise FileNotFoundError(D/'provenance.json')
    C.mkdir(parents=True,exist_ok=True)
    if TOKENS:TOKENS.mkdir(parents=True,exist_ok=True)
    splits=args.splits or ['train','val']
    manifest=json.load(open(R/'manifests/crema_d.json'))['samples']
    if args.ids:
        allowed=set(args.ids);rows=[r for r in manifest if r['clip_id'] in allowed];assert {r['clip_id'] for r in rows}==allowed
    else:rows=[r for r in manifest if r['split'] in splits]
    rows=[r for r in rows if not (C/(r['clip_id']+'.npz')).exists() or (TOKENS and not (TOKENS/(r['clip_id']+'.npy')).exists())]
    model=BeitForImageClassification.from_pretrained(str(D),local_files_only=True,torch_dtype=torch.float16).cuda().eval()
    processor=BeitImageProcessor.from_pretrained(str(D),local_files_only=True)
    def raw(row):
        with np.load(R/'cache/crema_native_face260'/(row['clip_id']+'.npz')) as z:images=z['faces']
        return processor(images=[Image.fromarray(im) for im in images],return_tensors='pt')['pixel_values']
    start=time.monotonic();audit=None
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor,torch.inference_mode():
        pending={i:executor.submit(raw,r) for i,r in enumerate(rows[:8])}
        for off in range(0,len(rows),4):
            batch=rows[off:off+4];images=[]
            for i in range(off,min(off+4,len(rows))):
                images.append(pending.pop(i).result())
                if i+8<len(rows):pending[i+8]=executor.submit(raw,rows[i+8])
            pixels=torch.cat(images).cuda().half()
            output=model.beit(pixel_values=pixels,output_hidden_states=True,return_dict=True)
            logits=model.classifier(output.pooler_output).float()
            if off==0:
                direct=model(pixel_values=pixels).logits.float();delta=float(abs(direct-logits).max());assert delta<1e-5
                audit=dict(reproduced_official_classifier_logits_max_difference=delta,processor=processor.to_dict(),image_hidden_shapes=[list(output.hidden_states[i].shape) for i in [12,24]])
                print('BEIT_TEACHER_INPUT_AUDIT',audit,flush=True)
            parts=[output.hidden_states[12][:,1:].float().mean(1),output.hidden_states[24][:,1:].float().mean(1),output.pooler_output.float()]
            parts=[(z-z.mean(-1,keepdim=True))/z.std(-1,correction=0,keepdim=True).clamp_min(1e-6) for z in parts]
            features=torch.cat(parts+[logits-logits.mean(-1,keepdim=True)],-1).reshape(len(batch),8,-1).cpu().numpy();assert features.shape[-1]==3079 and np.isfinite(features).all()
            prefix=output.hidden_states[22].reshape(len(batch),8,197,1024).cpu().numpy();assert prefix.dtype==np.float16
            for row,feature,token in zip(batch,features,prefix):
                path=C/(row['clip_id']+'.npz');temp=path.with_suffix('.part.npz');np.savez_compressed(temp,visual_seq=feature);temp.replace(path)
                if not TOKENS:continue
                path=TOKENS/(row['clip_id']+'.npy');temp=path.with_suffix('.part.npy');np.save(temp,token);temp.replace(path)
            if off%128==0:print('BEIT_TEACHER_FEATURES',off+len(batch),len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
    report=dict(source=json.load(open(D/'provenance.json')),dimensions=3079,
        features='meanpatch hidden12 1024,meanpatch hidden24 1024,officialmeanpooler1024,7centerednumericclasslogits; each1024block standardized perframe',
        source_class_order='generic LABEL_i from source config; treat logits as numbers, learn CREMA targets with original trainvotes; do not assert class mapping',
        pixels='same original eight native260 RGB faces; exact pinned HF official imageprocessor',labels_used=False,
        splits=splits,new_rows=len(rows),precision='frozenfp16',audit=audit,seconds=time.monotonic()-start,
        volatile_prefix=None if not TOKENS else dict(path=str(TOKENS),shape=[8,197,1024],dtype='float16',layer=22,rebuild='same extractor regenerates from originalvideos; lostonreboot'),
        caveat='303M parameter teacher, fullpipeline notcompact; potentialsmallstudent task separate')
    ((TOKENS or C)/'requested_input_extraction.json' if args.ids else C/('report_'+'_'.join(splits)+'.json')).write_text(json.dumps(report,indent=2));print('BEIT_TEACHER_FEATURES_COMPLETE',flush=True)

if __name__=='__main__':main()
