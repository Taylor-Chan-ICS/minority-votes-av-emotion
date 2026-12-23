"""Regenerate anonymous per-clip panel counts using the official participant key."""
import csv,sys,json,hashlib
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'analysis/training'))
from rater_variability_20261210.audit import CODES,rows,key,delay_milliseconds
D=root.parent/'analysis/inputs'
def create(src):
    keep={i['clip_id']:i['votes'] for i in json.loads((D/'manifest_crema.json').read_text())['samples'] if i['split']!='test'}
    filtered={key(i) for i in rows(src/'finishedEmoResponses.csv') if i['queryType']=='3' and i['clipName'] in keep and delay_milliseconds(i['ttr'])>10000}
    samples=[(i['clipName'],i['localid'],CODES.index(i['respEmo'])) for i in rows(src/'finishedResponses.csv') if i['queryType']=='3' and i['clipName'] in keep and key(i) not in filtered]
    assert len(samples)==60709==len({(c,r) for c,r,_ in samples})
    assert not any(not r for c,r,_ in samples)
    raters=sorted(set(r for c,r,y in samples))
    first,second=np.array_split(np.random.default_rng(20261219).permutation(raters),2)
    assert not set(first)&set(second)
    panel={k:j for j,r in enumerate([first,second]) for k in r}
    ans={k:np.zeros((2,6),int) for k in keep}
    for c,r,y in samples:ans[c][panel[r],y]+=1
    assert all(np.array_equal(ans[k].sum(0),v) for k,v in keep.items())
    vals=np.array(list(ans.values()))
    a={'counts':{k:x.tolist() for k,x in ans.items()},'panel_sizes':[len(first),len(second)],'total_votes':vals.sum((0,2)).tolist(),'positive':(vals.sum(2)>0).sum(0).tolist()}
    (root/'panels.json').write_text(json.dumps(a,separators=(',',':')),encoding='utf8')
    print({k:v for k,v in a.items() if k!='counts'})
if __name__=='__main__':create(Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'analysis/training/CREMA-D')
