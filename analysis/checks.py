"""Independent mechanical checks of the reported results. No training or network."""
import ast,csv,hashlib,itertools,json,math
from pathlib import Path
import numpy as np
import functools
root=Path(__file__).resolve().parent
D=root/'inputs'
def read(file):
    return json.loads(file.read_text(encoding='utf8'))
j=read(root/'summary.json')
c=read(D/'cv_config.json')
for file,h in c['sources'].items():
    rel='crema_supervision_group_cv_20261213.py' if file=='cross_fit_entry' else file.split('study-20261209/')[-1]
    assert hashlib.sha256((root/'training'/rel).read_bytes()).hexdigest()==h,rel
for f in (root/'training').rglob('*.py'):
    compile(f.read_text(encoding='utf-8-sig'),str(f),'exec')
print('PASS - study code and manifest match the 10 archived SHA-256 values. Python syntax checked.')
audit=read(root/'vote_audit.json')
assert not audit['audit']['duplicate_development_participant_clip_responses']
assert sum(v['metrics']['retained_votes'] for v in audit['splits'].values())==60709
assert all(v['official_mismatches']==v['individual_response_mismatches']==0 for v in audit['splits'].values())
print('PASS - reconstructed 60,709 development votes and checked 6,296 count vectors.')
# Extract the actual tested count routine without running the complete analysis again.
tree=ast.parse((root/'reproduce.py').read_text(encoding='utf8'))
f=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='split_target')
exec(compile(ast.Module(body=[f],type_ignores=[]),'split_target','exec'))
for row in [(6,3,1),(2,2,1),(4,0,0,0),(3,3,3),(3,2,2,2),(2,1,1,1,1,1),(1,1,3,7)]:
    ballots=np.repeat(np.arange(len(row)),row)
    n=len(ballots)
    arr=np.zeros((len(row),len(row)))
    ways=0
    # Distinct subsets of viewer indices, independent of multivariate hypergeometric code.
    for ids in itertools.combinations(range(n),n//2):
        ways+=1
        a=np.bincount(ballots[list(ids)],minlength=len(row))
        w=np.flatnonzero(a==max(a))
        if len(w)>1:continue
        b=np.bincount(np.delete(ballots,list(ids)),minlength=len(row))
        b[w[0]]=0
        if sum(b):arr[w[0]]+=b/sum(b)
    np.testing.assert_allclose(arr/ways,split_target(row),atol=1e-12)
print('PASS - split-panel hypergeometric weights match exhaustive viewer-index enumeration on seven profiles.')
# Uniform-permutation identity on a group with repeated vectors.
q=np.array([[.6,.3,.1],[.6,.1,.3],[.6,.1,.3]])
z=np.array([[.1,.2,.3],[.9,-.9,.4],[.2,.8,.2]])
perms=list(itertools.permutations(range(3)))
changes=np.mean([np.any(q!=q[list(perm)],axis=1).mean() for perm in perms])
assert np.isclose(changes,1-(1/3)**2-(2/3)**2)
def loss(w):
    return np.mean(np.log(np.exp(z).sum(1))-(w*z).sum(1))
delta=np.mean([loss(q[list(perm)]) for perm in perms])-loss(q)
assert np.isclose(delta,((q-q.mean(0))*(z-z.mean(0))).sum(1).mean())
print('PASS - exact permutation count and fixed-logit identity on a group with repeated vectors.')
T=j['tables']
assert len(T)==30
for key,total in [('acc',5956),('mCE',5006),('pair',3894),('CE',6296)]:
    assert T['cv_oof_real'][key][1]==T['cv_oof_shuffle'][key][1]==total
# Independent check: compute the conditional score with scalar logs.
for mode in ('real','shuffle','matched_prior'):
    k='cv_oof_'+mode
    with (D/(k+'.csv')).open(encoding='utf8') as f:
        terms=[]
        for r in csv.DictReader(f):
            y,p=[json.loads(r[t]) for t in ('vote_counts','probabilities')]
            if y.count(max(y))!=1 or max(y)==sum(y):continue
            w=y.index(max(y))
            del y[w],p[w]
            terms.append(-math.fsum(t*math.log(v/sum(p)) for t,v in zip(y,p) if t)/sum(y))
    assert len(terms)==5006 and abs(math.fsum(terms)/len(terms)-T[k]['mCE'][0])<1e-12
print('PASS - all three main conditional losses match independent scalar recalculation.')
for k,n,hit,eligible in [('cal',1142,889,1062),('speech_source_frozen_io',240,198,232),
    ('song_source_frozen_io',84,64,82),('msp_source_frozen_io',257,25,164)]:
    assert T[k]['acc'][1:]==[eligible,hit] and T[k]['CE'][1]==n
assert j['zero']['speech']['real']['correct']==145 and j['zero']['song']['real']['correct']==61
assert abs(j['split_panel']['diff']+.03684934566)<1e-10
assert abs(j['sharpness']['shuffled']['fold_leader']['loss']-1.20089713)<1e-7
assert all(abs(v['interaction']-(v['own']-v['other']))<1e-12 for v in j['matches'].values())
print('PASS - key historical, adaptation, zero-shot and diagnostic results.')
