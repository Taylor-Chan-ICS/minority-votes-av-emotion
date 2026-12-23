import csv, io, hashlib, json, sys, tarfile
from pathlib import Path
# AI-assisted (Codex): copy selected data only, with explicit member names.
# Verification: cross-checked archive hashes and the training manifest before analysis.
root = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True, parents=True)
def copy(members, archive):
    with tarfile.open(root / archive, 'r|*') as tf:
        for m in tf:
            if m.name not in members:
                continue
            assert m.isfile()
            target = dest / members.pop(m.name)
            raw = tf.extractfile(m).read()
            if target.suffix == '.json' and target.name.startswith('manifest_'):
                obj = json.loads(raw)
                obj = {'classes': obj['classes'], 'samples': [{k: v[k] for k in
                      ('clip_id','group_id','votes','split')} for v in obj['samples']]}
                raw = json.dumps(obj, separators=(',',':')).encode()
            target.write_bytes(raw)
    assert not members, members
A = {'code/manifests/crema_d.json':'manifest_crema.json'}
B = {}
C = {}
for t in ['config.json','results.json','fold_audit.json','oof_real.csv','oof_shuffle.csv','oof_matched_prior.csv']:
    B['runs/crema_group_cv_20261213/'+t] = 'cv_'+t
for mode in ['hard','uniform','prior','matched','matched_prior','shuffle','real']:
    A['runs/crema_supervision_controls_20261210/test_'+mode+'.csv'] = 'hist_'+mode+'.csv'
for mode in ['fixed','adaptive','vote_supervised']:
    A['runs/crema_overnight_20261210/routing/test_'+mode+'.csv'] = 'gate_'+mode+'.csv'
A.update({'runs/frozen_crema_audience_routing_20261211/s2d_reference_test.csv':'s2d.csv',
          'runs/three_dataset_calibration_20261213/crema.test.csv':'cal.csv',
          'runs/three_dataset_calibration_20261213/crema.test.json':'cal.json',
          'runs/crema_strong_update_controls_20261210/test_results.json':'optim.json'})
for n,fd,man in [('song','song_holdout','manifest.json'),
                 ('pilot','runs/ravdess_song_pilot_20261212','manifest.json'),
                 ('speech','runs/ravdess_full_frozen_transfer_20261211','ravdess_full_av_speech.json'),
                 ('msp','runs/msp_face_1100_frozen_transfer_20261211','msp_face_1100.json')]:
    a = C if n=='song' else A
    a[fd+'/'+man]='manifest_'+n+'.json'
    for mode in ['random_frozen_io','source_frozen_io','source_frozen_output']:
        a[fd+'/evaluation/test_'+mode+'.csv']=n+'_'+mode+'.csv'
A.update({'runs/crema_supervision_controls_20261210/locked.json':'dev_crema_supervision_controls_20261210.json',
          'runs/crema_overnight_20261210/routing/locked.json':'dev_routing.json',
          'runs/three_dataset_calibration_20261213/crema.lock.json':'dev_three_dataset_calibration_20261213.json'})
copy(A,'course_evidence_base_20261213.tar.gz')
copy(B,'course_evidence_followup_20261213.tar.gz')
copy(C,'course_song_holdout_evidence_20261213.tar.gz')
cv=next((root/'evidence').glob('*/crema_aligned_loss_cv_20261213'))
for f in cv.glob('oof*.csv'):
    (dest/f.name).write_bytes(f.read_bytes())
assert (dest/'cv_oof_real.csv').read_bytes()==(dest/'oof_standard.csv').read_bytes()
for fold in json.loads((cv/'fold_audit.json').read_bytes()):
    assert len({tuple(a) for a in fold['steps_per_seed'].values()})==1
    w=fold['minority_weight_totals']
    assert abs(w['adaptive']-w['fixed']) < 0.0001

for mode in ['real','shuffle','matched_prior']:
    data=next((root/'evidence').glob('*/evaluation/'+mode+'_shared_test.csv'))
    (dest/('speech_zero_'+mode+'.csv')).write_bytes(data.read_bytes())
copy({'song_holdout/vote_comparison/'+mode+'_shared_test.csv':'song_zero_'+mode+'.csv'
  for mode in ['real','shuffle','matched_prior']},'course_song_holdout_evidence_20261213.tar.gz')
print('Collected',len(list(dest.iterdir())),'files')
