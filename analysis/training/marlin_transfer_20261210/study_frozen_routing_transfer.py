"""Adapt only input/output layers of the locked CREMA audience fusion model."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from actor_context_20261210.study_audience_modality_reliability import Fusion, infer as infer_routing, normalize
from inductive_fusion_20261210.study import apply_delta
from marlin_transfer_20261210.study import Fusion as ReferenceResidual, features, infer
from rater_variability_20261210.evaluate_minority import minority_values, paired_comparisons, summarize
from temporal_alignment_20261210.data import CLASSES, file_hash, read_json, save_predictions, votes, write_json


FROZEN = Path('runs/frozen_crema_audience_routing_20261211')
TARGETS = {'ravdess': Path('manifests/ravdess_transfer_expanded.json'),
           'msp_face': Path('manifests/msp_transfer_pilot.json')}
MODES = ('random_frozen_io', 'source_frozen_output', 'source_frozen_io')
SPLITS = ('train', 'val', 'test')
SEEDS = (13, 37, 71)
EPOCHS = 30
BATCH_SIZE = 32


class BoundaryLayers(nn.Module):
    def __init__(self, core, widths, outputs, adapt_input):
        super().__init__()
        self.core = core.requires_grad_(False).eval()
        self.scale = nn.ParameterList(nn.Parameter(torch.ones(d), requires_grad=adapt_input) for d in widths)
        self.offset = nn.ParameterList(nn.Parameter(torch.zeros(d), requires_grad=adapt_input) for d in widths)
        self.target = nn.ModuleList(nn.Linear(112, outputs) for _ in range(3))

    def forward(self, inputs, stats):
        x = [normalize(v, s) * scale + offset
             for v, s, scale, offset in zip(inputs, stats, self.scale, self.offset, strict=True)]
        a, v = self.core.a(x[0]), self.core.v(x[1])
        joint = torch.cat((a, v, (a-v).abs()), dim=1)
        native_audio = self.core.a_head(a).softmax(1)
        native_video = self.core.v_head(v).softmax(1)
        # Reuse the original router and its internal six-class cues exactly.
        weight = self.core.router(torch.cat((joint, native_audio, native_video), dim=1)).softmax(1)
        hidden = a, v, self.core.joint_head[0](joint)
        probability = torch.stack([h(z).softmax(1) for h,z in zip(self.target,hidden,strict=True)], dim=1)
        return (probability*weight[:, :, None]).sum(1)


def frozen_checksum(model):
    sha = hashlib.sha256()
    for name, value in model.state_dict().items():
        sha.update(name.encode())
        sha.update(value.detach().cpu().numpy().tobytes())
    return sha.hexdigest()


def checkpoint():
    for line in (FROZEN/'SHA256SUMS.txt').read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        if file_hash(FROZEN/name) != checksum:
            raise ValueError(f'Frozen archive hash mismatch: {name}')
    return torch.load(FROZEN/'vote_supervised.pt', map_location='cpu', weights_only=True)


def read_target(path, dataset):
    data = read_json(path)
    classes = data['classes']
    if data['dataset'] != dataset or len(classes) != len(set(classes)) or len(classes) < 3:
        raise ValueError('Unexpected target label mapping.')
    splits = defaultdict(list)
    groups, sources, ids = {}, {}, set()
    for row in data['samples']:
        split = row['split']
        clip, actor, source = (row[k] for k in ('clip_id','group_id','source_id'))
        counts = row['votes']
        if (split not in SPLITS or clip in ids or Path(clip).name != clip
                or groups.setdefault(str(actor),split) != split
                or sources.setdefault(str(source),split) != split
                or len(counts) != len(classes) or sum(counts) < 1
                or any(type(x) is not int or x < 0 for x in counts)):
            raise ValueError(f'Invalid target split or audience votes: {clip}')
        splits[split].append(row)
        ids.add(clip)
    return classes, {split:sorted(splits[split], key=lambda r:r['clip_id']) for split in SPLITS}


def load_streams(rows, root):
    v, a, b, temporal = features(rows, root/'cache', root/'s2d')
    visuals = torch.cat((v, temporal.mean(1), (temporal[:,2:]-temporal[:,:-2]).abs().mean(1)), dim=1)
    return torch.cat((a,b),dim=1), visuals


def classification(p, counts):
    q = counts / counts.sum(1,keepdims=True)
    truth, pred = counts.argmax(1), p.argmax(1)
    unique = (counts == counts.max(1,keepdims=True)).sum(1) == 1
    expected = np.bincount(truth[unique],minlength=counts.shape[1])
    proposed = np.bincount(pred[unique],minlength=counts.shape[1])
    tp = np.bincount(truth[unique & (pred == truth)],minlength=counts.shape[1])
    f1 = 2*tp/np.maximum(expected+proposed,1)
    minor, coverage = minority_values(p,counts)
    return dict(accuracy=float(tp.sum()/unique.sum()) if unique.any() else None,
                correct=int(tp.sum()), n=int(unique.sum()), total=len(p),
                macro_f1=float(f1[expected>0].mean()) if unique.any() else None,
                macro_f1_n_classes=int((expected>0).sum()), class_support=expected.tolist(),
                ce=float(-(q*np.log(p.clip(1e-12))).sum(1).mean()),
                brier=float(np.square(p-q).sum(1).mean()), coverage=coverage,
                minority={k:summarize(v) for k,v in minor.items()})


@torch.inference_mode()
def predict(model, streams, stats):
    model.eval()
    return torch.cat([model(tuple(a[i:i+128] for a in streams),stats)
                      for i in range(0,len(streams[0]),128)]).numpy()


def core_for(saved, index, pretrained):
    torch.manual_seed(SEEDS[index]+73)
    model = Fusion(saved['dims'],'vote_supervised')
    if pretrained:
        model.load_state_dict(saved['states'][index],strict=True)
    return model


def boundary_state(model):
    return {k:v.detach().clone() for k,v in model.state_dict().items() if not k.startswith('core.')}


def fit(index, mode, saved, classes, streams, counts, val, val_counts):
    core = core_for(saved,index,pretrained=mode!='random_frozen_io')
    before = frozen_checksum(core)
    torch.manual_seed(SEEDS[index])
    model = BoundaryLayers(core,saved['dims'],classes,adapt_input=mode!='source_frozen_output')
    stats = saved['stats']
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.002,weight_decay=.01)
    rng = torch.Generator().manual_seed(SEEDS[index]+2026)
    q = torch.from_numpy(counts)
    q = q/q.sum(1,keepdims=True)
    records, snapshots = [], []
    for _ in range(EPOCHS):
        model.train()
        model.core.eval()
        for idx in torch.randperm(len(q),generator=rng).split(BATCH_SIZE):
            p = model(tuple(z[idx] for z in streams),stats)
            loss = -(q[idx]*p.clamp_min(1e-12).log()).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        prediction = predict(model,val,stats)
        records.append((prediction,classification(prediction,val_counts)))
        snapshots.append(boundary_state(model))
    after = frozen_checksum(core)
    if before != after or any(p.grad is not None for p in core.parameters()):
        raise RuntimeError('The frozen model was modified during fitting.')
    return records, snapshots, before, sum(p.numel() for p in params)


def zero_shot(p, rows, classes):
    c = votes(rows)
    shared = [classes.index(label) for label in CLASSES]
    unambiguous = (c == c.max(1,keepdims=True)).sum(1)==1
    eligible = unambiguous & np.isin(c.argmax(1),shared)
    remap = np.asarray(shared)[p.argmax(1)]
    hits = (remap==c.argmax(1)) & eligible
    retain = c[:,shared].sum(1)>0
    return dict(correct=int(hits.sum()), eligible=int(eligible.sum()),
                original_unique_winners=int(unambiguous.sum()),
                accuracy=float(hits.sum()/eligible.sum()) if eligible.any() else None,
                shared_vote_class_metrics=classification(p[retain],c[retain][:,shared]) if retain.any() else None,
                excluded_votes=float(1-c[:,shared].sum()/c.sum()))


def routing_raw(saved, streams):
    predictions = []
    for index in range(len(SEEDS)):
        model = core_for(saved,index,True).eval()
        probabilities, _ = infer_routing(model,streams,saved['stats'])
        predictions.append(probabilities)
    return np.mean(predictions,axis=0)


def full_ensemble_zero_shot(source, rows, labels, feature_root):
    run = Path('runs/ravdess_beit8324_20261210')
    protocol = read_json(run/'zero_shot_metrics.json')
    with (run/'zero_shot.csv').open(encoding='utf-8',newline='') as f:
        table = {r['clip_id']:json.loads(r['probabilities']) for r in csv.DictReader(f)}
    originals = Path('runs/frozen_crema_s2d_beit_reference_20261211')
    for name, digest in protocol['source_checkpoint_sha256'].items():
        if file_hash(originals/name)!=digest:
            raise ValueError('RAVDESS BEiT predictions establish a different source reference.')
    if set(table)!={r['clip_id'] for r in rows}:
        raise ValueError('RAVDESS frozen BEiT predictions do not match the target evaluation set.')
    prior = torch.tensor([table[r['clip_id']] for r in rows],dtype=torch.float32)
    if prior.shape!=(len(rows),len(CLASSES)) or not torch.allclose(prior.sum(1),torch.ones(len(prior))):
        raise ValueError('Invalid six-class BEiT predictions.')
    lock = read_json(FROZEN/'s2d_reference_locked.json')
    residual = torch.load(FROZEN/'s2d_reference_residual.pt',map_location='cpu',weights_only=True)
    data = features(rows,feature_root/'cache',feature_root/'s2d')
    reference = ReferenceResidual(lock['selected']['mode'],residual['dims'])
    deltas = []
    for state in residual['states']:
        reference.load_state_dict(state,strict=True)
        deltas.append(infer(reference,prior,data,residual['stats'],'cpu'))
    base = apply_delta(prior,torch.stack(deltas).mean(0),lock['selected']['strength'])
    routing = read_json(FROZEN/'locked.json')
    mix = next(g['selected']['blend'] for g in routing['groups'] if g['mode']==routing['selected'])
    p = base*(1-mix)+source*mix
    return dict(s2d_reference=zero_shot(base,rows,labels), ensemble=zero_shot(p,rows,labels), mix=mix,
                beit_probabilities_sha256=file_hash(run/'zero_shot.csv'),
                input_checkpoints=protocol['source_checkpoint_sha256'])


def pair(base, p, c, rows):
    y = c.argmax(1)
    u = (c == c.max(1,keepdims=True)).sum(1)==1
    a, b = base.argmax(1)==y, p.argmax(1)==y
    actors = [r['group_id'] for r in rows]
    rng = np.random.default_rng(2107)
    groups = np.unique(actors)
    actor = np.asarray(actors)
    group_counts = np.array([(int((u & (actor==g)).sum()),int((u & (actor==g) & ~a & b).sum())-
                             int((u & (actor==g) & a & ~b).sum())) for g in groups])
    resample = group_counts[rng.integers(len(groups),size=(3000,len(groups)))].sum(1)
    resample = resample[resample[:,0]>0]
    av, _ = minority_values(base,c)
    bv, _ = minority_values(p,c)
    return dict(fixed=int((u & ~a & b).sum()), introduced=int((u & a & ~b).sum()),
                accuracy_difference_ci95=np.quantile(resample[:,1]/resample[:,0],[.025,.975]).tolist()
                if len(resample) else None,
                distribution_differences=paired_comparisons(av,bv,actors,3000,2107))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=TARGETS)
    manifests = parser.add_mutually_exclusive_group()
    manifests.add_argument('--manifest', type=Path)
    manifests.add_argument('--msp-manifest', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--features', required=True,type=Path)
    parser.add_argument('--out', required=True,type=Path)
    parser.add_argument('--resume', action='store_true', help='Reuse the saved validation selection.')
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    if (args.out/'results.json').exists():
        raise FileExistsError(args.out/'results.json')
    if args.msp_manifest and args.dataset != 'msp_face':
        parser.error('--msp-manifest requires --dataset msp_face.')
    manifest = args.manifest or args.msp_manifest or TARGETS[args.dataset]
    labels, split = read_target(manifest,args.dataset)
    saved = checkpoint()
    stamp = read_json(args.features/'features_complete.json')
    feature_manifest = stamp.get('manifest_sha256', stamp['settings'].get(str(manifest.resolve())))
    if (stamp['dataset'] != args.dataset or stamp['clips'] != sum(map(len,split.values()))
            or feature_manifest != file_hash(manifest)):
        raise ValueError('Feature extraction did not cover the target manifest.')
    counts = {key:len(value) for key,value in split.items()}
    actors = {key:len({r['group_id'] for r in value}) for key,value in split.items()}
    report = dict(dataset=args.dataset,classes=labels,clips=counts,actors=actors,seeds=SEEDS,
                  source_sha256=file_hash(FROZEN/'vote_supervised.pt'),manifest_sha256=file_hash(manifest),
                  model='CREMA-trained audience-supervised neural routing branch',
                  adaptation='Frozen fusion and routing parameters; only target boundary layers fitted.',
                  epochs=EPOCHS, selection='Mean validation distribution CE; override with higher Top-1 only on ties.')
    if any(not split[name] for name in SPLITS):
        available = [r for name in SPLITS for r in split[name]]
        x = load_streams(available,args.features)
        source = core_for(saved,0,True).eval()
        adapted = BoundaryLayers(source,saved['dims'],len(labels),True)
        proposal = predict(adapted,x,saved['stats'])
        if not np.isfinite(proposal).all() or not np.allclose(proposal.sum(1),1):
            raise ValueError('Target probe output was invalid.')
        report.update(status='media_probe_only',untrained_target_output_shape=list(proposal.shape),
                      probe_clips=[r['clip_id'] for r in available])
        write_json(args.out/'results.json',report)
        print('PROBE',counts,actors,proposal.shape,flush=True)
        return

    selection_path = args.out/'locked.json'
    if args.resume and selection_path.is_file():
        locked = read_json(selection_path)
        if locked['protocol']['source_sha256'] != report['source_sha256'] or (
                locked['protocol']['manifest_sha256'] != report['manifest_sha256']):
            raise ValueError('The saved validation lock used different data or model weights.')
        selections = locked['selections']
    else:
        train, val = (load_streams(split[key],args.features) for key in ('train','val'))
        c, cv = votes(split['train']), votes(split['val'])
        selections = {}
        for mode in MODES:
            fitted = [fit(i,mode,saved,len(labels),train,c,val,cv) for i in range(len(SEEDS))]
            history = [classification(np.mean([f[0][i][0] for f in fitted],axis=0),cv) for i in range(EPOCHS)]
            epoch = min(range(EPOCHS), key=lambda i:(history[i]['ce'],-history[i]['correct']))
            models = args.out/(mode+'.pt')
            checks = [f[2] for f in fitted]
            torch.save({'boundaries':[f[1][epoch] for f in fitted], 'frozen_sha256':checks},models)
            selections[mode] = dict(epoch=epoch+1, metrics=history[epoch], history=history, frozen_sha256=checks,
                                    boundary_checkpoint_sha256=file_hash(models), trainable_parameters=fitted[0][3])
            save_predictions(args.out/f'val_{mode}.csv',split['val'],np.mean([f[0][epoch][0] for f in fitted],axis=0))
            print('LOCKED',mode,epoch+1,history[epoch]['accuracy'],history[epoch]['ce'],flush=True)
        write_json(selection_path,dict(selections=selections,protocol=report))
    test_rows = split['test']
    test = load_streams(test_rows,args.features)
    ct = votes(test_rows)
    estimated, test_record = {}, {}
    for mode,lock in selections.items():
        p = []
        model_path = args.out/(mode+'.pt')
        if file_hash(model_path)!=lock['boundary_checkpoint_sha256']:
            raise ValueError('Target boundary checkpoint changed after validation selection.')
        weights = torch.load(model_path,map_location='cpu',weights_only=True)
        for i,boundary in enumerate(weights['boundaries']):
            core = core_for(saved,i,mode!='random_frozen_io')
            if frozen_checksum(core) != weights['frozen_sha256'][i]:
                raise ValueError('Wrong frozen backbone when evaluating the test set.')
            model = BoundaryLayers(core,saved['dims'],len(labels),mode!='source_frozen_output')
            state = model.state_dict()
            state.update(boundary)
            model.load_state_dict(state,strict=True)
            p.append(predict(model,test,saved['stats']))
        prediction = np.mean(p,axis=0)
        estimated[mode] = prediction
        test_record[mode] = classification(prediction,ct)
        save_predictions(args.out/f'test_{mode}.csv',test_rows,prediction)
        print('TEST',mode,test_record[mode]['accuracy'],test_record[mode]['ce'],flush=True)
    source = routing_raw(saved,test)
    pilot_reference_available = args.dataset == 'ravdess' and manifest.resolve() == TARGETS['ravdess'].resolve()
    ensemble = full_ensemble_zero_shot(source,test_rows,labels,args.features) if pilot_reference_available else None
    write_json(args.out/'results.json',dict(**report,status='complete',test=test_record,
        zero_shot_shared_classes=zero_shot(source,test_rows,labels),
        full_ensemble_zero_shot_shared_classes=ensemble,
        compared_to_random_frozen=pair(estimated['random_frozen_io'],estimated['source_frozen_io'],ct,test_rows),
        compared_to_frozen_output=pair(estimated['source_frozen_output'],estimated['source_frozen_io'],ct,test_rows)))


if __name__ == '__main__':
    main()
