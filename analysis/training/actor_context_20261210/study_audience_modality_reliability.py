"""Learn which audio or visual prediction agrees with joint audience votes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from actor_context_20261210.study_modality_counterfactual import DEFAULT_TABLE, features, unimodal_votes
from inductive_fusion_20261210.study import bundle
from marlin_transfer_20261210.study import standardizers
from rater_variability_20261210.evaluate_minority import minority_values, summarize
from temporal_alignment_20261210.data import (
    file_hash, load_predictions, read_json, read_manifest, save_predictions, votes, write_json,
)
from temporal_alignment_20261210.evaluate import paired_stats, score


MANIFEST = Path('manifests/crema_d.json')
S2D = Path('cache/crema_s2d_dfew_20261210')
REFERENCE = Path('runs/crema_s2d_dfew_20261210')
MODES = ('fixed', 'adaptive', 'vote_supervised')
SEEDS = (13, 37, 71)
BATCH = 128
BLENDS = (.25, .5)
AUX_WEIGHT = .35
ROUTE_WEIGHT = .25


def prepare(rows, device):
    visual, audio, second_audio, temporal = features(rows, Path('cache'), S2D)
    visual = torch.cat((visual, temporal.mean(1), (temporal[:, 2:]-temporal[:, :-2]).abs().mean(1)), dim=1)
    audio = torch.cat((audio, second_audio), dim=1)
    return audio.to(device), visual.to(device)


def normalize(x, settings):
    return ((x-settings[0]) / settings[1]).clamp(-12, 12)


def clip_head(dim, width=112):
    return nn.Sequential(nn.Linear(dim, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(.2))


class Fusion(nn.Module):
    def __init__(self, dims, mode):
        super().__init__()
        self.mode = mode
        self.a, self.v = (clip_head(width) for width in dims)
        self.a_head, self.v_head = nn.Linear(112, 6), nn.Linear(112, 6)
        self.joint_head = nn.Sequential(clip_head(112*3), nn.Linear(112, 6))
        self.router = nn.Sequential(clip_head(112*3 + 12, 32), nn.Linear(32, 3))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    def forward(self, streams, stats):
        a, v = (encoder(normalize(x, state))
                for encoder, x, state in zip((self.a, self.v), streams, stats, strict=True))
        h = torch.cat((a, v, (a-v).abs()), dim=1)
        za, zv, zj = self.a_head(a), self.v_head(v), self.joint_head(h)
        distributions = torch.stack((za, zv, zj), dim=1).softmax(-1)
        quality = torch.cat((h, distributions[:, 0], distributions[:, 1]), dim=1)
        route_logits = self.router(quality)
        prediction = distributions.mean(dim=1) if self.mode == 'fixed' else (
            distributions * route_logits.softmax(1)[:, :, None]).sum(1)
        return prediction, za, zv, route_logits


def fit(args, mode, seed, data, stats, valid):
    x, q, qa, qv = data
    torch.manual_seed(seed)
    rng = torch.Generator(device=args.device).manual_seed(seed+2048)
    model = Fusion([t.shape[1] for t in x], mode).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.03)
    checkpoints = []
    for epoch in range(1, args.epochs+1):
        model.train()
        for ix in torch.randperm(len(q), generator=rng, device=args.device).split(BATCH):
            prediction, a, v, route = model(tuple(z[ix] for z in x), stats)
            ce = -(q[ix] * prediction.clamp_min(1e-8).log()).sum(1).mean()
            loss = ce + AUX_WEIGHT * (F.cross_entropy(a, qa[ix]) + F.cross_entropy(v, qv[ix]))*.5
            if mode == 'vote_supervised':
                # Compare observed A/V distributions with the joint distribution during training.
                # The joint route learns from extra weight when neither modality alone is a close match.
                d_a = (qa[ix]-q[ix]).abs().sum(1)*.5
                d_v = (qv[ix]-q[ix]).abs().sum(1)*.5
                route_target = torch.stack((-d_a, -d_v, d_a.minimum(d_v)-.35), dim=1).mul(5).softmax(1)
                loss = loss + ROUTE_WEIGHT*F.cross_entropy(route, route_target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        p, routing = infer(model, valid, stats)
        state = {key: v.detach().cpu().clone() for key, v in model.state_dict().items()}
        checkpoints.append((p, routing.mean(0).tolist(), state))
        if epoch in (1,args.epochs):
            print('FIT', mode, seed, epoch, checkpoints[-1][1], flush=True)
    return checkpoints


@torch.inference_mode()
def infer(model, features, stats):
    model.eval()
    probs, routes = [], []
    for start in range(0,len(features[0]),BATCH):
        parts = tuple(x[start:start+BATCH] for x in features)
        p, _, _, r = model(parts, stats)
        probs.append(p.cpu())
        routes.append((r.softmax(1) if model.mode != 'fixed' else torch.full_like(r, 1/3)).cpu())
    return torch.cat(probs).numpy(), torch.cat(routes).numpy()


def collect(base, p, rows):
    c = votes(rows)
    details, coverage = minority_values(p, c)
    return dict(full=score(p,c), minority={k:summarize(x) for k,x in details.items()}, coverage=coverage,
                paired=paired_stats(base,p,c,[r['group_id'] for r in rows]))


def reference(rows, split):
    f = 'val_marlin_level_0.25.csv' if split == 'val' else 'test_locked.csv'
    return load_predictions(REFERENCE/f, rows)


def develop(args, split, assets):
    tr, va = split['train'], split['val']
    data, val = prepare(tr,args.device), prepare(va,args.device)
    stats = standardizers(data)
    raw = torch.from_numpy(votes(tr)).to(args.device)
    audio, visual = [x.to(args.device) for x in unimodal_votes(DEFAULT_TABLE,tr)]
    bundle_data = data, raw/raw.sum(1,keepdim=True), audio, visual
    base, count = reference(va,'val'), votes(va)
    results, states = [], {}
    for mode in MODES:
        trained = [fit(args,mode,seed,bundle_data,stats,val) for seed in SEEDS]
        candidates = []
        for i in range(args.epochs):
            p = np.mean([r[i][0] for r in trained],axis=0)
            for blend in BLENDS:
                prediction = (1-blend)*base+blend*p
                candidates.append(dict(epoch=i+1, blend=blend, metrics=score(prediction,count)))
        winner = max(candidates,key=lambda r:(r['metrics']['correct'],-r['metrics']['ce']))
        i = winner['epoch']-1
        blend = winner['blend']
        pred = (1-blend)*base+blend*np.mean([r[i][0] for r in trained],axis=0)
        path = args.out/f'{mode}.pt'
        bundle(path, dict(states=[r[i][2] for r in trained],dims=[x.shape[1] for x in data],
                          stats=[(a.cpu(),b.cpu()) for a,b in stats]))
        states[mode] = file_hash(path)
        results.append(dict(mode=mode, selected=winner, summary=collect(base,pred,va), candidates=candidates,
                            routing=np.mean([r[i][1] for r in trained],axis=0).tolist()))
        save_predictions(args.out/f'val_{mode}.csv',va,pred)
        print('VALIDATION', mode, winner, flush=True)
    selection = max(results,key=lambda r:(r['selected']['metrics']['correct'],-r['selected']['metrics']['ce']))
    write_json(args.out/'locked.json',dict(selected=selection['mode'], groups=results, states=states,
               baseline=collect(base,base,va), inputs=assets, seeds=SEEDS, epochs=args.epochs))


def test(args, rows, assets):
    lock = read_json(args.out/'locked.json')
    if lock['inputs'] != assets:
        raise ValueError('Assets changed after validation lock.')
    base = reference(rows,'test')
    features = prepare(rows,args.device)
    output = {'reference':collect(base,base,rows)}
    for row in lock['groups']:
        mode = row['mode']
        path = args.out/f'{mode}.pt'
        if file_hash(path) != lock['states'][mode]:
            raise ValueError(f'Checkpoint changed for {mode}.')
        saved = torch.load(path, map_location='cpu', weights_only=True)
        stats = [(a.to(args.device),b.to(args.device)) for a,b in saved['stats']]
        model = Fusion(saved['dims'],mode).to(args.device)
        ensemble = []
        for state in saved['states']:
            model.load_state_dict(state)
            ensemble.append(infer(model,features,stats)[0])
        alpha = row['selected']['blend']
        p = (1-alpha)*base+alpha*np.mean(ensemble,axis=0)
        output[mode] = collect(base,p,rows)
        save_predictions(args.out/f'test_{mode}.csv',rows,p)
        print('TEST',mode,output[mode]['full'],output[mode]['paired']['all'],flush=True)
    write_json(args.out/'test_results.json',dict(selected=lock['selected'],results=output,
               protocol='validation-locked arms on historical CREMA-D test', target_votes='joint audience votes'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('develop','test'))
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--device',type=torch.device,default=torch.device('cuda'))
    parser.add_argument('--epochs',type=int,default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Epoch count must be positive.')
    torch.set_num_threads(2)
    split = read_manifest(MANIFEST)
    paths = (MANIFEST, DEFAULT_TABLE, REFERENCE/'val_marlin_level_0.25.csv',
             S2D/'extractor.json', Path(__file__), Path(__file__).with_name('study_modality_counterfactual.py'))
    assets = {str(p):file_hash(p) for p in paths}
    if args.phase == 'develop':
        args.out.mkdir(parents=True,exist_ok=False)
        develop(args,split,assets)
    else:
        if (args.out/'test_results.json').exists():
            raise FileExistsError(args.out/'test_results.json')
        test(args,split['test'],assets)


if __name__ == '__main__':
    main()
