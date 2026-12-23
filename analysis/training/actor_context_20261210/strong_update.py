"""Matched loss, gradient and optimizer ablations on the strong frozen-feature fusion model."""

import argparse
import copy
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .study_actor_context import BASE_CONFIG, ROOT, SEEDS, load, predict, slice_features, teacher
from .study_actor_dro import BLENDS, REFERENCE
from temporal_alignment_20261210.data import file_hash, load_predictions, read_json, save_predictions, write_json
from temporal_alignment_20261210.evaluate import paired_stats, score


RECIPES = {
    'adamw': ('adamw', 'plain'),
    'radam': ('radam', 'plain'),
    'fixed_minority': ('adamw', 'fixed'),
    'adaptive_minority': ('adamw', 'adaptive'),
    'project_minority': ('adamw', 'project'),
    'scale_minority': ('adamw', 'scale'),
}


def course_loss_module(source):
    spec = importlib.util.spec_from_file_location('course_model_ablation', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fit(data, val, plan, seed, epochs, operators):
    torch.manual_seed(seed)
    y = data[-1]
    anchor = y.argmax(1)
    unique = (y == y.max(1, keepdim=True).values).sum(1) == 1
    q = y / y.sum(1, keepdim=True)
    target = torch.where(unique[:, None], .6*q + .4*F.one_hot(anchor, 6), q)
    optimizer_type, objective = RECIPES[plan]
    name = 'adaptive' if objective in ('adaptive', 'project', 'scale') else 'fixed'
    # Equal total conditional minority weight for the fixed and adaptive loss rows.
    beta = operators.loss_weights(y.cpu().numpy(), target.cpu().numpy(), anchor.cpu().numpy(), name, 1.5, 2.)
    beta = torch.from_numpy(beta).to(y.device)
    # A tied top has no distinguished anchor. Preserve ordinary soft CE on those clips.
    beta = torch.where(unique, beta, 1.)
    if name == 'adaptive':
        disagreement = 1 - target.gather(1, anchor[:, None]).squeeze(1)
        mask = unique & (disagreement > 0)
        if mask.any():
            beta[mask] *= 1.5 * disagreement[mask].sum() / (beta[mask]*disagreement[mask]).sum()
    model = teacher.Model(BASE_CONFIG).to(y.device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    optimizer_cls = torch.optim.AdamW if optimizer_type == 'adamw' else torch.optim.RAdam
    kwargs = {'decoupled_weight_decay': True} if optimizer_type == 'radam' else {}
    optimizer = optimizer_cls(params, lr=5e-4, weight_decay=.05, **kwargs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 35, eta_min=2.5e-5)
    rng = torch.Generator(device=y.device).manual_seed(seed + 2026)
    step, history, p_history = 0, [], []
    val_counts = None if val is None else val[-1].cpu().numpy()
    for epoch in range(1, epochs + 1):
        model.train()
        flags = []
        for ix in torch.randperm(len(y), device=y.device, generator=rng).split(64):
            optimizer.zero_grad(set_to_none=True)
            logits = model(slice_features(data, ix)).float()
            if objective in ('project', 'scale'):
                loss, conflict = operators.backward_minority_gradient(logits, target[ix], anchor[ix], beta[ix],
                                                                      params, match_norm=objective == 'scale')
                flags.append(conflict.detach())
            else:
                kind = 'standard' if objective == 'plain' else name
                loss = operators.training_loss(logits, target[ix], anchor[ix], beta[ix], kind)
                loss.backward()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {plan} loss at epoch {epoch}.')
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            with torch.no_grad():
                decay = min(.99, (1 + step)/(10 + step))
                for a, b in zip(ema.parameters(), model.parameters(), strict=True):
                    a.lerp_(b, 1 - decay)
        scheduler.step()
        row = dict(epoch=epoch, conflict_rate=float(torch.stack(flags).float().mean()) if flags else None)
        if val is not None:
            p = predict(ema, val)
            p_history.append(p)
            row.update(score(p, val_counts))
        history.append(row)
    print('FIT', plan, seed, history[-1], flush=True)
    return ema, p_history, history


def files(source):
    paths = (Path(__file__).resolve(), source, ROOT / 'manifests/crema_d.json',
             ROOT / 'actor_context_20261210/study_actor_context.py', ROOT / 'actor_context_20261210/study_actor_dro.py',
             ROOT / 'av_emotion_accuracy_20261209/mobilevit_actor_cv.py', REFERENCE / 'validation_selected.csv')
    return {str(p): file_hash(p) for p in paths}


def ordering(result):
    return result['metrics']['correct'], -result['metrics']['ce']


def develop(out, recipes, epochs, operators, assets):
    _, x = load('train')
    val_rows, val = load('val')
    count = val[-1].cpu().numpy()
    ref = load_predictions(REFERENCE / 'validation_selected.csv', val_rows)
    all_rows = [dict(recipe='reference', blend=0., metrics=score(ref, count))]
    by_recipe = {}
    for recipe in recipes:
        parts = []
        for seed in SEEDS:
            _, ep_predictions, history = fit(x, val, recipe, seed, epochs, operators)
            write_json(out / f'{recipe}_{seed}_history.json', history)
            parts.append(ep_predictions)
        ensemble = np.mean(parts, axis=0)
        standalone = [score(p, count) for p in ensemble]
        best_accuracy = max(range(epochs), key=lambda i: (standalone[i]['correct'], -standalone[i]['ce']))
        best_ce = min(range(epochs), key=lambda i: standalone[i]['ce'])
        variants = []
        for epoch in sorted({best_accuracy, best_ce}):
            for blend in BLENDS:
                p = (1 - blend) * ref + blend * ensemble[epoch]
                variants.append(dict(recipe=recipe, epoch=epoch + 1, blend=blend, metrics=score(p, count)))
        best = max(variants, key=ordering)
        by_recipe[recipe] = best
        all_rows.extend(variants)
        save_predictions(out / f'validation_{recipe}.csv', val_rows,
                         (1 - best['blend'])*ref + best['blend']*ensemble[best['epoch']-1])
        print('VALIDATION', best, flush=True)
    winner = max(all_rows, key=ordering)
    write_json(out / 'locked.json', dict(winner=winner, recipes=by_recipe, candidates=all_rows, assets=assets,
               seeds=SEEDS, development_epochs=epochs, weight='fixed vs count-adaptive, equal minority mass',
               controls={'project': 'preserve primary gradient to first order; remove conflicting component',
                         'scale': 'same minority norm as projection; preserve original direction'}))
    print('LOCKED', winner, flush=True)


def test(out, operators, assets):
    lock = read_json(out / 'locked.json')
    if lock['assets'] != assets:
        raise ValueError('Source files changed after validation.')
    winner = lock['winner']
    controls = {k: v for k, v in lock['recipes'].items() if k in ('adamw', 'radam', winner['recipe'])}
    checkpoints = {}
    if controls:
        _, x = load('train')
        _, v = load('val')
        data = [torch.cat((a,b),0) for a,b in zip(x,v,strict=True)]
        del x, v
        for recipe, row in controls.items():
            checkpoints[recipe] = []
            for seed in lock['seeds']:
                model, _, _ = fit(data, None, recipe, seed, row['epoch'], operators)
                path = out / f'{recipe}_{seed}.pt'
                torch.save(model.state_dict(), path)
                checkpoints[recipe].append(path)
        del data
        torch.cuda.empty_cache()
    rows, test_data = load('test')
    counts = test_data[-1].cpu().numpy()
    ref_file = REFERENCE / 'test_selected.csv'
    ref = load_predictions(ref_file, rows)
    results = {'reference': ref}
    for recipe, option in controls.items():
        parts = []
        model = teacher.Model(BASE_CONFIG).cuda()
        for path in checkpoints[recipe]:
            model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            parts.append(predict(model, test_data))
        p = (1 - option['blend'])*ref + option['blend']*np.mean(parts,0)
        results[recipe] = p
        save_predictions(out / f'test_{recipe}.csv', rows, p)
    p = results[winner['recipe']]
    save_predictions(out / 'test_locked.csv', rows, p)
    metrics = score(p, counts)
    write_json(out / 'test_results.json', dict(metrics=metrics, controls={k:score(v,counts) for k,v in results.items()},
               locked=winner, reference_sha256=file_hash(ref_file), test_split='historical exploratory',
               paired=paired_stats(ref,p,counts,[r['group_id'] for r in rows])))
    print('TEST', metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('develop','test'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--course-model', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=9)
    parser.add_argument('--recipes', choices=RECIPES, nargs='+', default=list(RECIPES))
    args = parser.parse_args()
    if args.epochs < 1 or len(args.recipes) != len(set(args.recipes)):
        parser.error('Use positive epochs and distinct recipes.')
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / args.course_model
    operators = course_loss_module(source)
    assets = files(source)
    if args.phase == 'develop':
        if (out/'locked.json').exists():
            raise FileExistsError('Development is already locked.')
        develop(out,args.recipes,args.epochs,operators,assets)
    elif not (out/'test_results.json').exists():
        test(out,operators,assets)


if __name__ == '__main__':
    main()
