"""Evaluate validation-locked fixed and gradient controls using the original ablation runner."""

import argparse
import os
from pathlib import Path

import torch

from . import strong_update as study
from temporal_alignment_20261210.data import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--course-model', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = study.ROOT / args.course_model
    original = study.ROOT / args.original
    out = study.ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'test_results.json').exists():
        print('Test already scored.', flush=True)
        return
    protocol = read_json(original / 'locked.json')
    prior = read_json(original / 'test_results.json')
    if protocol['assets'] != study.files(source):
        raise ValueError('Original ablation sources changed.')
    modes = ('fixed_minority', 'project_minority', 'scale_minority')
    data = None
    predictions = {}
    operators = study.course_loss_module(source)
    for mode in modes:
        recipe = protocol['recipes'][mode]
        for seed in protocol['seeds']:
            path = out / f'{mode}_{seed}.pt'
            provenance = dict(mode=mode, epoch=recipe['epoch'], seed=seed, assets=protocol['assets'])
            if path.exists():
                if torch.load(path, map_location='cpu', weights_only=True)['provenance'] != provenance:
                    raise ValueError(f'Checkpoint configuration changed: {path}.')
                continue
            if data is None:
                _, x = study.load('train')
                _, v = study.load('val')
                data = [torch.cat((a, b), 0) for a, b in zip(x, v, strict=True)]
                del x, v
            model, _, _ = study.fit(data, None, mode, seed, recipe['epoch'], operators)
            temp = path.with_suffix(f'.{os.getpid()}.tmp')
            torch.save(dict(provenance=provenance, model=model.state_dict()), temp)
            temp.replace(path)
            del model
    del data
    torch.cuda.empty_cache()
    test_rows, test = study.load('test')
    labels = test[-1].cpu().numpy()
    reference = study.load_predictions(study.REFERENCE / 'test_selected.csv', test_rows)
    model = study.teacher.Model(study.BASE_CONFIG).cuda()
    for mode in modes:
        recipe = protocol['recipes'][mode]
        parts = []
        for seed in protocol['seeds']:
            path = out / f'{mode}_{seed}.pt'
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
            parts.append(study.predict(model, test))
        p = (1 - recipe['blend'])*reference + recipe['blend']*sum(parts)/len(parts)
        study.save_predictions(out / f'test_{mode}.csv', test_rows, p)
        predictions[mode] = study.score(p, labels)
        print('TEST', mode, predictions[mode], flush=True)
    write_json(out / 'test_results.json', dict(controls={**prior['controls'], **predictions},
               primary=prior['metrics'], recipes=protocol['recipes'],
               lock_sha256=study.file_hash(original / 'locked.json'),
               split='historical exploratory; every ablation independently locked on validation'))


if __name__ == '__main__':
    main()
