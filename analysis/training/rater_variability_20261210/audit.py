"""Reconstruct CREMA-D AV vote counts and measure split-half agreement on development actors."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from itertools import product
import json
from math import comb, isfinite, prod
from pathlib import Path


CODES = ('A', 'D', 'F', 'H', 'N', 'S')
CLASSES = ('angry', 'disgust', 'fear', 'happy', 'neutral', 'sad')
SPLITS = ('train', 'val')
MARGIN_GROUPS = ('tie', 'one_vote', 'two_votes', 'three_or_more_votes')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        yield from csv.DictReader(handle)


def sha256(path):
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def key(row):
    return int(row['sessionNums']) * 1000 + int(row['queryType']) * 100 + int(row['questNum'])


def delay_milliseconds(value):
    try:
        return float(value)
    except ValueError:
        return float('nan')


def development_rows(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    if tuple(manifest['classes']) != CLASSES:
        raise ValueError('Unexpected manifest class order.')
    dev = {split: {} for split in SPLITS}
    dev_actors = {split: set() for split in SPLITS}
    for row in manifest['samples']:
        split = row['split']
        if split not in dev:
            continue
        clip = row['clip_id']
        if clip in dev[split]:
            raise ValueError(f'Duplicate development clip {clip}.')
        dev[split][clip] = tuple(row['votes'])
        dev_actors[split].add(row['group_id'])
    if not all(dev.values()) or dev_actors['train'] & dev_actors['val']:
        raise ValueError('Expected nonempty, actor-disjoint train and validation splits.')
    return dev, dev_actors


def reconstructed_votes(responses, emotion_responses, clips):
    # The official processFinishedResponses.R filters by this session/question key.
    distracted = set()
    unknown_delays = 0
    for row in rows(emotion_responses):
        if row['queryType'] != '3' or row['clipName'] not in clips:
            continue
        delay = delay_milliseconds(row['ttr'])
        if not isfinite(delay):
            unknown_delays += 1
        elif delay > 10000:
            distracted.add(key(row))

    counts = defaultdict(Counter)
    participant_keys = defaultdict(set)
    duplicate_responses = 0
    filtered = 0
    for row in rows(responses):
        clip = row['clipName']
        if row['queryType'] != '3' or clip not in clips:
            continue
        if key(row) in distracted:
            filtered += 1
            continue
        code = row['respEmo']
        if code not in CODES:
            raise ValueError('Unexpected development response category.')
        participant = row['localid']
        if participant in participant_keys[clip]:
            duplicate_responses += 1
        participant_keys[clip].add(participant)
        counts[clip][code] += 1
    if duplicate_responses:
        raise ValueError(f'{duplicate_responses} duplicate participant–clip responses after filtering.')
    counts = {clip: tuple(counts[clip][code] for code in CODES) for clip in clips}
    return counts, {'filtered_development_responses': filtered,
                    'unknown_development_first_click_delays': unknown_delays,
                    'duplicate_development_participant_clip_responses': duplicate_responses}


def official_votes(path, clips):
    result = {}
    for row in rows(path):
        clip = row['fileName']
        if clip not in clips or int(row['']) // 100000 != 3:
            continue
        if clip in result:
            raise ValueError(f'Duplicate official audio-visual row for {clip}.')
        result[clip] = tuple(int(row[code]) for code in CODES)
        if sum(result[clip]) != int(row['numResponses']):
            raise ValueError(f'Official tabulated total disagrees for {clip}.')
    return result


def unique_winner(counts):
    top = max(counts)
    return counts.index(top) if top > 0 and counts.count(top) == 1 else None


def margin_group(counts):
    largest, second = sorted(counts, reverse=True)[:2]
    return min(3, largest - second)


@lru_cache(maxsize=None)
def half_groups(counts):
    """Exact probability of unique majorities in both complementary groups, and agreement."""
    n = sum(counts)
    cut = n // 2
    by_first_margin = [[0, 0, 0] for _ in MARGIN_GROUPS]
    if not cut:
        return (0.0, 0.0, 0.0), by_first_margin
    weights = [[comb(n_labels, j) for j in range(n_labels + 1)] for n_labels in counts]
    denominator = comb(n, cut)
    unique_both, same, accounted = 0, 0, 0
    for left in product(*(range(min(cut, c) + 1) for c in counts)):
        if sum(left) != cut:
            continue
        weight = prod(w[j] for w, j in zip(weights, left))
        accounted += weight
        right = tuple(c - l for c, l in zip(counts, left))
        choice_left, choice_right = unique_winner(left), unique_winner(right)
        group = by_first_margin[margin_group(left)]
        group[0] += weight
        if choice_left is not None and choice_right is not None:
            unique_both += weight
            same += weight * (choice_left == choice_right)
            group[1] += weight
            group[2] += weight * (choice_left == choice_right)
    if accounted != denominator:
        raise ArithmeticError('Complementary-group combinatorial weights do not sum to one.')
    return (1.0, unique_both / denominator, same / denominator), [
        tuple(value / denominator for value in group) for group in by_first_margin
    ]


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def report(counts):
    groups = defaultdict(list)
    conf = [[0] * len(CODES) for _ in CODES]
    first_half = [[0.0, 0.0, 0.0] for _ in MARGIN_GROUPS]
    for c in counts:
        overall, first_group = half_groups(c)
        groups['all'].append(overall)
        groups[MARGIN_GROUPS[margin_group(c)]].append(overall)
        for aggregate, clip in zip(first_half, first_group):
            for index, value in enumerate(clip):
                aggregate[index] += value
        for i, row in enumerate(conf):
            for j in range(len(row)):
                row[j] += c[i] * (c[j] - (i == j))

    half = {}
    for name in ('all', *MARGIN_GROUPS):
        group = groups[name]
        usable, both, agree = map(sum, zip(*group)) if group else (0, 0, 0)
        half[name] = {'clips': len(group), 'clips_with_two_or_more_votes': int(usable),
                      'probability_both_halves_unique': divide(both, usable),
                      'agreement_given_both_unique': divide(agree, both),
                      'probability_same_unique_winner': divide(agree, usable)}
    total_pairs = sum(map(sum, conf))
    first_half_report = {
        name: {'expected_clips': included, 'probability_both_halves_unique': divide(both, included),
               'agreement_given_both_unique': divide(agree, both),
               'probability_same_unique_winner': divide(agree, included)}
        for name, (included, both, agree) in zip(MARGIN_GROUPS, first_half)
    }
    return {'clips': len(counts), 'retained_votes': sum(map(sum, counts)), 'split_half': half,
            'grouped_by_first_half_margin': first_half_report,
            'pooled_ordered_pairs': total_pairs,
            'pooled_pair_agreement': divide(sum(row[i] for i, row in enumerate(conf)), total_pairs),
            'pair_confusion_counts': conf,
            'pair_confusion_row_probabilities': [[divide(value, sum(row)) for value in row] for row in conf]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--responses', type=Path, required=True)
    parser.add_argument('--emotion-responses', type=Path, required=True)
    parser.add_argument('--vote-table', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    dev, actors = development_rows(args.manifest)
    clips = set().union(*(set(x) for x in dev.values()))
    reconstructed, audit = reconstructed_votes(args.responses, args.emotion_responses, clips)
    official = official_votes(args.vote_table, clips)
    splits = {}
    for split in SPLITS:
        expected = dev[split]
        official_mismatches = sum(official.get(clip) != p for clip, p in expected.items())
        raw_mismatches = sum(reconstructed[clip] != p for clip, p in expected.items())
        if official_mismatches or raw_mismatches:
            raise ValueError(f'{split} vote reconstruction failed: {official_mismatches} official and '
                             f'{raw_mismatches} individual-response mismatches in {len(expected)} clips.')
        splits[split] = {'actor_count': len(actors[split]), 'official_mismatches': official_mismatches,
                         'individual_response_mismatches': raw_mismatches, 'metrics': report(list(expected.values()))}
    files = ('manifest', 'responses', 'emotion_responses', 'vote_table')
    result = {'classes': CLASSES, 'modality': 'audio-visual', 'audit': audit, 'splits': splits,
              'sources_sha256': {name: sha256(getattr(args, name)) for name in files},
              'split_half_protocol': 'Uniform split of observed distinct raters within each clip into '
              'floor(n/2) and ceil(n/2) complementary groups. Exact hypergeometric enumeration. '
              'Each clip contributes equally before conditioning on both group winners being unique. '
              'The split_half margins use the complete observed votes. The grouped_by_first_half_margin '
              'uses only the floor(n/2) group to define the margin. These descriptive numbers do not '
              'estimate a Bayes ceiling or independent new full-size panel accuracy.',
              'pooled_confusion_protocol': 'Each ordered pair of distinct AV raters of the same clip '
              'contributes one count to [first label, second label]. Rows normalized by pair count.'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({split: splits[split]['metrics']['split_half'] for split in SPLITS}, indent=2))


if __name__ == '__main__':
    main()
