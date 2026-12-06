#!/usr/bin/env python3
"""Rebuild JIGSAWS fold CSVs from prepared per-video pickle files.

Use this after correcting split definitions; it does not decode videos or
recompute DINOv3 features.
"""

import argparse
import csv
import os
from pathlib import Path


TASKS = {
    'Needle_Passing': ('NP', 28),
    'Suturing': ('SU', 39),
}


def write_splits(task_out, video_ids):
    for protocol in ('LOSO3', 'LOUO'):
        if protocol == 'LOSO3':
            folds = [(str(i), f'{i}out') for i in range(1, 6)]
        else:
            # IDs end in _<user><trial>, e.g. Needle_Passing_B001.
            subjects = sorted({video_id.rsplit('_', 1)[1][0] for video_id in video_ids})
            folds = [(subject, f'{index}out') for index, subject in enumerate(subjects, 1)]

        for fold_id, fold_name in folds:
            if protocol == 'LOSO3':
                held_out = {video_id for video_id in video_ids
                            if int(video_id.rsplit('_', 1)[1][-3:]) == int(fold_id)}
            else:
                held_out = {video_id for video_id in video_ids
                            if video_id.rsplit('_', 1)[1][0] == fold_id}
            train_ids = sorted(set(video_ids) - held_out)
            test_ids = sorted(held_out)
            if not train_ids or not test_ids or set(train_ids) & set(test_ids):
                raise ValueError(f'Invalid {protocol}/{fold_name} split for {task_out}')

            fold_dir = os.path.join(task_out, protocol, fold_name)
            os.makedirs(fold_dir, exist_ok=True)
            for filename, ids in (('train.csv', train_ids), ('test.csv', test_ids)):
                with open(os.path.join(fold_dir, filename), 'w', newline='', encoding='utf-8') as f:
                    csv.writer(f).writerows([[video_id + '.csv'] for video_id in ids])
            print(f'{task_out}: {protocol}/{fold_name} train={len(train_ids)} test={len(test_ids)}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl-dir', default='data/JIGSAWS/pkl_files')
    parser.add_argument('--output-root', default='data/JIGSAWS')
    args = parser.parse_args()

    pkl_dir = Path(args.pkl_dir)
    if not pkl_dir.is_dir():
        raise FileNotFoundError(f'Pickle directory not found: {pkl_dir}')
    available_ids = {path.stem for path in pkl_dir.glob('*.pkl')}
    for task, (task_short, expected_count) in TASKS.items():
        video_ids = sorted(video_id for video_id in available_ids
                           if video_id.startswith(task + '_'))
        if len(video_ids) != expected_count:
            raise ValueError(f'{task}: expected {expected_count} pickles, found {len(video_ids)}')
        write_splits(os.path.join(args.output_root, task_short), video_ids)

    print(f'Rebuilt JIGSAWS fold CSVs under {args.output_root} using existing pickles.')


if __name__ == '__main__':
    main()
