#!/usr/bin/env python3
"""Extract and arrange the downloaded RARP-skill package for GES-Net."""

import argparse
import csv
import os
import shutil
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', required=True, help='Path to the downloaded RARP-skill.zip')
    parser.add_argument('--output-root', default='data/RARP')
    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f'Archive CRC failure at {bad}')
        archive.extractall(args.output_root)

    extracted = os.path.join(args.output_root, 'RARP-skill')
    if not os.path.isdir(extracted):
        raise FileNotFoundError('Expected RARP-skill/ at the archive root')
    src_pkls = os.path.join(extracted, 'pkl_files')
    dst_pkls = os.path.join(args.output_root, 'pkl_files')
    if os.path.isdir(src_pkls):
        if os.path.exists(dst_pkls):
            shutil.rmtree(dst_pkls)
        shutil.move(src_pkls, dst_pkls)
    if not os.path.isdir(dst_pkls):
        raise FileNotFoundError('RARP pickle directory not found after extraction')

    folds_root = os.path.join(args.output_root, '4fold')
    os.makedirs(folds_root, exist_ok=True)
    held_out = []
    for fold in ('F1', 'F2', 'F3', 'F4'):
        src_fold = os.path.join(extracted, fold)
        dst_fold = os.path.join(folds_root, fold)
        os.makedirs(dst_fold, exist_ok=True)
        split_ids = {}
        for split in ('train', 'test'):
            src_csv = os.path.join(src_fold, f'{split}.csv')
            with open(src_csv, newline='', encoding='utf-8') as f:
                ids = [r[0].strip() for r in csv.reader(f) if r]
            if len(ids) != len(set(ids)):
                raise ValueError(f'{fold}: duplicate IDs in {split}.csv')
            split_ids[split] = set(ids)
            shutil.copy2(src_csv, os.path.join(dst_fold, f'{split}.csv'))
        if split_ids['train'] & split_ids['test']:
            raise ValueError(f'{fold}: train/test overlap')
        held_out.extend(split_ids['test'])
        print(f"{fold}: train={len(split_ids['train'])} test={len(split_ids['test'])}")

    pkl_ids = {os.path.splitext(n)[0] + '.csv' for n in os.listdir(dst_pkls) if n.endswith('.pkl')}
    if len(pkl_ids) != 33:
        raise ValueError(f'Expected 33 RARP pickle files, found {len(pkl_ids)}')
    if set(held_out) != pkl_ids or len(held_out) != len(set(held_out)):
        raise ValueError('RARP test folds must cover each of the 33 videos exactly once')
    print(f'Prepared RARP data under {args.output_root}')


if __name__ == '__main__':
    main()
