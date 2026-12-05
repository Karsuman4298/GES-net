#!/usr/bin/env python3
"""Verify and extract selected official JIGSAWS task archives."""

import argparse
import os
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archives-dir', default='JIGSAWS')
    parser.add_argument('--output-root', default='data/raw/JIGSAWS')
    parser.add_argument('--tasks', nargs='+', default=['Needle_Passing', 'Suturing'],
                        choices=['Needle_Passing', 'Suturing', 'Knot_Tying', 'Experimental_setup'])
    args = parser.parse_args()
    os.makedirs(args.output_root, exist_ok=True)
    for task in args.tasks:
        archive_path = os.path.join(args.archives_dir, task + '.zip')
        if not os.path.isfile(archive_path):
            raise FileNotFoundError(archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            bad = archive.testzip()
            if bad:
                raise RuntimeError(f'{task}.zip CRC failure at {bad}')
            archive.extractall(args.output_root)
        print(f'Verified and extracted {task}.zip')
    print(f'Raw JIGSAWS files are under {args.output_root}')


if __name__ == '__main__':
    main()
