#!/usr/bin/env python3
"""Prepare full-video JIGSAWS pickles and paper-protocol folds.

Inputs are the extracted official JIGSAWS task ZIPs and the separate
consensus executional-error annotations. This script uses capture1 at 5 Hz,
DINOv3 ViT-B/16 CLS features, the official gesture transcripts, and each
trial's GRS score. Raw videos remain outside the Git repository.
"""

import argparse
import csv
import os
import pickle
import re
from collections import defaultdict

import cv2
import numpy as np
import torch


TASKS = {'Suturing': 39, 'Needle_Passing': 28}
VIDEO_RE = re.compile(r'^(Suturing|Needle_Passing)_([A-I])(\d{3})_(\d+)_(\d+)\.avi$')


def read_meta(path):
    rows = {}
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            fields = line.split()
            if len(fields) < 3:
                continue
            try:
                rows[fields[0]] = float(fields[2])
            except ValueError:
                continue
    return rows


def read_transcript(path, frame_count):
    labels = np.full(frame_count, -100, dtype=np.int64)
    with open(path, encoding='utf-8', errors='replace') as f:
        for line_num, line in enumerate(f, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 3:
                raise ValueError(f'{path}:{line_num}: expected start end gesture')
            start, end = int(fields[0]), int(fields[1])
            gesture_match = re.fullmatch(r'G(\d+)', fields[2])
            if not gesture_match:
                raise ValueError(f'{path}:{line_num}: invalid gesture {fields[2]}')
            gesture = int(gesture_match.group(1)) - 1
            if not 0 <= gesture < 15 or start < 1 or end < start or end > frame_count:
                raise ValueError(f'{path}:{line_num}: invalid gesture/frame interval')
            region = labels[start - 1:end]
            if np.any((region != -100) & (region != gesture)):
                raise ValueError(f'{path}:{line_num}: overlapping transcript labels')
            region[:] = gesture
    return labels


def read_error_segments(error_root):
    """Return video_id -> [(start_1based, end_inclusive, label), ...]."""
    if os.path.isdir(os.path.join(error_root, 'Error_Labels')):
        error_root = os.path.join(error_root, 'Error_Labels')
    if not os.path.isdir(error_root):
        raise FileNotFoundError(f'Error label directory not found: {error_root}')
    segments = defaultdict(list)
    for base, _, files in os.walk(error_root):
        if 'Consensus_error_labels_' not in os.path.basename(base):
            continue
        for filename in files:
            if not filename.lower().endswith('.csv'):
                continue
            path = os.path.join(base, filename)
            with open(path, newline='', encoding='utf-8-sig') as f:
                for row in csv.DictReader(f):
                    # The UVA consensus CSVs call this column `files` (some
                    # exports use `name` or `filename`). Normalize headers so
                    # their optional index/BOM does not hide the video name.
                    normalized = {
                        str(key).strip().lstrip('\ufeff').lower(): (value or '').strip()
                        for key, value in row.items() if key is not None
                    }
                    name = next(
                        (normalized[key] for key in ('name', 'files', 'file', 'filename')
                         if normalized.get(key)),
                        '',
                    )
                    match = VIDEO_RE.fullmatch(os.path.basename(name))
                    if not match:
                        continue
                    task, user, trial, start, end = match.groups()
                    video_id = f'{task}_{user}{trial}'
                    label_value = normalized.get('label_err1_nor0')
                    if label_value == '':
                        raise ValueError(f'{path}: missing label_err1_nor0 value')
                    label = int(label_value)
                    if label not in (0, 1):
                        raise ValueError(f'{path}: invalid binary error label {label}')
                    segments[video_id].append((int(start), int(end), label))
    if not segments:
        raise ValueError(f'No consensus error rows found in {error_root}')
    return segments


def load_dinov3(repo, weights, device):
    model = torch.hub.load(
        repo_or_dir=repo,
        model='dinov3_vitb16',
        source='local',
        weights=weights,
    )
    model.eval().to(device)
    return model


def run_dino_batch(model, images, device):
    with torch.inference_mode():
        output = model.forward_features(torch.stack(images).to(device))
    if not isinstance(output, dict) or 'x_norm_clstoken' not in output:
        raise RuntimeError('DINOv3 forward_features did not return x_norm_clstoken')
    return output['x_norm_clstoken'].float().cpu().numpy()


def extract_video(video_path, model, device, batch_size, sample_hz):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Unable to open video: {video_path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frame_count <= 0:
        cap.release()
        raise RuntimeError(f'Invalid FPS/frame count for {video_path}: {fps}/{frame_count}')
    stride = max(1, int(round(fps / sample_hz)))
    sample_indices = list(range(0, frame_count, stride))
    sample_set = set(sample_indices)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]
    chunks, batch = [], []
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index in sample_set:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
            image = rgb.astype(np.float32) / 255.0
            image = (image - mean) / std
            batch.append(torch.from_numpy(image.transpose(2, 0, 1)))
            if len(batch) >= batch_size:
                chunks.append(run_dino_batch(model, batch, device))
                batch = []
        frame_index += 1
    cap.release()
    if batch:
        chunks.append(run_dino_batch(model, batch, device))
    if frame_index != frame_count:
        raise RuntimeError(f'{video_path}: decoded {frame_index} frames, metadata says {frame_count}')
    features = np.concatenate(chunks, axis=0).astype(np.float32)
    return sample_indices, features, frame_count, fps


def write_folds(task_out, video_ids):
    for protocol in ('LOSO3', 'LOUO'):
        if protocol == 'LOSO3':
            fold_ids = [str(i) for i in range(1, 6)]
        else:
            # Split from the final ID component: Needle_Passing itself contains
            # an underscore, so split('_')[1] is "Passing", not the subject.
            fold_ids = sorted({video_id.rsplit('_', 1)[1][0] for video_id in video_ids})
        for fold_id in fold_ids:
            if protocol == 'LOSO3':
                held_out = {v for v in video_ids if int(v[-3:]) == int(fold_id)}
                fold_name = f'{fold_id}out'
            else:
                held_out = {v for v in video_ids if v.rsplit('_', 1)[1][0] == fold_id}
                fold_name = f'{fold_ids.index(fold_id) + 1}out'
            if not held_out:
                raise ValueError(f'Empty {protocol} fold {fold_id} under {task_out}')
            train_ids = sorted(set(video_ids) - held_out)
            test_ids = sorted(held_out)
            fold_dir = os.path.join(task_out, protocol, fold_name)
            os.makedirs(fold_dir, exist_ok=True)
            for filename, ids in (('train.csv', train_ids), ('test.csv', test_ids)):
                with open(os.path.join(fold_dir, filename), 'w', newline='', encoding='utf-8') as f:
                    csv.writer(f).writerows([[video_id + '.csv'] for video_id in ids])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-root', required=True, help='Extracted JIGSAWS root containing Suturing/ and Needle_Passing/')
    parser.add_argument('--error-root', required=True, help='Error_Labels from UVA-DSA/ExecProc_Error_Analysis')
    parser.add_argument('--output-root', default='data/JIGSAWS')
    parser.add_argument('--dinov3-repo', required=True, help='Local clone of facebookresearch/dinov3')
    parser.add_argument('--dinov3-weights', required=True, help='Authorized DINOv3 ViT-B/16 checkpoint path')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--sample-hz', type=float, default=5.0)
    parser.add_argument('--view', choices=['capture1', 'capture2'], default='capture1')
    args = parser.parse_args()

    if args.sample_hz <= 0 or args.batch_size <= 0:
        raise ValueError('sample-hz and batch-size must be positive')
    model = load_dinov3(args.dinov3_repo, args.dinov3_weights, args.device)
    error_segments = read_error_segments(args.error_root)
    pkl_dir = os.path.join(args.output_root, 'pkl_files')
    os.makedirs(pkl_dir, exist_ok=True)

    for task, expected_count in TASKS.items():
        task_root = os.path.join(args.raw_root, task, task)
        video_dir = os.path.join(task_root, 'video')
        transcript_dir = os.path.join(task_root, 'transcriptions')
        scores = read_meta(os.path.join(task_root, f'meta_file_{task}.txt'))
        video_ids = sorted(scores)
        if len(video_ids) != expected_count:
            raise ValueError(f'{task}: expected {expected_count} scored trials, found {len(video_ids)}')

        for video_id in video_ids:
            video_path = os.path.join(video_dir, f'{video_id}_{args.view}.avi')
            transcript_path = os.path.join(transcript_dir, f'{video_id}.txt')
            if not os.path.isfile(video_path) or not os.path.isfile(transcript_path):
                raise FileNotFoundError(f'Missing video/transcript for {video_id}')
            if video_id not in error_segments:
                raise ValueError(f'No consensus error annotations found for {video_id}')
            sample_frames, features, n_frames, fps = extract_video(
                video_path, model, args.device, args.batch_size, args.sample_hz
            )
            gesture_full = read_transcript(transcript_path, n_frames)
            error_full = np.zeros(n_frames, dtype=np.int64)
            for start, end, label in error_segments.get(video_id, []):
                if start < 1 or end < start or end > n_frames:
                    raise ValueError(f'{video_id}: invalid error interval {start}-{end}')
                if label == 1:
                    error_full[start - 1:end] = 1
            gesture_sampled = gesture_full[sample_frames]
            error_sampled = error_full[sample_frames]
            if len(features) != len(gesture_sampled) or len(features) != len(error_sampled):
                raise RuntimeError(f'Feature/label length mismatch for {video_id}')
            if not np.isfinite(features).all():
                raise RuntimeError(f'Non-finite DINO feature in {video_id}')
            record = {
                'dino_v3_b224_feature': features,
                'gesture_GT': gesture_sampled.astype(np.int64),
                'error_GT': error_sampled.astype(np.int64),
                'GRS_GT': np.asarray([scores[video_id]], dtype=np.float32),
                'sampled_frame_indices': np.asarray(sample_frames, dtype=np.int32),
                'source_fps': np.float32(fps),
            }
            with open(os.path.join(pkl_dir, video_id + '.pkl'), 'wb') as f:
                pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL)
            valid_gestures = sorted(set(gesture_sampled[gesture_sampled >= 0].tolist()))
            print(f'{video_id}: {len(features)} samples, GRS={scores[video_id]:g}, '
                  f'gesture IDs={valid_gestures}, error samples={int(error_sampled.sum())}')
        write_folds(os.path.join(args.output_root, 'NP' if task == 'Needle_Passing' else 'SU'), video_ids)

    print(f'Prepared JIGSAWS pickles and splits under {args.output_root}')


if __name__ == '__main__':
    main()
