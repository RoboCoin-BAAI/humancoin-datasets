"""Apply audited MANUS v12 repairs. Keep originals and publish per session."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'third_party/model_repair_release'), str(ROOT)]
import repair as r
import recording as rec
from humancoin_datasets.lerobot_stereo_rectification.L1.compute import publish_files
from humancoin_datasets.lerobot_hand_pose.L3.world_points import convert

BAD = 'batch_0000015/L3-001-2026-12-01-15-16-04/data/chunk-000/episode_000000'
SK = rec.SKELETON_FILE
COLS = rec.SKELETON_COLUMNS
STATS = 'meta/episodes_stats.jsonl'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backup(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            shutil.copyfile(src, Path(tmp)/'copy')
            (Path(tmp)/'copy').rename(dst)
    if digest(src) != digest(dst):
        raise ValueError(f'Backup mismatch: {src}')


def swap(table):
    try:
        rec.read_skeleton(table)
    except ValueError as exc:
        if '左右手块疑似互换' not in str(exc):
            raise
    else:
        raise ValueError('Original no longer triggers hand-order check')
    mapping = dict(zip(COLS, COLS[150:] + COLS[:150]))
    swapped = pa.Table.from_arrays([table[mapping.get(k,k)] for k in table.column_names],
                                   schema=table.schema)
    rec.read_skeleton(swapped)
    return swapped


def process(d, key, reverse, model, cfg, dev):
    rel = Path(key)
    session = rel.parents[2]
    ep = rel.relative_to(session)
    raw = d/'raw'/session
    if raw.resolve() != raw or len(list(raw.glob('data/chunk-*/episode_*'))) != 1:
        raise ValueError('Expected a single episode in a regular session')
    src = raw/ep
    orig = d/'skeleton_original'/session
    out = d/'repaired_v12'/rel
    done = orig/'fix_lr.json'
    if done.exists():
        if digest(src/SK) != json.loads(done.read_text())['sha256']:
            raise ValueError('Published skeleton changed')
        return
    backup(src/SK, orig/ep/SK)
    backup(raw/STATS, orig/STATS)
    table = pq.read_table(src/SK)
    if reverse:
        table = swap(table)
        fixed = d/'fixed_lr'/rel
        fixed.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, fixed/SK)
        if (src/rec.MARKER_FILE).exists():
            shutil.copyfile(src/rec.MARKER_FILE, fixed/rec.MARKER_FILE)
        if not out.exists():
            r.repair_episode(fixed, out, model, cfg, dev)
    repaired = pq.read_table(out/SK)
    if not repaired.schema.equals(table.schema) or len(table) != len(repaired):
        raise ValueError('Schema or length mismatch')
    ts, before = rec.read_skeleton(table)
    _, after = rec.read_skeleton(repaired)
    for name in set(table.column_names)-set(COLS):
        if not table[name].equals(repaired[name]):
            raise ValueError(name)
    with np.load(out/r.DETECTION_FILE) as det:
        grid, _, rows = rec.zero_order_grid(ts)
        if not np.array_equal(grid, det['timestamps']):
            raise ValueError('Time grid mismatch')
        mask = det['node_mask'][rows]
        if mask[:,:,0].any() or not np.array_equal(before[~mask], after[~mask], equal_nan=True):
            raise ValueError('Unexpected changes outside repair mask')
    records = [json.loads(line) for line in (raw/STATS).read_text().splitlines() if line.strip()]
    record, = records
    values = after.reshape(len(ts),300).astype(float)
    stats = record['stats']['observation.hand_skeleton']
    for name in ('min','max','mean','std'):
        result = getattr(np,'nan'+name)(values,axis=0)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite stats')
        stats[name] = result.tolist()
    stats['count'] = [len(ts)]
    points = list(src.glob('observation.hand_*_points.parquet'))
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        stage = Path(tmp)/'stage'
        (stage/ep).mkdir(parents=True)
        (stage/'meta').mkdir()
        (stage/STATS).write_text(json.dumps(record,ensure_ascii=False)+chr(10))
        backup(out/SK, stage/ep/SK)
        if points:
            backup(raw/'meta/info.json', orig/'meta/info.json')
            for p in points:
                backup(p, orig/ep/p.name)
            shutil.copyfile(raw/'meta/info.json',stage/'meta/info.json')
            trackers = list(src.glob('observation.*_wrist_pose.parquet'))
            for p in trackers:
                shutil.copyfile(p,stage/ep/p.name)
            convert(stage,overwrite=True)
            for p in trackers:
                (stage/ep/p.name).unlink()
        sha = digest(stage/ep/SK)
        publish_files(stage,raw)
        if digest(src/SK) != sha:
            raise ValueError('Publish mismatch')
        done.write_text(json.dumps(dict(swapped=reverse,sha256=sha,points=bool(points))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--remove-marker-session',action='store_true')
    args = parser.parse_args()
    d = args.root.resolve()
    audit = json.loads((d/'repaired_v12/audit.json').read_text())
    if not audit['finished'] or '81/82' not in audit['failed'][BAD]:
        raise ValueError('Unexpected audit')
    rev = [k for k,v in audit['failed'].items() if '左右手块疑似互换' in v]
    jobs = rev + audit['verified']
    if len(set(jobs)) != len(jobs) or len(rev)+1 != len(audit['failed']):
        raise ValueError('Unexpected failures')
    for key in jobs+[BAD]:
        path = d/'raw'/key
        if path.resolve()!=path or not path.is_relative_to(d/'raw') or len(Path(key).parts)!=5:
            raise ValueError(key)
    print('SWAP',len(rev),'TOTAL',len(jobs))
    if not args.apply:
        return
    lock = (d/'repaired_v12/.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.remove_marker_session:
        session = Path(BAD).parents[2]
        src = d/'raw'/session
        dst = d/'marker_rejected'/session
        if src.exists():
            if list(src.glob('data/chunk-*/episode_*')) != [d/'raw'/BAD] or dst.exists():
                raise ValueError('Unexpected marker session')
            dst.parent.mkdir(parents=True,exist_ok=True)
            src.rename(dst)
            print('REMOVED_FROM_RAW',session)
    dev = r.torch.device('cuda:0')
    cfg = json.loads((r.ROOT/'config/model.json').read_text())
    model = r.load_model(r.ROOT/'checkpoints/v12_epoch105.pt',cfg,dev)
    errors = []
    for i,key in enumerate(jobs,1):
        try:
            process(d,key,i<=len(rev),model,cfg,dev)
            print('OK',i,key)
        except Exception:
            traceback.print_exc()
            errors.append(key)
            print('ERROR',key)
            if i==3 and len(errors)==3:
                raise
    print('DONE',len(jobs)-len(errors),errors)
    return int(bool(errors))


if __name__ == '__main__':
    sys.exit(main())
