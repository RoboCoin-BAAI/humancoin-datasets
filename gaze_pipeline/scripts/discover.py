"""扫描目录,配对左右目视频,写出 manifest.jsonl。

用法:
    python scripts/discover.py <root> [-o manifest.jsonl]
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

VIDEO_EXT = {'.mp4', '.mkv', '.avi', '.mov'}
SKIP_SUFFIX = ('_pred.mp4', '_pred.mkv', '_vis.mp4')

# 左右标识模式: 按特异性从高到低,先匹配更长的形式
EYE_PATTERNS = [
    (re.compile(r'^(?P<p>.*?)head_(?P<eye>left|right)(?P<s>_outer\d+)?$'), 'head'),
    (re.compile(r'^(?P<p>.*?)(?P<eye>left|right)_outer(?P<n>\d+)$'), 'outer'),
    (re.compile(r'^(?P<p>.*?)b(?P<eye>left|right)$'), 'b'),
    (re.compile(r'^(?P<p>.*?)(?:^|[_.\-])?(?P<eye>left|right)$'), 'plain'),
    (re.compile(r'^(?P<p>.*?)cam(?P<idx>[01])$'), 'cam'),
    (re.compile(r'^(?P<p>.*?)[_.\-](?P<eye>l|r)$'), 'short'),
]


def probe(path):
    """ffprobe -> (w, h, fps, n_frames, duration)。失败返回 None。"""
    try:
        r = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=width,height,nb_frames,avg_frame_rate',
             '-show_entries', 'format=duration', '-of', 'json', path],
            capture_output=True, text=True, timeout=60)
        d = json.loads(r.stdout)
        s = d['streams'][0]
        num, den = s['avg_frame_rate'].split('/')
        fps = float(num) / float(den) if float(den) else 0.0
        dur = float(d.get('format', {}).get('duration', 0) or 0)
        n = int(s.get('nb_frames') or 0) or (int(round(dur * fps)) if fps else 0)
        return dict(w=int(s['width']), h=int(s['height']), fps=round(fps, 3),
                    n_frames=n, duration=round(dur, 2))
    except Exception:
        return None


def classify(stem):
    """文件名主干 -> (配对前缀, 眼别 left/right, 分组后缀)。无左右标识返回 None。"""
    low = stem.lower()
    for pat, kind in EYE_PATTERNS:
        m = pat.match(low)
        if not m:
            continue
        g = m.groupdict()
        if kind == 'cam':
            eye = 'left' if g['idx'] == '0' else 'right'
        else:
            eye = {'l': 'left', 'r': 'right'}.get(g.get('eye'), g.get('eye'))
        if eye not in ('left', 'right'):
            continue
        # outer / b 前缀属于不同物理相机,必须分到不同组,否则会错配
        suffix = {'head': (g.get('s') or ''), 'outer': f"_outer{g.get('n')}",
                  'b': '_b'}.get(kind, '')
        return (g['p'] or '') + '|' + kind + suffix, eye
    return None


def discover(root):
    cands = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() not in VIDEO_EXT:
                continue
            if fn.endswith(SKIP_SUFFIX):
                continue
            cands.append(os.path.join(dp, fn))

    # LeRobot 风格: 顶层 videos/left.mp4 往往是 chunk-*/<key>/episode_*.mp4 的符号链接
    # (实测 jianzhi: left.mp4 -> chunk-000/observation.images.head_left/episode_000000.mp4,
    #  md5 相同)。按 realpath + inode 去重,保留名字更短、带左右语义的那份。
    by_real, dropped = {}, []
    for p in sorted(cands, key=lambda x: (len(x.split(os.sep)), x)):
        try:
            st = os.stat(p)                       # 跟随符号链接
        except OSError:
            continue
        # 优先用 (dev, ino) 认同一文件; 退化文件系统 (ino=0) 回落到 realpath
        key = (st.st_dev, st.st_ino) if st.st_ino else os.path.realpath(p)
        if key in by_real:
            dropped.append(p)
        else:
            by_real[key] = p
    files = sorted(by_real.values())

    groups = defaultdict(dict)
    singles = []
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        c = classify(stem)
        if c is None:
            singles.append(p)
            continue
        key, eye = c
        gkey = (os.path.dirname(p), key)
        if eye in groups[gkey]:          # 同组同眼别重复 -> 当单目
            singles.append(p)
        else:
            groups[gkey][eye] = p

    pairs, unpaired = [], list(singles)
    for (d, key), v in sorted(groups.items()):
        if 'left' in v and 'right' in v:
            pairs.append((v['left'], v['right']))
        else:
            unpaired.extend(v.values())
    return pairs, sorted(unpaired), dropped


def build_manifest(root, pairs, unpaired, max_frame_diff=2):
    tasks, warn = [], []
    for li, ri in pairs:
        ml, mr = probe(li), probe(ri)
        if not ml or not mr:
            warn.append(f'probe 失败,降级单目: {li}')
            for p, m in ((li, ml), (ri, mr)):
                if m:
                    tasks.append(dict(kind='mono', video=os.path.relpath(p, root), **m))
            continue
        same = (ml['w'], ml['h'], round(ml['fps'])) == (mr['w'], mr['h'], round(mr['fps']))
        dn = abs(ml['n_frames'] - mr['n_frames'])
        if not same or dn > max_frame_diff:
            warn.append(f'左右不匹配(分辨率/fps 异 或 帧差 {dn}),降级单目: '
                        f'{os.path.relpath(li, root)}')
            tasks.append(dict(kind='mono', video=os.path.relpath(li, root), **ml))
            tasks.append(dict(kind='mono', video=os.path.relpath(ri, root), **mr))
            continue
        nwin = int(min(ml['n_frames'], mr['n_frames']) // max(round(2.0 * ml['fps']), 1))
        tasks.append(dict(
            kind='stereo',
            pair_id=os.path.relpath(os.path.dirname(li), root).replace(os.sep, '_'),
            left=os.path.relpath(li, root), right=os.path.relpath(ri, root),
            fps=ml['fps'], w=ml['w'], h=ml['h'],
            n_frames=min(ml['n_frames'], mr['n_frames']),
            frame_diff=dn, n_windows=nwin))
    for p in unpaired:
        m = probe(p)
        if m:
            tasks.append(dict(kind='mono', video=os.path.relpath(p, root), **m))
    # 长任务优先,降低并行长尾
    tasks.sort(key=lambda t: -t.get('n_windows', t.get('n_frames', 0) / 60))
    return tasks, warn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('-o', '--out', default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.root)

    pairs, unpaired, dropped = discover(root)
    tasks, warn = build_manifest(root, pairs, unpaired)

    st = [t for t in tasks if t['kind'] == 'stereo']
    mo = [t for t in tasks if t['kind'] == 'mono']
    print(f'扫描 {root}')
    print(f'  立体对 {len(st)} 组 ({2*len(st)} 视频) · 单目 {len(mo)} · '
          f'去重跳过 {len(dropped)}')
    tf = sum(t['n_frames'] for t in tasks)
    tw = sum(t.get('n_windows', 0) for t in tasks)
    print(f'  总帧数 {tf:,} · 2s 窗口 {tw:,}')
    for w in warn:
        print(f'  [warn] {w}')
    print()
    for t in st:
        print(f"  stereo  {t['pair_id'][:46]:48s} {t['n_frames']:6d}f "
              f"@{t['fps']:5.1f} Δ{t['frame_diff']} win={t['n_windows']}")
    for t in mo[:8]:
        print(f"  mono    {t['video'][:46]:48s} {t['n_frames']:6d}f @{t['fps']:5.1f}")
    if len(mo) > 8:
        print(f'  ... 另有 {len(mo)-8} 个单目')

    if a.out:
        with open(a.out, 'w') as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + '\n')
        print(f'\nmanifest -> {a.out} ({len(tasks)} 任务)')


if __name__ == '__main__':
    main()
