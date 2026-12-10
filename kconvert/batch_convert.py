#!/usr/bin/env python3
"""Batch-convert the 115 brand-new Kaggle Part 7 matches (awpy parquet ->
demopipe stats packs), with per-match self-checks in the validate_2397599
caliber:

 * per map: rounds count, per-round winner sequence, kill totals vs the
   source tables; start_players == 10 in every round; run_pipeline's own
   derive_meta reads the pack and its round count matches.
 * per match: all 8 demopipe builders run on the FIRST map in an isolated
   HOME shard + the pipeline hard checks (matches row/score/rounds,
   player_match == 10 rows, rounds rows, duels rows == kills, traj exists).

Duplicate same-map folders (split demos): tick spans are compared first;
overlapping spans -> converter's keep-most-rounds strategy applies and the
drop is recorded; DISJOINT spans (a true continuation) -> the match is
recorded as split_concat_skip and not converted.

Resumable: matches whose batch_state.json entry is 'ok' are skipped.
Parallelism: at most 2 worker processes.
"""
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOPIPE = os.path.normpath(os.path.join(HERE, '..', 'demopipe'))
PY = os.path.join(DEMOPIPE, 'venv', 'bin', 'python')
ZIP_PATH = os.path.expanduser('~/workspace/kaggle_dl/part7.zip')
CHECK_DIR = os.path.expanduser('~/workspace/goals/cs/kaggle_check')
ZIPLIST = os.path.join(CHECK_DIR, 'part7_ziplist.txt')
OUTROOT = os.path.join(HERE, 'out_part7')
TMPROOT = os.path.join(HERE, '.batch_tmp')
STATE_PATH = os.path.join(OUTROOT, 'batch_state.json')
MAP_FOLDER_RE = re.compile(r'^m(\d+)_de_([a-z0-9]+)$')
CONVERT_TIMEOUT = 3600
BUILDER_TIMEOUT = 1800


# --------------------------------------------------------------------------
# manifest: 115 new match ids + zip layout from the audit artifacts
# --------------------------------------------------------------------------
def build_manifest():
    p7 = [l.strip() for l in open(os.path.join(CHECK_DIR, 'kaggle_part7_match_ids.txt'))
          if l.strip()]
    union = {l.strip() for l in open(os.path.join(CHECK_DIR, 'ids_ours_union.txt'))
             if l.strip()}
    new_ids = [i for i in p7 if i not in union]
    new_set = set(new_ids)
    line_re = re.compile(r'^\s*\d+\s+\d{4}-\d\d-\d\d\s+\d\d:\d\d\s+(.*)$')
    info = {}
    for line in open(ZIPLIST, encoding='utf-8', errors='replace'):
        m = line_re.match(line.rstrip('\n'))
        if not m:
            continue
        parts = m.group(1).split('/')
        if len(parts) < 5:
            continue
        mid = parts[2]
        if mid not in new_set:
            continue
        e = info.setdefault(mid, {'prefix': '/'.join(parts[:3]) + '/',
                                  'event_raw': parts[1], 'map_folders': set()})
        e['map_folders'].add(parts[3])
    manifest = {}
    for mid in new_ids:
        e = info.get(mid)
        if e is None:
            manifest[mid] = {'prefix': None, 'event_raw': None,
                             'event_name': None, 'map_folders': []}
            continue
        ev = re.sub(r'^E\d+_', '', e['event_raw']).replace('_', ' ')
        manifest[mid] = {'prefix': e['prefix'], 'event_raw': e['event_raw'],
                         'event_name': ev,
                         'map_folders': sorted(e['map_folders'])}
    os.makedirs(OUTROOT, exist_ok=True)
    with open(os.path.join(OUTROOT, 'new_matches_115.txt'), 'w') as f:
        f.write('\n'.join(new_ids) + '\n')
    with open(os.path.join(OUTROOT, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    return manifest


# --------------------------------------------------------------------------
# per-match steps
# --------------------------------------------------------------------------
def duplicate_map_check(match_dir):
    """Group map folders by map; for duplicates compare round tick spans
    (rounds.parquet start/end). Overlapping -> fragment (converter keeps
    the biggest); any disjoint pair -> true continuation, do not convert."""
    import pandas as pd
    by_map = {}
    for name in sorted(os.listdir(match_dir)):
        m = MAP_FOLDER_RE.match(name)
        if not m:
            continue
        rp = os.path.join(match_dir, name, 'rounds.parquet')
        n, span = -1, None
        if os.path.exists(rp):
            rd = pd.read_parquet(rp, columns=['start', 'end'])
            n = len(rd)
            span = [int(rd['start'].min()), int(rd['end'].max())]
        by_map.setdefault(m.group(2), []).append(
            {'folder': name, 'rounds': n, 'span': span})
    details = {k: v for k, v in by_map.items() if len(v) > 1}
    disjoint = []
    for mapname, folders in details.items():
        for i in range(len(folders)):
            for j in range(i + 1, len(folders)):
                a, b = folders[i]['span'], folders[j]['span']
                if a and b and (b[0] > a[1] or a[0] > b[1]):
                    disjoint.append({'map': mapname,
                                     'a': folders[i], 'b': folders[j]})
    return details, disjoint


def check_map(diag, outdir, demopipe_path):
    """Light self-check of one converted map against its source folder,
    in the validate_2397599 caliber."""
    import msgpack
    import pandas as pd
    sys.path.insert(0, demopipe_path)
    import run_pipeline
    mid = diag['mid']
    src = diag['source_folder']
    chk = {'mid': mid, 'map': diag['map']}
    raw = gzip.decompress(open(os.path.join(
        outdir, f'{mid}-stats.msgpack.gz'), 'rb').read())
    d = msgpack.unpackb(raw, raw=False)
    rd = pd.read_parquet(os.path.join(src, 'rounds.parquet')).sort_values('round_num')
    import pyarrow.parquet as pq
    _kcols = ['tick'] + (['weapon'] if 'weapon' in pq.ParquetFile(
        os.path.join(src, 'kills.parquet')).schema_arrow.names else [])
    kl = pd.read_parquet(os.path.join(src, 'kills.parquet'), columns=_kcols)
    # winner sequence: source rows with a real winner; if the converter
    # dropped fake opening rounds, dropping short source rounds must
    # reproduce the output sequence exactly.
    src_win = [2 if w == 't' else 3 for w in rd['winner'] if w in ('t', 'ct')]
    out_win = [r['winner_team_num'] for r in d['rounds']]
    chk['rounds_src'] = int(len(rd))
    chk['rounds_out'] = len(d['rounds'])
    seq_ok = (src_win == out_win)
    note = None
    if not seq_ok:
        keep = [(w, e - s) for w, s, e in
                zip(rd['winner'], rd['start'], rd['end']) if w in ('t', 'ct')]
        trimmed = [2 if w == 't' else 3 for w, dur in keep if dur >= 2000]
        if trimmed == out_win:
            seq_ok, note = True, 'fake_short_rounds_dropped'
    chk['winner_seq_match'] = bool(seq_ok)
    chk['winner_seq_note'] = note
    chk['kills_src'] = int(len(kl))
    chk['kills_out'] = sum(len(r['kill_feed']) for r in d['rounds'])
    chk['deaths_out'] = sum(len(r['deaths']) for r in d['rounds'])
    # Production caliber: events are assigned to rounds by the
    # [start, end_tick] windows (selfparse rule, ported in the
    # converter); kills outside every window (e.g. a planted C4
    # detonating after the round was decided by elimination, during
    # the halftime break) are dropped by design. The check therefore
    # compares against the in-window source kills, computed with the
    # converter's own skeleton, and lists the out-of-window ones.
    sys.path.insert(0, HERE)
    import awpy_to_stats
    _skel_diag = {}
    segs = awpy_to_stats.build_skeleton(
        pd.read_parquet(os.path.join(src, 'rounds.parquet')), _skel_diag)
    in_window = 0
    oow = []
    for row in kl.itertuples():
        if awpy_to_stats.round_of(segs, int(row.tick)) is not None:
            in_window += 1
        else:
            oow.append({'tick': int(row.tick),
                        'weapon': str(getattr(row, 'weapon', ''))})
    chk['kills_expected_in_window'] = in_window
    chk['kills_out_of_window'] = oow
    chk['kills_match'] = bool(in_window == chk['kills_out'] == chk['deaths_out'])
    chk['start_players_all10'] = all(len(r['start_players']) == 10 for r in d['rounds'])
    # derive_meta (run_pipeline's own derivation) on a pipeline-named copy
    dm_dir = os.path.join(outdir, '_dm')
    os.makedirs(dm_dir, exist_ok=True)
    tmp_pack = os.path.join(dm_dir, f'{mid}.msgpack.gz')
    shutil.copy(os.path.join(outdir, f'{mid}-stats.msgpack.gz'), tmp_pack)
    meta = run_pipeline.derive_meta(tmp_pack)
    chk['derive_meta'] = {'score_Tstart_first': meta['score_Tstart_first'],
                          'wins_Tstart': meta['wins_Tstart'],
                          'wins_CTstart': meta['wins_CTstart'],
                          'n_rounds_stats': meta['n_rounds_stats'],
                          'n_players': meta['n_players'],
                          'map': meta['map']}
    chk['derive_rounds_match'] = bool(meta['n_rounds_stats'] == len(d['rounds']))
    chk['ok'] = bool(chk['winner_seq_match'] and chk['kills_match']
                     and chk['start_players_all10'] and chk['derive_rounds_match'])
    return chk


def builders_check(mid, outdir, event_name, meta):
    """Run all 8 builders on one pack in an isolated HOME shard and apply
    the pipeline hard checks, mirroring validate_2397599."""
    sys.path.insert(0, DEMOPIPE)
    import run_pipeline
    shard = os.path.join(TMPROOT, f'builders_{mid}')
    if os.path.exists(shard):
        shutil.rmtree(shard)
    home = os.path.join(shard, 'home')
    sc = os.path.join(home, 'csmodel')
    for sub in ('data/stats', 'data/tables', 'data/traj', 'logs', 'report'):
        os.makedirs(os.path.join(sc, sub), exist_ok=True)
    shutil.copy(os.path.join(outdir, '_dm', f'{mid}.msgpack.gz'),
                os.path.join(sc, 'data', 'stats', f'{mid}.msgpack.gz'))
    entries = [{'matchId': mid, 'map': meta['map'],
                'score': meta['score_Tstart_first'], 'date': None,
                'event': event_name, 'team1': 'Tstart-cluster',
                'team2': 'CTstart-cluster'}]
    json.dump(entries, open(os.path.join(sc, 'data', 'index-all-maps.json'), 'w'),
              ensure_ascii=False)
    env = dict(os.environ, HOME=home, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    rcs = {}
    for s in run_pipeline.STEPS:
        p = subprocess.run([PY, os.path.join(DEMOPIPE, 'builders', s)], env=env,
                           capture_output=True, text=True, timeout=BUILDER_TIMEOUT)
        rcs[s] = p.returncode
        if p.returncode != 0:
            tail = (p.stderr or p.stdout or '')[-1200:]
            shutil.rmtree(shard, ignore_errors=True)
            return {'mid': mid, 'builder_rcs': rcs, 'failed_builder': s,
                    'stderr_tail': tail, 'ok': False}
    stab = os.path.join(sc, 'data', 'tables')
    mrows = run_pipeline.rows_mid(os.path.join(stab, 'matches.jsonl'), mid)
    checks = {'matches_rows': len(mrows)}
    if mrows:
        checks['score_ok'] = (mrows[0].get('score1'), mrows[0].get('score2')) == \
            (meta['wins_Tstart'], meta['wins_CTstart'])
        checks['n_rounds_ok'] = mrows[0].get('n_rounds') == meta['n_rounds_stats']
    checks['player_match_rows'] = len(run_pipeline.rows_mid(
        os.path.join(stab, 'player_match.jsonl'), mid))
    checks['rounds_rows'] = len(run_pipeline.rows_mid(
        os.path.join(stab, 'rounds.jsonl'), mid))
    checks['duels_rows'] = len(run_pipeline.rows_mid(
        os.path.join(stab, 'duels.jsonl'), mid))
    checks['traj_exists'] = os.path.exists(
        os.path.join(sc, 'data', 'traj', f'{mid}.parquet'))
    ok = (checks.get('matches_rows') == 1 and checks.get('score_ok') is True
          and checks.get('n_rounds_ok') is True
          and checks.get('player_match_rows') == 10
          and checks.get('rounds_rows') == meta['n_rounds_stats']
          and checks.get('traj_exists') is True)
    out = {'mid': mid, 'builder_rcs': rcs, 'hard_checks': checks, 'ok': bool(ok)}
    shutil.rmtree(shard, ignore_errors=True)
    return out


def process_match(job):
    mid, entry = job
    res = {'matchId': mid, 'event': entry.get('event_name')}
    outdir = os.path.join(OUTROOT, mid)
    tmpdir = os.path.join(TMPROOT, mid)
    try:
        if not entry.get('prefix'):
            res['status'] = 'error'
            res['error'] = 'match id not found in zip listing'
            return res
        # 1) extract this match's subtree from the zip
        if os.path.exists(tmpdir):
            shutil.rmtree(tmpdir)
        os.makedirs(tmpdir)
        prefix = entry['prefix']
        with zipfile.ZipFile(ZIP_PATH) as z:
            for zi in z.infolist():
                if zi.is_dir() or not zi.filename.startswith(prefix):
                    continue
                target = os.path.join(tmpdir, zi.filename[len(prefix):])
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with z.open(zi) as srcf, open(target, 'wb') as dst:
                    shutil.copyfileobj(srcf, dst, 1 << 20)
        # 2) split-demo duplicate check (tick spans)
        details, disjoint = duplicate_map_check(tmpdir)
        if details:
            res['dup_map_folders'] = details
        if disjoint:
            res['status'] = 'split_concat_skip'
            res['disjoint_spans'] = disjoint
            return res
        # 3) convert
        os.makedirs(outdir, exist_ok=True)
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        p = subprocess.run(
            [PY, os.path.join(HERE, 'awpy_to_stats.py'), '--match-dir', tmpdir,
             '--match-id', mid, '--out', outdir, '--event', entry['event_name']],
            capture_output=True, text=True, timeout=CONVERT_TIMEOUT, env=env)
        res['convert_rc'] = p.returncode
        if p.returncode != 0:
            res['status'] = 'convert_error'
            res['convert_tail'] = (p.stdout + '\n' + p.stderr)[-2500:]
            return res
        dropped = [l for l in p.stdout.splitlines() if 'SPLIT-DEMO' in l]
        if dropped:
            res['split_demo_drops'] = dropped
        # 4) per-map light checks
        import glob as globmod
        checks = {}
        for diagfile in sorted(globmod.glob(os.path.join(outdir, '*.diag.json'))):
            diag = json.load(open(diagfile))
            # source_folder points into tmpdir; normalize just in case
            if not os.path.isabs(diag['source_folder']):
                diag['source_folder'] = os.path.join(
                    tmpdir, diag['source_folder'])
            checks[diag['mid']] = check_map(diag, outdir, DEMOPIPE)
        res['map_checks'] = checks
        if not checks or not all(c['ok'] for c in checks.values()):
            res['status'] = 'check_failed'
            return res
        # 5) builders hard check on the first map (lowest m number)
        def mnum(pack_mid):
            return int(pack_mid.rsplit('-m', 1)[1])
        first_mid = sorted(checks, key=mnum)[0]
        bres = builders_check(first_mid, outdir, entry['event_name'],
                              checks[first_mid]['derive_meta'])
        bres['duels_eq_kills'] = (
            bres.get('hard_checks', {}).get('duels_rows')
            == checks[first_mid]['kills_out'])
        res['builders_first_map'] = bres
        res['status'] = 'ok' if bres['ok'] else 'builders_failed'
        return res
    except Exception:
        res['status'] = 'error'
        res['error'] = traceback.format_exc()
        return res
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        shutil.rmtree(os.path.join(outdir, '_dm'), ignore_errors=True)


# --------------------------------------------------------------------------
def load_state():
    if os.path.exists(STATE_PATH):
        return json.load(open(STATE_PATH))
    return {}


def save_state(state):
    tmp = STATE_PATH + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE_PATH)


def main():
    only = None
    limit = None
    args = sys.argv[1:]
    if '--only' in args:
        only = args[args.index('--only') + 1].split(',')
    if '--limit' in args:
        limit = int(args[args.index('--limit') + 1])
    manifest = build_manifest()
    print(f'manifest: {len(manifest)} new matches', flush=True)
    state = load_state()
    todo = []
    for mid, entry in manifest.items():
        if only and mid not in only:
            continue
        if state.get(mid, {}).get('status') == 'ok':
            continue
        todo.append((mid, entry))
    if limit:
        todo = todo[:limit]
    print(f'to convert: {len(todo)}', flush=True)
    os.makedirs(TMPROOT, exist_ok=True)
    done = 0
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(process_match, job): job[0] for job in todo}
        for fut in as_completed(futs):
            mid = futs[fut]
            try:
                res = fut.result()
            except Exception:
                res = {'matchId': mid, 'status': 'error',
                       'error': traceback.format_exc()}
            state[mid] = res
            save_state(state)
            done += 1
            print(f'[{done}/{len(todo)}] {mid}: {res.get("status")}', flush=True)
            # per-match check report next to its packs
            try:
                with open(os.path.join(OUTROOT, mid, 'check.json'), 'w') as f:
                    json.dump(res, f, ensure_ascii=False, indent=1)
            except Exception:
                pass
    ok = sum(1 for v in state.values() if v.get('status') == 'ok')
    print(f'BATCH DONE: ok {ok}/{len(manifest)}', flush=True)


if __name__ == '__main__':
    main()
