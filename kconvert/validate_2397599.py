#!/usr/bin/env python3
"""Validation for the trial conversion of HLTV 2397599.

Checks, per map:
 1. output round count == rounds.parquet rows; per-round winner sequence
    identical to the source table.
 2. output kill_feed total == kills.parquet rows; deaths total equal.
 3. start_players == 10 in every round.
 4. packed_players coordinate ranges inside the source ticks ranges;
    packed tick grid within [start_tick, end_tick].
 5. derive_meta (run_pipeline's own function) score from the pack.
 6. info_ledger_work/process_info.py reads the pack (extract_match).
 7. All 8 demopipe builders run on the packs in an isolated HOME shard
    (run_pipeline stage-2 arrangement) + pipeline hard checks.
"""
import gzip
import json
import os
import shutil
import subprocess
import sys

import msgpack
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEMOPIPE = os.path.join(HERE, '..', 'demopipe')
PY = os.path.join(DEMOPIPE, 'venv', 'bin', 'python')
SRC = os.path.expanduser('~/workspace/kaggle_dl/extract_2397599/'
                         'memberD_E61_FISSURE_Playground_3_patch/'
                         'E61_FISSURE_Playground_3/2397599')
OUT = os.path.join(HERE, 'out_2397599')
MAPS = [('m1', 'm1_de_ancient'), ('m2', 'm2_de_mirage'), ('m3', 'm3_de_inferno')]

report = {}


def load_pack(mid):
    raw = gzip.decompress(open(os.path.join(OUT, f'{mid}-stats.msgpack.gz'), 'rb').read())
    return msgpack.unpackb(raw, raw=False)


for m, folder in MAPS:
    mid = f'hltv-2397599-{m}'
    d = load_pack(mid)
    rd = pd.read_parquet(os.path.join(SRC, folder, 'rounds.parquet'))
    kl = pd.read_parquet(os.path.join(SRC, folder, 'kills.parquet'))
    tk = pd.read_parquet(os.path.join(SRC, folder, 'ticks.parquet'),
                         columns=['X', 'Y', 'Z', 'tick'])
    r = {}
    r['rounds_src'] = len(rd)
    r['rounds_out'] = len(d['rounds'])
    src_winners = [2 if w == 't' else 3 for w in rd.sort_values('round_num')['winner']]
    out_winners = [x['winner_team_num'] for x in d['rounds']]
    r['winner_seq_match'] = (src_winners == out_winners)
    r['kills_src'] = len(kl)
    r['kills_out'] = sum(len(x['kill_feed']) for x in d['rounds'])
    r['deaths_out'] = sum(len(x['deaths']) for x in d['rounds'])
    r['start_players_counts'] = sorted({len(x['start_players']) for x in d['rounds']})
    # packed coords vs source ranges
    xs, ys, zs = [], [], []
    grid_ok = True
    for x in d['rounds']:
        pp = x['packed_players']
        cols = {c['k']: c['d'] for c in pp['c']}
        xs.append(np.frombuffer(cols['x'], dtype='<f4'))
        ys.append(np.frombuffer(cols['y'], dtype='<f4'))
        zs.append(np.frombuffer(cols['z'], dtype='<f4'))
        e = np.frombuffer(cols['e'], dtype='<f4')
        if len(e) and (e.min() < x['start_tick'] or e.max() > x['end_tick']):
            grid_ok = False
    xs = np.concatenate(xs); ys = np.concatenate(ys); zs = np.concatenate(zs)
    r['packed_xyz'] = [float(xs.min()), float(xs.max()), float(ys.min()),
                       float(ys.max()), float(zs.min()), float(zs.max())]
    r['src_xyz'] = [float(tk['X'].min()), float(tk['X'].max()), float(tk['Y'].min()),
                    float(tk['Y'].max()), float(tk['Z'].min()), float(tk['Z'].max())]
    r['coords_inside_src'] = bool(
        xs.min() >= tk['X'].min() - 1 and xs.max() <= tk['X'].max() + 1 and
        ys.min() >= tk['Y'].min() - 1 and ys.max() <= tk['Y'].max() + 1 and
        zs.min() >= tk['Z'].min() - 1 and zs.max() <= tk['Z'].max() + 1)
    r['grid_within_round'] = grid_ok
    # round-1 packed sampling cadence: median positive diff of unique ticks
    pp = d['rounds'][0]['packed_players']
    cols = {c['k']: c['d'] for c in pp['c']}
    ue = np.unique(np.frombuffer(cols['e'], dtype='<f4'))
    diffs = np.diff(ue)
    r['r1_packed_tick_median_step'] = float(np.median(diffs[diffs > 0])) if (diffs > 0).any() else None
    r['players_out'] = len(d['match_stats']['players'])
    r['swing_events'] = len(d['match_stats']['round_swing_events'])
    report[mid] = r
    print(mid, json.dumps(r, ensure_ascii=False))

# ---- derive_meta (run_pipeline's own derivation) ----
sys.path.insert(0, DEMOPIPE)
import run_pipeline  # noqa: E402
metas = {}
for m, folder in MAPS:
    mid = f'hltv-2397599-{m}'
    # pipeline-internal stats naming: <mid>.msgpack.gz
    tmp = os.path.join(OUT, f'{mid}.msgpack.gz')
    shutil.copy(os.path.join(OUT, f'{mid}-stats.msgpack.gz'), tmp)
    metas[mid] = run_pipeline.derive_meta(tmp)
    print(mid, 'derive_meta score (Tstart first):', metas[mid]['score_Tstart_first'],
          '| rounds:', metas[mid]['n_rounds_stats'], '| players:', metas[mid]['n_players'])

# ---- process_info read-back ----
sys.path.insert(0, os.path.expanduser('~/workspace/goals/cs/info_ledger_work'))
import process_info  # noqa: E402
_info_out = os.path.join(OUT, '_info_test')
os.makedirs(os.path.join(_info_out, 'ledger'), exist_ok=True)
os.makedirs(os.path.join(_info_out, 'val'), exist_ok=True)
process_info.SRC_DIR = OUT
process_info.OUT_DIR = os.path.join(_info_out, 'ledger')
process_info.VAL_DIR = os.path.join(_info_out, 'val')
for m, folder in MAPS:
    mid = f'hltv-2397599-{m}'
    val = process_info.process_match(mid)
    print(mid, 'process_info.process_match:', json.dumps(val, ensure_ascii=False))
    report[mid]['info_ledger'] = val

# ---- builders shard (run_pipeline stage 2 arrangement) ----
shard = os.path.join(OUT, '_shard')
home = os.path.join(shard, 'home')
sc = os.path.join(home, 'csmodel')
if os.path.exists(shard):
    shutil.rmtree(shard)
for sub in ('data/stats', 'data/tables', 'data/traj', 'logs', 'report'):
    os.makedirs(os.path.join(sc, sub), exist_ok=True)
entries = []
for m, folder in MAPS:
    mid = f'hltv-2397599-{m}'
    shutil.copy(os.path.join(OUT, f'{mid}.msgpack.gz'),
                os.path.join(sc, 'data', 'stats', f'{mid}.msgpack.gz'))
    meta = metas[mid]
    entries.append({'matchId': mid, 'map': meta['map'], 'score': meta['score_Tstart_first'],
                    'date': None, 'event': 'FISSURE Playground 3',
                    'team1': 'Tstart-cluster', 'team2': 'CTstart-cluster'})
json.dump(entries, open(os.path.join(sc, 'data', 'index-all-maps.json'), 'w'),
          ensure_ascii=False)
benv = dict(os.environ, HOME=home, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
builder_results = {}
for s in run_pipeline.STEPS:
    p = subprocess.run([PY, os.path.join(DEMOPIPE, 'builders', s)], env=benv,
                       capture_output=True, text=True, timeout=1800)
    builder_results[s] = p.returncode
    tail = (p.stderr or p.stdout or '').strip().splitlines()
    print(f'builder {s}: rc={p.returncode}', ('| ' + tail[-1][:200]) if tail else '')
    if p.returncode != 0:
        print('STDERR tail:', (p.stderr or '')[-1500:])
        break

# hard checks per mid (mirroring run_pipeline stage 3)
stab = os.path.join(sc, 'data', 'tables')
for m, folder in MAPS:
    mid = f'hltv-2397599-{m}'
    meta = metas[mid]
    checks = {}
    mrows = run_pipeline.rows_mid(os.path.join(stab, 'matches.jsonl'), mid)
    checks['matches_rows'] = len(mrows)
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
    checks['traj_exists'] = os.path.exists(os.path.join(sc, 'data', 'traj', f'{mid}.parquet'))
    report[mid]['hard_checks'] = checks
    print(mid, 'hard checks:', json.dumps(checks))

json.dump(report, open(os.path.join(OUT, 'validation_report.json'), 'w'),
          ensure_ascii=False, indent=1)
print('VALIDATION DONE')
