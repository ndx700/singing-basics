#!/usr/bin/env python3
"""Kaggle (awpy parquet) -> demopipe stats pack converter.

Reads one map folder of the zhangx1ang "CS2 Pro Match Demos (Parquet)"
dataset (rounds/ticks/kills/damages/shots/grenades/smokes/infernos/bomb
parquet tables) and writes a `<mid>-stats.msgpack.gz` that is
schema-identical to the output of demopipe/selfparse_gen.py — the hub
format consumed by demopipe's builders (run_pipeline.py) and by
info_ledger_work/process_info.py.

The downstream assembly (round stats, KAST/trades, packed columnar
blocks, swing state keys) mirrors selfparse_gen.py's calibers; only the
input layer is adapted to awpy's tables. Known source gaps and how they
are handled are documented in README.md and surfaced in the per-map
diag dict (printed and written to <mid>.diag.json).

Usage:
  python awpy_to_stats.py --match-dir <extracted match dir> \
      --mid 2397599 --out <out dir> [--event "Event Name"] [--maps m1,m3]

Match dir layout: <match dir>/m1_de_ancient/{rounds,ticks,...}.parquet
Duplicate folders for the same map (HLTV split-demo fragments) are
detected: the folder with the most rounds wins, fragments are dropped
and logged.
"""
import argparse
import bisect
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

try:
    import msgpack
except ImportError:
    sys.exit('msgpack missing — run with demopipe venv python')

TICKRATE = 64

# ---------------------------------------------------------------------------
# weapon display names (demoparser2 active_weapon_name domain, used for
# deaths[].preDeath.weapon). awpy ticks.active_weapon is a numeric item
# index; the name is recovered through the shots table (see build_shots_map).
WEAPON_DISPLAY = {
    'weapon_glock': 'Glock-18', 'weapon_usp_silencer': 'USP-S',
    'weapon_hkp2000': 'P2000', 'weapon_p250': 'P250',
    'weapon_fiveseven': 'Five-SeveN', 'weapon_tec9': 'Tec-9',
    'weapon_cz75a': 'CZ75-Auto', 'weapon_deagle': 'Desert Eagle',
    'weapon_elite': 'Dual Berettas', 'weapon_revolver': 'R8 Revolver',
    'weapon_ak47': 'AK-47', 'weapon_m4a1': 'M4A4',
    'weapon_m4a1_silencer': 'M4A1-S', 'weapon_aug': 'AUG',
    'weapon_sg556': 'SG 553', 'weapon_galilar': 'Galil AR',
    'weapon_famas': 'FAMAS', 'weapon_awp': 'AWP', 'weapon_ssg08': 'SSG 08',
    'weapon_g3sg1': 'G3SG1', 'weapon_scar20': 'SCAR-20',
    'weapon_mac10': 'MAC-10', 'weapon_mp9': 'MP9', 'weapon_mp7': 'MP7',
    'weapon_mp5sd': 'MP5-SD', 'weapon_ump45': 'UMP-45', 'weapon_p90': 'P90',
    'weapon_bizon': 'PP-Bizon', 'weapon_nova': 'Nova',
    'weapon_xm1014': 'XM1014', 'weapon_mag7': 'MAG-7',
    'weapon_sawedoff': 'Sawed-Off', 'weapon_m249': 'M249',
    'weapon_negev': 'Negev', 'weapon_knife': 'Knife',
    'weapon_knife_t': 'Knife', 'weapon_bayonet': 'Bayonet',
    'weapon_hegrenade': 'HE Grenade', 'weapon_flashbang': 'Flashbang',
    'weapon_smokegrenade': 'Smoke Grenade', 'weapon_molotov': 'Molotov',
    'weapon_incgrenade': 'Incendiary Grenade', 'weapon_decoy': 'Decoy Grenade',
    'weapon_c4': 'C4', 'weapon_taser': 'Zeus x27',
    'weapon_healthshot': 'Medi-Shot',
}

# grenade entity class -> packed kind (same KINDMAP domain as selfparse)
KINDMAP = {
    'CSmokeGrenade': 'smoke', 'CSmokeGrenadeProjectile': 'smoke',
    'CFlashbang': 'flashbang', 'CFlashbangProjectile': 'flashbang',
    'CHEGrenade': 'he_grenade', 'CHEGrenadeProjectile': 'he_grenade',
    'CMolotovGrenade': 'molotov', 'CMolotovProjectile': 'molotov',
    'CIncendiaryGrenade': 'incendiary_grenade',
    'CIncendiaryGrenadeProjectile': 'incendiary_grenade',
    'CDecoyGrenade': 'decoy', 'CDecoyProjectile': 'decoy',
}
# thrown-weapon name per kind (for the incendiary correction mirror)
KIND_WEAPON = {'smoke': 'smokegrenade', 'flashbang': 'flashbang',
               'he_grenade': 'hegrenade', 'molotov': 'molotov',
               'incendiary_grenade': 'incgrenade', 'decoy': 'decoy'}


def buy_label_factory():
    """demopipe's fitted buy-label tree, ported verbatim from
    selfparse_gen.py (only used when the source ticks carry a balance
    column; Part 7 does not, so round_type stays None there)."""
    tree_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             '..', 'demopipe', 'buy_tree.json')
    if not os.path.exists(tree_path):
        return None
    tree = json.load(open(tree_path))['tree']

    def stats5(a):
        a = np.array(a, dtype=float)
        return [a.sum(), a.mean(), a.min(), a.max(),
                float((a >= 4000).sum()), float((a >= 3000).sum()),
                float((a <= 1000).sum()), float((a == 0).sum()), a.std()]

    def buy_label(rn, eq, spent, rem):
        f = (stats5(eq) + stats5(spent) + stats5(rem) +
             [rn, 1.0 if rn in (1, 13) else 0.0,
              sum(spent) / (sum(spent) + sum(rem) + 1),
              sum(eq) / (sum(spent) + 1)])
        node = tree
        while 'leaf' not in node:
            node = node['l'] if f[node['f']] <= node['thr'] else node['r']
        return node['leaf']

    return buy_label


# ---------------------------------------------------------------------------
# table loading with drift-proof normalization
# ---------------------------------------------------------------------------

def _read(folder, name):
    path = os.path.join(folder, name + '.parquet')
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path)


def sid_str(v):
    """steamid cell -> str, tolerating uint64 / float64 / int64 / None."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return str(int(v))


def sid_or_none(v):
    """Output-side guard: only real strings pass; NaN/None/other -> None.
    (pandas 3 str-dtype coercion can turn None into NaN inside frames —
    never let a float steamid reach the pack.)"""
    return v if isinstance(v, str) else None


class IdRecover:
    """Recover exact steamids for float64-corrupted attacker/assister
    columns via the roster name->steamid map (float64 rounding at
    7.6e16 loses the low bits; the name is the reliable key)."""

    def __init__(self, name_tozsids):
        self.name_tozsids = name_tozsids
        self.ok = 0
        self.unrecoverable = 0
        self.ambiguous = 0

    def recover(self, raw, name):
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            return None
        if isinstance(raw, (int, np.integer)):
            return str(int(raw))
        # float64 path: exact id must come from the name
        cands = self.name_tozsids.get(name) if isinstance(name, str) else None
        if cands and len(cands) == 1:
            sid = cands[0]
            if abs(float(raw) - int(sid)) < 100:
                self.ok += 1
                return sid
        if cands and len(cands) > 1:
            for sid in cands:
                if abs(float(raw) - int(sid)) < 100:
                    self.ambiguous += 1
                    return sid
        self.unrecoverable += 1
        return None


def load_tables(folder, diag):
    tb = {}
    for name in ('rounds', 'ticks', 'kills', 'damages', 'shots',
                 'grenades', 'smokes', 'infernos', 'bomb'):
        df = _read(folder, name)
        if df is None:
            diag.setdefault('missing_tables', []).append(name)
            df = pd.DataFrame()
        tb[name] = df
    header_path = os.path.join(folder, 'header.json')
    tb['header'] = json.load(open(header_path)) if os.path.exists(header_path) else {}
    return tb


def build_roster(ticks):
    """name -> [steamid str] and steamid -> canonical name from ticks."""
    sub = ticks[['steamid', 'name']].drop_duplicates()
    name_tozsids = defaultdict(list)
    sid_name = {}
    for sid, name in zip(sub['steamid'], sub['name']):
        s = sid_str(sid)
        if s is None:
            continue
        sid_name[s] = name
        if isinstance(name, str) and s not in name_tozsids[name]:
            name_tozsids[name].append(s)
    return name_tozsids, sid_name


# ---------------------------------------------------------------------------
# per-player tick series (mirror of selfparse's PT + sample_at)
# ---------------------------------------------------------------------------

class PlayerSeries:
    """Sorted per-player tick samples from awpy ticks.parquet.

    Columns kept: tick, X/Y/Z, health, armor, current_equip_value, side,
    place, yaw, pitch, plus optional balance / flash_max_alpha /
    flash_duration when the parquet provides them (Part 7 does not —
    see README 'known gaps').
    """

    def __init__(self, ticks, sid_name):
        self.has_balance = 'balance' in ticks.columns
        self.has_flash = 'flash_duration' in ticks.columns
        self.data = {}   # sid -> dict of numpy arrays
        self.names = dict(sid_name)
        ticks = ticks.copy()
        ticks['zsid'] = pd.array([sid_str(v) for v in ticks['steamid']], dtype=object)
        ticks = ticks[ticks['zsid'].notna()]
        for sid, g in ticks.groupby('zsid', sort=False):
            g = g.sort_values('tick', kind='mergesort')
            d = {
                'tick': g['tick'].to_numpy(dtype=np.int64),
                'x': g['X'].to_numpy(dtype=float),
                'y': g['Y'].to_numpy(dtype=float),
                'z': g['Z'].to_numpy(dtype=float),
                'health': g['health'].to_numpy(dtype=float),
                'armor': g['armor'].to_numpy(dtype=float),
                'equip': g['current_equip_value'].to_numpy(dtype=float),
                'side': [('T' if s == 't' else 'CT') for s in g['side']],
                'place': [p if isinstance(p, str) else None for p in g['place']],
                'yaw': g['yaw'].to_numpy(dtype=float),
                'pitch': g['pitch'].to_numpy(dtype=float),
            }
            if self.has_balance:
                d['balance'] = g['balance'].to_numpy(dtype=float)
            if self.has_flash:
                d['flash_dur'] = g['flash_duration'].to_numpy(dtype=float)
                if 'flash_max_alpha' in g.columns:
                    d['flash_alpha'] = g['flash_max_alpha'].to_numpy(dtype=float)
            # velocity derived from position differences (awpy ticks have
            # no velocity columns): v at sample j uses the step into j,
            # scaled to units/second. Mirrors the role of demo velocity in
            # selfparse's preDeath / defuse-kit inference.
            n = len(g)
            vx = np.zeros(n); vy = np.zeros(n); vz = np.zeros(n)
            if n > 1:
                dt = np.diff(d['tick']).astype(float)
                dt[dt <= 0] = 1.0
                vx[1:] = np.diff(d['x']) / dt * TICKRATE
                vy[1:] = np.diff(d['y']) / dt * TICKRATE
                vz[1:] = np.diff(d['z']) / dt * TICKRATE
            d['vx'], d['vy'], d['vz'] = vx, vy, vz
            self.data[sid] = d
            if sid not in self.names:
                self.names[sid] = None

    def sample(self, sid, tick):
        """Last sample at or before tick (selfparse sample_at semantics)."""
        d = self.data.get(sid)
        if d is None:
            return None
        j = bisect.bisect_right(d['tick'], tick) - 1
        if j < 0:
            return None
        out = {
            '_tick': int(d['tick'][j]), '_j': j,
            'X': float(d['x'][j]), 'Y': float(d['y'][j]), 'Z': float(d['z'][j]),
            'health': d['health'][j], 'armor': d['armor'][j],
            'current_equip_value': d['equip'][j],
            'side': d['side'][j], 'last_place_name': d['place'][j],
            'yaw': float(d['yaw'][j]), 'pitch': float(d['pitch'][j]),
            'velocity': [float(d['vx'][j]), float(d['vy'][j]), float(d['vz'][j])],
        }
        if self.has_balance:
            out['balance'] = d['balance'][j]
        if self.has_flash:
            out['flash_duration'] = float(d['flash_dur'][j])
            out['flash_max_alpha'] = float(d['flash_alpha'][j]) if 'flash_alpha' in d else 0.0
        return out

    def sample_spawn(self, sid, st, fz):
        """Round-start sample. awpy's rounds.start can precede the
        actual spawn by an inter-round break (halftime / timeout /
        map start) during which NO tick rows exist; the first sample
        at or after st (within the freeze window) is the true spawn
        state. Falls back to the last sample <= st."""
        d = self.data.get(sid)
        if d is None:
            return None
        j = bisect.bisect_left(d['tick'], st)
        if j < len(d['tick']) and int(d['tick'][j]) <= fz:
            return self._at(d, j)
        return self.sample(sid, st)

    def _at(self, d, j):
        out = {
            '_tick': int(d['tick'][j]), '_j': j,
            'X': float(d['x'][j]), 'Y': float(d['y'][j]), 'Z': float(d['z'][j]),
            'health': d['health'][j], 'armor': d['armor'][j],
            'current_equip_value': d['equip'][j],
            'side': d['side'][j], 'last_place_name': d['place'][j],
            'yaw': float(d['yaw'][j]), 'pitch': float(d['pitch'][j]),
            'velocity': [float(d['vx'][j]), float(d['vy'][j]), float(d['vz'][j])],
        }
        if self.has_balance:
            out['balance'] = d['balance'][j]
        if self.has_flash:
            out['flash_duration'] = float(d['flash_dur'][j])
            out['flash_max_alpha'] = float(d['flash_alpha'][j]) if 'flash_alpha' in d else 0.0
        return out

    def sample_exact_range(self, sid, t0, t1):
        d = self.data.get(sid)
        if d is None:
            return None
        lo = bisect.bisect_left(d['tick'], t0)
        hi = bisect.bisect_right(d['tick'], t1)
        if hi <= lo:
            return None
        return d, lo, hi


# ---------------------------------------------------------------------------
# round skeleton (awpy rounds table -> selfparse-style segments + guards)
# ---------------------------------------------------------------------------

def build_skeleton(rounds_df, diag):
    """Returns list of segment dicts. Guards (author-disclosed issues):
    - rows with winner not in {t, ct} dropped (warmup/artifact rows)
    - fake zero-length opening rounds dropped: duration < 2000 ticks
      AND no real freeze phase (freeze_end <= start) — mirror of
      selfparse patch6's phantom-segment rule.
    """
    segs = []
    for r in rounds_df.itertuples():
        winner = str(r.winner).lower() if isinstance(r.winner, str) else ''
        if winner not in ('t', 'ct'):
            diag['rounds_dropped_bad_winner'] = diag.get('rounds_dropped_bad_winner', 0) + 1
            continue
        st, fe, en, oe = int(r.start), int(r.freeze_end), int(r.end), int(r.official_end)
        if (en - st) < 2000 and fe <= st:
            diag['rounds_dropped_fake'] = diag.get('rounds_dropped_fake', 0) + 1
            continue
        segs.append({
            'round_number': int(r.round_num), 'start': st, 'freeze_end': fe,
            'end': en, 'official_end': oe,
            'winner_team_num': 2 if winner == 't' else 3,
            'reason': str(r.reason) if isinstance(r.reason, str) else None,
            'bomb_plant_tick': None if pd.isna(r.bomb_plant) else int(r.bomb_plant),
        })
    segs.sort(key=lambda s: s['start'])
    for i, s in enumerate(segs):
        s['round_number'] = i + 1
        # selfparse end_tick rule: +448 ticks for round 12 and the last
        # round of the map, +320 otherwise (post-round window).
        s['end_tick'] = s['end'] + (448 if (i == 11 or i == len(segs) - 1) else 320)
    return segs


def round_of(segs, tick):
    for s in segs:
        if s['start'] <= tick <= s['end_tick']:
            return s
    return None


def rows_in(df, segs, tick_col='tick'):
    """Assign each event row to a segment by tick range [start, end_tick]."""
    if df.empty:
        return df.assign(zseg=-1)
    starts = np.array([s['start'] for s in segs])
    ends = np.array([s['end_tick'] for s in segs])
    t = df[tick_col].to_numpy(dtype=np.int64)
    idx = np.searchsorted(starts, t, side='right') - 1
    ok = (idx >= 0) & (t <= ends[np.maximum(idx, 0)])
    out = df.copy()
    out['zseg'] = np.where(ok, idx, -1)
    return out


# ---------------------------------------------------------------------------
# packed columnar encoding (verbatim port of selfparse_gen.pack_cols)
# ---------------------------------------------------------------------------

def pack_cols(cols):
    """Verbatim port of selfparse_gen.pack_cols: cols is a list of
    (name, values, dtype) with dtype 'f4' (float32) or anything else
    (int16); returns a list of {'k': name, 'd': raw bytes}."""
    out = []
    for k, arr, dt in cols:
        if dt == 'f4':
            out.append({'k': k, 'd': np.asarray(arr, dtype='<f4').tobytes()})
        else:
            out.append({'k': k, 'd': np.asarray(arr, dtype='<i2').tobytes()})
    return out


def nz(x):
    if x is None:
        return 0.0
    try:
        xf = float(x)
        return 0.0 if math.isnan(xf) else xf
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# grenade segments from awpy grenades.parquet (mirror of selfparse's
# parse_grenades handling: NaN-position rows are the in-hand phase and
# are dropped; segments split on tick gap > 16 / kind change / round
# change; segments then merge per (round, entity))
# ---------------------------------------------------------------------------

def build_grenade_segments(gr, segs, sid_name, diag):
    if gr.empty:
        return {}, []
    g = gr[gr['X'].notna()].copy()
    g['zsid'] = pd.array([sid_str(v) for v in g['thrower_steamid']], dtype=object)
    g = g[g['zsid'].notna()]
    g['_kind'] = g['grenade_type'].map(KINDMAP)
    g = g[g['_kind'].notna()]
    g = g.sort_values('tick', kind='mergesort')
    raw_segs = []
    for (eid, sid), grp in g.groupby(['entity_id', 'zsid'], sort=False):
        pts = [(int(t), float(x), float(y), float(z), k, sid)
               for t, x, y, z, k in zip(grp['tick'], grp['X'], grp['Y'],
                                        grp['Z'], grp['_kind'])]
        cur = [pts[0]]
        for p in pts[1:]:
            prev = cur[-1]
            if p[0] - prev[0] > 16 or p[4] != prev[4] or \
                    round_of(segs, p[0]) is not round_of(segs, prev[0]):
                raw_segs.append((int(eid), cur))
                cur = [p]
            else:
                cur.append(p)
        raw_segs.append((int(eid), cur))
    merged = {}
    for eid, pts in raw_segs:
        seg = round_of(segs, pts[0][0])
        if seg is None:
            continue
        key = (seg['round_number'], eid)
        merged.setdefault(key, []).extend(pts)
    for key, pts in merged.items():
        pts.sort(key=lambda p: p[0])
        # molotov/incendiary: awpy classes can mix within one entity;
        # unify to the majority of the two (selfparse instead corrects
        # via the thrown-weapon event, which awpy does not expose).
        kinds = [p[4] for p in pts]
        if 'molotov' in kinds and 'incendiary_grenade' in kinds:
            win = 'incendiary_grenade' if kinds.count('incendiary_grenade') >= kinds.count('molotov') else 'molotov'
            pts = [(t, x, y, z, (win if k in ('molotov', 'incendiary_grenade') else k), s)
                   for (t, x, y, z, k, s) in pts]
            diag['grenade_kind_unified'] = diag.get('grenade_kind_unified', 0) + 1
        merged[key] = pts
    return merged, raw_segs


def build_packed_grenades(merged, sid_name):
    """merged: {(round_number, entity): [points]} -> per-round packed
    grenade block in selfparse's format ({'n', 's': strings, 'c': [...]})."""
    def for_round(rn):
        strings = []
        sidx = {}

        def sref(v):
            if v not in sidx:
                sidx[v] = len(strings)
                strings.append(v)
            return sidx[v]

        gc = {k: [] for k in ('e', 't', 'x', 'y', 'z', 'g', 'n', 's', 'b')}
        for (r, eid), pts in merged.items():
            if r != rn:
                continue
            begin = pts[0][0]
            keep = [p for i, p in enumerate(pts)
                    if (p[0] - begin) % 2 == 0 or i == len(pts) - 1]
            for (t, x, y, z, kind, sid) in keep:
                gc['e'].append(float(eid))
                gc['t'].append(float(t))
                gc['x'].append(x)
                gc['y'].append(y)
                gc['z'].append(z)
                gc['g'].append(sref(kind))
                gc['n'].append(sref(sid_name.get(sid)))
                gc['s'].append(sref(sid))
                gc['b'].append(float(begin))
        return {'n': len(gc['e']), 's': strings, 'c': pack_cols([
            ('e', gc['e'], 'f4'), ('t', gc['t'], 'f4'), ('x', gc['x'], 'f4'),
            ('y', gc['y'], 'f4'), ('z', gc['z'], 'f4'), ('g', gc['g'], 'i2'),
            ('n', gc['n'], 'i2'), ('s', gc['s'], 'i2'), ('b', gc['b'], 'f4')])}
    return for_round




# ---------------------------------------------------------------------------
# per-map conversion
# ---------------------------------------------------------------------------

def convert_map(folder, event_name, buy_label, diag):
    tb = load_tables(folder, diag)
    ticks = tb['ticks']
    if ticks.empty or tb['rounds'].empty:
        raise ValueError(f'{folder}: ticks/rounds table empty')
    name_tozsids, sid_name = build_roster(ticks)
    rec = IdRecover(name_tozsids)
    PT = PlayerSeries(ticks, sid_name)
    diag['has_balance_col'] = bool(PT.has_balance)
    diag['has_flash_cols'] = bool(PT.has_flash)
    segs = build_skeleton(tb['rounds'], diag)
    diag['rounds_in'] = int(len(tb['rounds']))
    diag['rounds_out'] = len(segs)
    if not segs:
        raise ValueError(f'{folder}: no valid rounds after guards')

    # --- normalize event tables: recover steamids, assign rounds by tick ---
    kills = rows_in(tb['kills'], segs) if not tb['kills'].empty else tb['kills']
    if not kills.empty:
        kills = kills.sort_values('tick', kind='mergesort').copy()
        kills['zvic'] = pd.array([sid_str(v) for v in kills['victim_steamid']], dtype=object)
        kills['zatk'] = pd.array([rec.recover(a, n) for a, n in
                                  zip(kills['attacker_steamid'], kills['attacker_name'])], dtype=object)
        kills['zast'] = pd.array([rec.recover(a, n) for a, n in
                                  zip(kills['assister_steamid'], kills['assister_name'])], dtype=object)
    diag['kills_in'] = int(len(kills))
    diag['sid_recovered_float'] = rec.ok
    diag['sid_unrecoverable'] = rec.unrecoverable

    dmgs = rows_in(tb['damages'], segs) if not tb['damages'].empty else tb['damages']
    if not dmgs.empty:
        dmgs = dmgs.sort_values('tick', kind='mergesort').copy()
        dmgs['zvic'] = pd.array([sid_str(v) for v in dmgs['victim_steamid']], dtype=object)
        dmgs['zatk'] = pd.array([rec.recover(a, n) for a, n in
                                 zip(dmgs['attacker_steamid'], dmgs['attacker_name'])], dtype=object)
    diag['sid_recovered_after_damages'] = rec.ok

    shots_df = rows_in(tb['shots'], segs) if not tb['shots'].empty else tb['shots']
    if not shots_df.empty:
        shots_df = shots_df.copy()
        shots_df['zsid'] = pd.array([sid_str(v) for v in shots_df['player_steamid']], dtype=object)

    bomb_df = rows_in(tb['bomb'], segs) if not tb['bomb'].empty else tb['bomb']
    if not bomb_df.empty:
        bomb_df = bomb_df.copy()
        bomb_df['zsid'] = pd.array([sid_str(v) for v in bomb_df['steamid']], dtype=object)

    smokes_df = rows_in(tb['smokes'], segs, 'start_tick') if not tb['smokes'].empty else tb['smokes']
    infernos_df = rows_in(tb['infernos'], segs, 'start_tick') if not tb['infernos'].empty else tb['infernos']

    # weapon display-name map: (sid, active_weapon entity value) -> name.
    # Sources: shots rows (player fires weapon X) and kills rows (the
    # attacker's kill weapon names attacker_active_weapon at that tick).
    wmap = {}
    if not shots_df.empty:
        for sid, aw, w in zip(shots_df['zsid'], shots_df['player_active_weapon'],
                              shots_df['weapon']):
            if sid is not None and isinstance(w, str):
                wmap[(sid, int(aw))] = WEAPON_DISPLAY.get(w, w.replace('weapon_', ''))
    if not kills.empty:
        for sid, aw, w in zip(kills['zatk'], kills['attacker_active_weapon'],
                              kills['weapon']):
            if sid is not None and isinstance(w, str) and pd.notna(aw):
                wmap.setdefault((sid, int(aw)),
                                WEAPON_DISPLAY.get('weapon_' + w, w))

    merged, raw_segs = build_grenade_segments(tb['grenades'], segs, sid_name, diag)
    diag['grenade_segments_raw'] = len(raw_segs)
    diag['grenade_entities_merged'] = len(merged)
    packed_grenades_for = build_packed_grenades(merged, sid_name)

    # ================= pass 1: per-round events =================
    rounds_mid = []
    for si, seg in enumerate(segs):
        rn = seg['round_number']
        st, fz, rend, et = seg['start'], seg['freeze_end'] or seg['start'], seg['end'], seg['end_tick']
        winnerzside = 'T' if seg['winner_team_num'] == 2 else 'CT'
        # start players / sides
        start_players = []
        side_map = {}
        for sid in PT.data:
            s = PT.sample_spawn(sid, st, fz)
            if s is None or s['_tick'] < st:
                continue
            # Entities whose spawn sample has no valid state (NaN
            # health/armor/equip) are not round participants — awpy
            # ticks can carry ghost rows (coaches/observers/standby
            # entities) with all-NaN state; production spawn records
            # always carry real state, so skip and count them.
            if any(v is None or v != v for v in
                   (s['health'], s['armor'], s['current_equip_value'])):
                diag['spawn_skipped_nan_state'] = \
                    diag.get('spawn_skipped_nan_state', 0) + 1
                continue
            side = s['side']
            side_map[sid] = side
            start_players.append({
                'steamid': sid, 'name': sid_name.get(sid), 'side': side,
                'health': int(s['health']), 'armor': int(s['armor']),
                'equipment_value': int(s['current_equip_value']),
                'money': int(s['balance']) if PT.has_balance and s.get('balance') is not None else None,
                'position': [float(s['X']), float(s['Y']), float(s['Z'])]})
        diag['start_players_min'] = min(diag.get('start_players_min', 99), len(start_players))

        k_r = kills[kills['zseg'] == si] if not kills.empty else kills
        d_r = dmgs[dmgs['zseg'] == si] if not dmgs.empty else dmgs
        # first hurt per (attacker, victim) over ALL hurt rows in round
        first_hurt = {}
        if not d_r.empty:
            for atk, vic, tk in zip(d_r['zatk'], d_r['zvic'], d_r['tick']):
                if atk is not None:
                    first_hurt.setdefault((atk, vic), int(tk))
        deaths = []
        kill_feed = []
        death_tick_of = {}
        killer_kills_so_far = Counter()
        if not k_r.empty:
            for row in k_r.itertuples():
                vid, kid = sid_or_none(row.zvic), sid_or_none(row.zatk)
                tk = int(row.tick)
                if vid is None:
                    continue
                death_tick_of[vid] = tk
                pre = PT.sample(vid, tk - 1) or PT.sample(vid, tk)
                cur = PT.sample(vid, tk) or pre
                vel = pre['velocity'] if pre else [0, 0, 0]
                wdisp = wmap.get((vid, int(row.victim_active_weapon))) \
                    if pd.notna(row.victim_active_weapon) else None
                deaths.append({
                    'tick': tk, 'steamid': vid, 'name': row.victim_name,
                    'origin': [float(cur['X']), float(cur['Y']), float(cur['Z'])] if cur
                              else [float(row.victim_X), float(row.victim_Y), float(row.victim_Z)],
                    'weapon': str(row.weapon), 'headshot': bool(row.headshot),
                    'bone': None, 'hitgroup': str(row.hitgroup),
                    'preDeath': {
                        'origin': [float(pre['X']), float(pre['Y']), float(pre['Z'])] if pre else [None, None, None],
                        'weapon': wdisp,
                        'yaw': float(pre['yaw']) if pre else None,
                        'pitch': float(pre['pitch']) if pre else None,
                        'velocity': vel, 'duckAmount': 0.0,
                        'airborne': bool(abs(vel[2]) > 200)}})
                if kid:
                    killer_kills_so_far[kid] += 1
                kpre = PT.sample(kid, tk) if kid else None
                ttd = ((tk - first_hurt[(kid, vid)]) / TICKRATE) \
                    if (kid and (kid, vid) in first_hurt and first_hurt[(kid, vid)] < tk) else 0.0
                if kid is None and str(row.weapon) == 'planted_c4':
                    diag['c4_deaths_unattributed'] = diag.get('c4_deaths_unattributed', 0) + 1
                kill_feed.append({
                    'tick': tk, 'killer_steamid': kid,
                    'killer': row.attacker_name if isinstance(row.attacker_name, str) else None,
                    'victim_steamid': vid, 'victim': row.victim_name,
                    'assister_steamid': sid_or_none(row.zast),
                    'assister': row.assister_name if isinstance(row.assister_name, str) else None,
                    'weapon': str(row.weapon), 'headshot': bool(row.headshot),
                    'time_to_death': ttd,
                    'killer_kills': killer_kills_so_far[kid] if kid else 0,
                    'victim_kills': killer_kills_so_far[vid],
                    'wallbang': bool(nz(row.penetrated) > 0),
                    'noscope': bool(row.noscope), 'smoke': bool(row.thrusmoke),
                    'attackerinair': bool(row.attackerinair),
                    'assistedflash': bool(row.assistedflash),
                    'killer_place_name': kpre['last_place_name'] if kpre else None,
                    'victim_place_name': pre['last_place_name'] if pre else None,
                    'x': float(pre['X']) if pre else None,
                    'y': float(pre['Y']) if pre else None,
                    'z': float(pre['Z']) if pre else None,
                    'killer_team': 'TERRORIST' if side_map.get(kid) == 'T' else ('CT' if side_map.get(kid) else None),
                    'victim_team': 'TERRORIST' if side_map.get(vid) == 'T' else ('CT' if side_map.get(vid) else None),
                    'killer_blind': bool(row.attackerblind),
                    'victim_blind': bool(pre is not None and PT.has_flash and nz(pre.get('flash_duration')) > 0)})
        # damage events: producer caliber (HP tracked over ALL hurt rows;
        # capped = min(engine raw, pre-hit HP); enemy-only output)
        damage_events = []
        hp_track = {}
        if not d_r.empty:
            for row in d_r.itertuples():
                vid = sid_or_none(row.zvic)
                if vid is None:
                    continue
                if vid not in hp_track:
                    s0 = PT.sample_spawn(vid, st, fz)
                    hp_track[vid] = int(s0['health']) if (s0 and s0['health'] == s0['health']) else 100
                raw = int(row.dmg_health)
                before = hp_track[vid]
                capped = min(raw, before)
                hp_track[vid] = max(0, before - raw)
                if hasattr(row, 'dmg_health_real') and int(row.dmg_health_real) != capped:
                    diag['dmg_cap_caliber_diff_vs_awpy_real'] = diag.get('dmg_capped_mismatch', 0) + 1
                atk = sid_or_none(row.zatk)
                if atk is None:
                    diag['world_dmg_rows'] = diag.get('world_dmg_rows', 0) + 1
                    continue
                if side_map.get(atk) is None or side_map.get(atk) == side_map.get(vid):
                    continue
                damage_events.append({
                    'tick': int(row.tick), 'attacker_steamid': atk,
                    'attacker_name': row.attacker_name, 'user_steamid': vid,
                    'user_name': row.victim_name, 'dmg_health': capped,
                    'raw_dmg_health': raw, 'health': int(row.health),
                    'user_health': before, 'weapon': str(row.weapon),
                    'hitgroup': str(row.hitgroup)})
        # shots
        shots = []
        if not shots_df.empty:
            s_r = shots_df[shots_df['zseg'] == si]
            shots = [{'tick': int(t), 'ownerSteamId': sid, 'weapon': str(w),
                      'silenced': bool(sl)}
                     for t, sid, w, sl in zip(s_r['tick'], s_r['zsid'],
                                              s_r['weapon'], s_r['silenced'])]
        # blasts from grenade segments (flash / he detonations)
        blasts = []
        for (grn, eid), pts in merged.items():
            if grn != rn:
                continue
            begin = pts[0][0]
            for kind, short, sev in (('flashbang', 'flash', 'flashbang_detonate'),
                                     ('he_grenade', 'he', 'hegrenade_detonate')):
                kp = [p for p in pts if p[4] == kind]
                if not kp:
                    continue
                lt, lx, ly, lz, _, lsid = kp[-1]
                blasts.append({'tick': int(lt), 'id': f'{short}:{eid}:{int(lt)}',
                               'kind': short, 'sourceEvent': sev,
                               'sourceEntityId': int(eid),
                               'origin': [float(lx), float(ly), float(lz)],
                               'ownerSteamId': lsid, 'throwTick': int(begin),
                               'flightDurationTicks': int(lt) - int(begin)})
        # bomb
        bomb_planted = bomb_defused = bomb_exploded = None
        planted_by = defused_by = None
        defused_with_kit = None
        plant_times = []
        defuse_times = []
        bomb_events = []
        if not bomb_df.empty:
            b_r = bomb_df[bomb_df['zseg'] == si]
            plants = b_r[b_r['event'] == 'plant']
            if len(plants):
                if len(plants) > 1:
                    diag['extra_plant_events'] = diag.get('extra_plant_events', 0) + len(plants) - 1
                brow = plants.iloc[0]
                planted_by = brow['zsid']
                ptk = int(brow['tick'])
                ps = PT.sample(planted_by, ptk) if planted_by else None
                place = ps['last_place_name'] if ps else ''
                if place == 'BombsiteA':
                    site = 0
                elif place == 'BombsiteB':
                    site = 1
                elif brow['bombsite'] == 'BombsiteA':
                    site = 0
                    diag['site_from_bomb_row'] = diag.get('site_from_bomb_row', 0) + 1
                elif brow['bombsite'] == 'BombsiteB':
                    site = 1
                    diag['site_from_bomb_row'] = diag.get('site_from_bomb_row', 0) + 1
                else:
                    site = 0
                bomb_planted = {'tick': ptk, 'site': site,
                                'native_place_name': place,
                                'x': float(ps['X']) if ps else None,
                                'y': float(ps['Y']) if ps else None,
                                'z': float(ps['Z']) if ps else None}
                plant_times = [ptk - 205]
            defs = b_r[b_r['event'] == 'defuse']
            if len(defs):
                drow = defs.iloc[0]
                defused_by = drow['zsid']
                bomb_defused = int(drow['tick'])
                if bomb_planted is not None and defused_by is not None:
                    defused_with_kit, dstart = infer_defuse_kit(
                        PT, defused_by, bomb_defused,
                        (bomb_planted['x'], bomb_planted['y']))
                    defuse_times = [dstart]
            elif seg['reason'] == 'bomb_defused':
                bomb_defused = int(rend)
                diag['defuse_tick_fallback'] = diag.get('defuse_tick_fallback', 0) + 1
            dets = b_r[b_r['event'] == 'detonate']
            if len(dets):
                etick = int(dets.iloc[0]['tick'])
                bomb_exploded = etick
                blasts.append({'tick': etick, 'id': f'c4:{etick}', 'kind': 'c4',
                               'sourceEvent': 'bomb_exploded', 'sourceEntityId': None,
                               'origin': [bomb_planted['x'], bomb_planted['y'], bomb_planted['z']]
                                         if bomb_planted else [None, None, None],
                               'ownerSteamId': planted_by, 'throwTick': None,
                               'flightDurationTicks': None})
            elif seg['reason'] == 'bomb_exploded':
                bomb_exploded = int(rend)
                diag['explode_tick_fallback'] = diag.get('explode_tick_fallback', 0) + 1
            # drop/pickup pairing (positions from the carrier's sample,
            # mirroring selfparse)
            open_drop = None
            dp_rows = [(int(t), 'd', s) for t, s in
                       zip(b_r[b_r['event'] == 'drop']['tick'], b_r[b_r['event'] == 'drop']['zsid'])]
            pk_rows = [(int(t), 'p', s) for t, s in
                       zip(b_r[b_r['event'] == 'pickup']['tick'], b_r[b_r['event'] == 'pickup']['zsid'])]
            for tk, typ, who in sorted(dp_rows + pk_rows):
                if typ == 'd':
                    if open_drop:
                        bomb_events.append(open_drop)
                    dp = PT.sample(who, tk) if who else None
                    open_drop = {'dropped_tick': tk,
                                 'x': float(dp['X']) if dp else None,
                                 'y': float(dp['Y']) if dp else None,
                                 'z': float(dp['Z']) if dp else None,
                                 'pickup_tick': None}
                elif open_drop is not None:
                    open_drop['pickup_tick'] = tk
                    bomb_events.append(open_drop)
                    open_drop = None
            if open_drop:
                bomb_events.append(open_drop)
        blasts.sort(key=lambda z: z['tick'])
        # effects (smokes / infernos, native start+end from awpy tables)
        effects = []
        if not smokes_df.empty:
            sm_r = smokes_df[smokes_df['zseg'] == si]
            for row in sm_r.itertuples():
                eid = int(row.entity_id)
                stk = int(row.start_tick)
                if pd.notna(row.end_tick):
                    exp = int(row.end_tick)
                else:
                    pts = merged.get((rn, eid))
                    exp = pts[-1][0] if pts else stk + 1412
                effects.append({'id': f'smoke:{eid}:{stk}', 'nativeStartTick': stk,
                                'nativeStartOrigin': [float(row.X), float(row.Y), float(row.Z)],
                                'startBasis': 'native-smoke-detonation',
                                'endEvidence': {'tick': exp, 'basis': 'native-expiry-entity'}})
        if not infernos_df.empty:
            in_r = infernos_df[infernos_df['zseg'] == si]
            for row in in_r.itertuples():
                eid = int(row.entity_id)
                stk = int(row.start_tick)
                exp = int(row.end_tick) if pd.notna(row.end_tick) else stk + 448
                effects.append({'id': f'inferno:{eid}:{stk}', 'nativeStartTick': stk,
                                'nativeStartOrigin': [float(row.X), float(row.Y), float(row.Z)],
                                'startBasis': 'native-inferno-startburn',
                                'endEvidence': {'tick': exp, 'basis': 'native-expiry-entity'}})
        # flashes (native path only when the parquet carries flash
        # columns; Part 7 does not -> empty, see README)
        flashes = []
        if PT.has_flash:
            for b in [x for x in blasts if x['kind'] == 'flash']:
                T = b['tick']
                if T < fz:
                    continue
                for sid in side_map:
                    s = PT.sample(sid, T)
                    if s is None or s['_tick'] != T:
                        continue
                    dur = nz(s.get('flash_duration'))
                    if dur > 0:
                        flashes.append({'steamid': sid, 'startTick': T,
                                        'duration': dur, 'endTick': T + dur * TICKRATE,
                                        'maxAlpha': int(nz(s.get('flash_max_alpha')))})
            flashes.sort(key=lambda z: (z['startTick'], z['steamid']))
        diag['flashes_out'] = diag.get('flashes_out', 0) + len(flashes)

        rounds_mid.append({
            'round_number': rn, 'start_tick': st, 'freeze_end_tick': fz,
            'round_end_tick': rend, 'end_tick': et,
            'winner_team_num': seg['winner_team_num'], 'winnerzside': winnerzside,
            'reason': seg['reason'], 'start_players': start_players,
            'side_map': side_map, 'deaths': deaths, 'kill_feed': kill_feed,
            'death_tick_of': death_tick_of, 'damage_events': damage_events,
            'shots': shots, 'blasts': blasts, 'effects': effects,
            'flashes': flashes, 'bomb_planted': bomb_planted,
            'bomb_defused': bomb_defused, 'bomb_exploded': bomb_exploded,
            'bomb_plant_times': plant_times, 'bomb_defuse_times': defuse_times,
            'bomb_planted_by': planted_by, 'bomb_defused_by': defused_by,
            'bomb_defused_with_kit': defused_with_kit, 'bomb_events': bomb_events})
    diag['kills_out'] = sum(len(r['kill_feed']) for r in rounds_mid)
    diag['deaths_out'] = sum(len(r['deaths']) for r in rounds_mid)

    # ================= pass 2: rs / packed / swing / assemble =================
    BANDS = [(0, '0-1000'), (1000, '1000-1700'), (1700, '1700-2700'),
             (2700, '2700-3550'), (3550, '3550-4700'), (4700, '4700+')]

    def band_name(v):
        name = BANDS[0][1]
        for lo, nm in BANDS:
            if v >= lo:
                name = nm
        return name

    rosterA = {sid for sid, sd in rounds_mid[0]['side_map'].items() if sd == 'T'}
    wins = {'A': 0, 'B': 0}
    players_acc = defaultdict(lambda: {'kills': 0, 'deaths': 0, 'assists': 0,
                                       'damage': 0.0, 'hs_kills': 0,
                                       'opener_kills': 0, 'opener_deaths': 0,
                                       'trades': 0, 'traded_deaths': 0,
                                       'kast_rounds': 0, 'rounds_played': 0,
                                       'round_stats': []})
    swing_events = []
    out_rounds = []
    for r in rounds_mid:
        rn = r['round_number']
        st = r['start_tick']
        fz = r['freeze_end_tick'] or st
        end = r['end_tick']
        side_map = r['side_map']
        kill_feed = r['kill_feed']
        deaths = r['deaths']
        t_roster = 'A' if any(sid in rosterA for sid, sd in side_map.items() if sd == 'T') else 'B'
        ct_roster = 'B' if t_roster == 'A' else 'A'
        t_score = wins[t_roster]
        ct_score = wins[ct_roster]
        # clutches
        alive = defaultdict(set)
        for sid, sd in side_map.items():
            alive[sd].add(sid)
        clutch_of = {}
        for dd in sorted(deaths, key=lambda z: z['tick']):
            vside = side_map.get(dd['steamid'])
            if vside and dd['steamid'] in alive[vside]:
                alive[vside].discard(dd['steamid'])
                for sd in ('T', 'CT'):
                    if len(alive[sd]) == 1:
                        last = next(iter(alive[sd]))
                        if last not in clutch_of:
                            clutch_of[last] = {
                                'tick': dd['tick'],
                                'opponent_count': len(alive['CT' if sd == 'T' else 'T']),
                                'has_won': bool(r['winnerzside'] == sd)}
        # trades
        traded = set()
        trade_credit = Counter()
        kf_sorted = sorted(kill_feed, key=lambda z: z['tick'])
        for i, kf in enumerate(kf_sorted):
            for kf2 in kf_sorted[i + 1:]:
                if kf2['tick'] - kf['tick'] > 5 * TICKRATE:
                    break
                if kf['killer_steamid'] and kf2['victim_steamid'] == kf['killer_steamid'] and \
                        side_map.get(kf2['killer_steamid']) == side_map.get(kf['victim_steamid']):
                    traded.add(i)
                    trade_credit[kf2['killer_steamid']] += 1
                    break
        # rs per player
        rs_byzsid = {}
        for sid in side_map:
            s_start = PT.sample_spawn(sid, st, fz)
            s_fz = PT.sample(sid, fz)
            eq = int(s_fz['current_equip_value']) if s_fz else 0
            if PT.has_balance and s_start and s_fz and \
                    s_start.get('balance') is not None and s_fz.get('balance') is not None:
                spent = int(s_start['balance']) - int(s_fz['balance'])
                rem = int(s_fz['balance'])
            else:
                spent = None
                rem = None
            kills = [{'tick': k['tick'], 'victim_steamid': k['victim_steamid'],
                      'victim_name': k['victim'], 'headshot': k['headshot'],
                      'time_to_death': k['time_to_death']}
                     for k in kill_feed if k['killer_steamid'] == sid
                     and side_map.get(k['victim_steamid']) != side_map.get(sid)]
            dmg = sum(de['dmg_health'] for de in r['damage_events']
                      if de['attacker_steamid'] == sid)
            assists = sum(1 for k in kill_feed if k['assister_steamid'] == sid
                          and side_map.get(k['killer_steamid']) != side_map.get(k['victim_steamid']))
            died = any(k['victim_steamid'] == sid and
                       side_map.get(k['killer_steamid']) != side_map.get(sid)
                       for k in kill_feed)
            rs = {'round_number': rn, 'equipment_value': eq,
                  'money_spent': spent, 'money_remaining': rem,
                  'damage': dmg, 'kills': kills, 'assists': assists,
                  'headshots': sum(1 for k in kills if k['headshot']),
                  'deaths': 1 if died else 0,
                  'clutches': [clutch_of[sid]] if sid in clutch_of else [],
                  'survival_tick_start': st,
                  'survival_tick_end': next(
                      (k['tick'] for k in kill_feed if k['victim_steamid'] == sid
                       and side_map.get(k['killer_steamid']) != side_map.get(sid)), end)}
            rs_byzsid[sid] = rs
            acc = players_acc[sid]
            acc['round_stats'].append(rs)
            acc['rounds_played'] += 1
            acc['kills'] += len(kills)
            acc['deaths'] += 1 if died else 0
            acc['assists'] += assists
            acc['damage'] += dmg
            acc['hs_kills'] += rs['headshots']
            is_traded = any(kf_sorted[i]['victim_steamid'] == sid and i in traded
                            for i in range(len(kf_sorted)))
            survived_credit = (sid not in r['death_tick_of']) and \
                (r['winnerzside'] == side_map.get(sid))
            if kills or assists or survived_credit or is_traded:
                acc['kast_rounds'] += 1
            if is_traded:
                acc['traded_deaths'] += 1
            acc['trades'] += trade_credit[sid]
        if kf_sorted:
            players_acc[kf_sorted[0]['killer_steamid']]['opener_kills'] += 1
            players_acc[kf_sorted[0]['victim_steamid']]['opener_deaths'] += 1
        # buy labels / equip sums
        eqT = [rs_byzsid[s]['equipment_value'] for s in side_map if side_map[s] == 'T']
        eqC = [rs_byzsid[s]['equipment_value'] for s in side_map if side_map[s] == 'CT']
        if PT.has_balance and buy_label is not None:
            lab = {}
            for side in ('T', 'CT'):
                eqs = [rs_byzsid[s]['equipment_value'] for s in side_map if side_map[s] == side]
                sps = [rs_byzsid[s]['money_spent'] for s in side_map if side_map[s] == side]
                rms = [rs_byzsid[s]['money_remaining'] for s in side_map if side_map[s] == side]
                lab[side] = buy_label(rn, eqs, sps, rms)
            round_type = f"CT: {lab['CT']} | T: {lab['T']}"
        else:
            round_type = None
        # packed players (4-tick grid + end + kill-tick extras)
        grid = list(range(st, end + 1, 4)) or [st]
        if grid[-1] != end:
            grid.append(end)
        sids = list(side_map.keys())
        sidx = {s: i for i, s in enumerate(sids)}
        emit = {g: set(sids) for g in grid}
        for k in kill_feed:
            s_ = emit.setdefault(k['tick'], set())
            if k['killer_steamid']:
                s_.add(k['killer_steamid'])
            s_.add(k['victim_steamid'])
        cols = {k: [] for k in ('e', 's', 'x', 'y', 'z', 'c', 'a', 'o', 'pi',
                                'fa', 'p', 'cv', 'q')}
        for g in sorted(emit):
            for sid in sorted(emit[g], key=lambda z: sidx.get(z, 99)):
                if sid not in sidx:
                    continue
                smp = PT.sample(sid, g)
                if smp is None or smp['_tick'] < st:
                    continue
                if smp['health'] is None or smp['health'] != smp['health']:
                    continue
                cols['e'].append(g)
                cols['s'].append(sidx[sid])
                cols['x'].append(float(smp['X']))
                cols['y'].append(float(smp['Y']))
                cols['z'].append(float(smp['Z']))
                cols['c'].append(int(smp['health']))
                cols['a'].append(int(smp['armor']))
                cols['o'].append(float(smp['yaw']))
                cols['pi'].append(float(smp['pitch']))
                cols['fa'].append(nz(smp.get('flash_max_alpha')) if PT.has_flash else 0.0)
                cols['p'].append(int(smp['balance']) if PT.has_balance and smp.get('balance') is not None else 0)
                cols['cv'].append(int(smp['current_equip_value']))
                if PT.has_balance:
                    if g <= fz:
                        q = max(0, int(PT.sample_spawn(sid, st, fz)['balance']) - int(smp['balance']))
                    else:
                        q = rs_byzsid[sid]['money_spent']
                    cols['q'].append(int(q))
                else:
                    cols['q'].append(0)
        packed_players = {'n': len(cols['e']), 's': sids, 'c': pack_cols([
            ('e', cols['e'], 'f4'), ('s', cols['s'], 'i2'), ('x', cols['x'], 'f4'),
            ('y', cols['y'], 'f4'), ('z', cols['z'], 'f4'), ('c', cols['c'], 'i2'),
            ('a', cols['a'], 'i2'), ('o', cols['o'], 'f4'), ('pi', cols['pi'], 'f4'),
            ('fa', cols['fa'], 'f4'), ('p', cols['p'], 'i2'),
            ('cv', cols['cv'], 'i2'), ('q', cols['q'], 'i2')])}
        packed_grenades = packed_grenades_for(rn)
        # swing events
        bandT = band_name(sum(eqT) / 5)
        bandC = band_name(sum(eqC) / 5)
        evs = []
        for k in kill_feed:
            evs.append({'type': 'kill', 'tick': k['tick'],
                        'actor_steamid': k['killer_steamid'], 'actor_name': k['killer'],
                        'actorzside': side_map.get(k['killer_steamid']),
                        'victim_steamid': k['victim_steamid']})
        if r['bomb_planted']:
            evs.append({'type': 'objective', 'tick': r['bomb_planted']['tick'],
                        'actor_steamid': r['bomb_planted_by'], 'actor_name': None,
                        'actorzside': side_map.get(r['bomb_planted_by']),
                        'victim_steamid': None})
        if r['bomb_exploded']:
            evs.append({'type': 'round_end', 'tick': end,
                        'actor_steamid': r['bomb_planted_by'], 'actor_name': None,
                        'actorzside': side_map.get(r['bomb_planted_by']),
                        'victim_steamid': None})
        evs.sort(key=lambda z: z['tick'])
        aliveT = aliveC = 5
        planted = False
        for e in evs:
            if e['type'] == 'kill':
                if side_map.get(e['victim_steamid']) == 'T':
                    aliveT -= 1
                else:
                    aliveC -= 1
            if e['type'] == 'objective':
                planted = True
            phase = 'planted' if planted else 'open'
            swing_events.append({'round_number': rn, 'tick': e['tick'],
                                 'type': e['type'],
                                 'actor_steamid': e['actor_steamid'],
                                 'actor_name': e['actor_name'],
                                 'actorzside': e['actorzside'],
                                 'state_key': f'{phase}:{aliveT}v{aliveC}:t{bandT}:ct{bandC}',
                                 't_win_before': None, 't_win_after': None,
                                 'planted': planted})
        wn = r['winner_team_num']
        out_rounds.append({
            'round_number': rn, 'start_tick': st, 'freeze_end_tick': fz,
            'round_end_tick': r['round_end_tick'], 'end_tick': end,
            'winner_team_num': wn,
            'round_result': {'winner': wn, 'reason': r['reason']},
            't_score': t_score, 'ct_score': ct_score, 'round_type': round_type,
            't_equip_value': sum(eqT), 'ct_equip_value': sum(eqC),
            'start_players': r['start_players'], 'deaths': deaths,
            'kill_feed': kill_feed, 'damage_events': r['damage_events'],
            'shots': r['shots'], 'blasts': r['blasts'], 'effects': r['effects'],
            'flashes': r['flashes'], 'bomb_planted': r['bomb_planted'],
            'bomb_defused': r['bomb_defused'], 'bomb_exploded': r['bomb_exploded'],
            'bomb_plant_times': r['bomb_plant_times'],
            'bomb_defuse_times': r['bomb_defuse_times'],
            'bomb_planted_by': r['bomb_planted_by'],
            'bomb_defused_by': r['bomb_defused_by'],
            'bomb_defused_with_kit': r['bomb_defused_with_kit'],
            'bomb_events': r['bomb_events'], 'fake_plants': [],
            'fake_defuses': [], 'kit_events': [],
            'packed_players': packed_players, 'packed_grenades': packed_grenades,
            'serverClock': {'tickRate': 64}})
        wins[t_roster if r['winnerzside'] == 'T' else ct_roster] += 1

    players_out = []
    r1zsides = rounds_mid[0]['side_map']
    for sid, acc in players_acc.items():
        players_out.append({
            'steamid': sid, 'name': sid_name.get(sid),
            'team_name': 'TERRORIST' if r1zsides.get(sid) == 'T' else 'CT',
            'kills': acc['kills'], 'deaths': acc['deaths'],
            'assists': acc['assists'], 'damage_total': int(acc['damage']),
            'headshot_kills': acc['hs_kills'],
            'rounds_played': acc['rounds_played'],
            'round_stats': acc['round_stats'],
            'approx_metrics': {
                'kast_pct': round(100.0 * acc['kast_rounds'] / acc['rounds_played'], 1)
                            if acc['rounds_played'] else None,
                'opener_kills': acc['opener_kills'],
                'opener_deaths': acc['opener_deaths'],
                'trades': acc['trades'], 'traded_deaths': acc['traded_deaths'],
                'rltv_rating_2_1': None, 'rltify_rating': None,
                'round_swing': None}})
    diag['swing_events'] = len(swing_events)
    diag['players'] = len(players_out)
    d = {'map': tb['header'].get('map_name'), 'event': event_name,
         'final_score': None, 'rounds': out_rounds,
         'match_stats': {'players': players_out,
                         'round_swing_events': swing_events}}
    return d, diag


# ---------------------------------------------------------------------------
# match folder discovery (incl. split-demo duplicate handling) + CLI
# ---------------------------------------------------------------------------

import re
import zipfile

MAP_FOLDER_RE = re.compile(r'^m(\d+)_de_([a-z0-9]+)$')


def find_map_folders(match_dir):
    """Returns {map_name: (m_number, folder)} keeping, per map, the
    folder with the most rounds. Duplicate same-map folders are the
    HLTV split-demo (-p1/-p2) artifact: in the audited sample (match
    2397596) the extra folder is a partial re-parse whose tick span is
    contained in the main folder's — merging would double-count, so
    the fragment is dropped and reported."""
    by_map = {}
    dropped = []
    for name in sorted(os.listdir(match_dir)):
        m = MAP_FOLDER_RE.match(name)
        if not m:
            continue
        folder = os.path.join(match_dir, name)
        rp = os.path.join(folder, 'rounds.parquet')
        n_rounds = -1
        if os.path.exists(rp):
            try:
                n_rounds = len(pd.read_parquet(rp, columns=['round_num']))
            except Exception:
                n_rounds = -1
        key = m.group(2)
        cand = (int(m.group(1)), folder, n_rounds)
        if key in by_map:
            prev = by_map[key]
            keep, drop = (cand, prev) if cand[2] > prev[2] else (prev, cand)
            by_map[key] = keep
            dropped.append({'folder': drop[1], 'rounds': drop[2],
                            'kept_folder': keep[1], 'kept_rounds': keep[2]})
        else:
            by_map[key] = cand
    return by_map, dropped


def extract_match_from_zip(zip_path, match_id, dest):
    """Extract one match's map folders from a Part zip into dest."""
    pat = re.compile(r'/(' + re.escape(str(match_id)) + r')/(m\d+_de_[a-z0-9]+)/')
    out_dir = os.path.join(dest, str(match_id))
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            m = pat.search(info.filename)
            if not m:
                continue
            target = os.path.join(out_dir, m.group(2),
                                  os.path.basename(info.filename))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(info) as src, open(target, 'wb') as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--match-dir', required=True,
                    help='extracted match dir (or a Part .zip with --match-id)')
    ap.add_argument('--match-id', required=True, help='HLTV match id, e.g. 2397599')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--event', default=None, help='event name stored in the pack')
    ap.add_argument('--maps', default=None,
                    help='comma-separated m-numbers to convert (default: all)')
    args = ap.parse_args()

    match_dir = args.match_dir
    if match_dir.endswith('.zip'):
        import tempfile
        tmp = tempfile.mkdtemp(prefix='awpy_zip_')
        match_dir = extract_match_from_zip(match_dir, args.match_id, tmp)
    by_map, dropped = find_map_folders(match_dir)
    if dropped:
        print('SPLIT-DEMO duplicate map folders dropped:', json.dumps(dropped, ensure_ascii=False))
    want = None
    if args.maps:
        want = {int(x) for x in args.maps.split(',')}
    buy_label = buy_label_factory()
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for map_name, (mnum, folder, _nr) in sorted(by_map.items(), key=lambda kv: kv[1][0]):
        if want is not None and mnum not in want:
            continue
        mid = f'hltv-{args.match_id}-m{mnum}'
        diag = {'mid': mid, 'map': map_name, 'source_folder': folder}
        print(f'--- converting {mid} ({folder})', flush=True)
        d, diag = convert_map(folder, args.event, buy_label, diag)
        out_path = os.path.join(args.out, f'{mid}-stats.msgpack.gz')
        with gzip.open(out_path, 'wb') as f:
            f.write(msgpack.packb(d, use_bin_type=True))
        with open(os.path.join(args.out, f'{mid}.diag.json'), 'w') as f:
            json.dump(diag, f, ensure_ascii=False, indent=1, default=str)
        results[mid] = diag
        print(f'WROTE {out_path} ({os.path.getsize(out_path)} bytes)')
        print('diag:', json.dumps(diag, ensure_ascii=False, default=str))
    return results


def infer_defuse_kit(PT, defuser_sid, defuse_tick, bomb_xy):
    """Verbatim port of selfparse_gen's kit inference (speed taken from
    the position-derived velocity): walk back from the defuse tick
    while the defuser is stationary (speed < 25 u/s) and within 220
    units (2D) of the bomb; stationary span >= 480 ticks => no-kit,
    else kit. Returns (with_kit, defuse_start_tick)."""
    walked = 0
    if defuser_sid is not None and bomb_xy is not None and \
            bomb_xy[0] is not None and bomb_xy[1] is not None:
        d = PT.data.get(defuser_sid)
        if d is not None:
            lo = bisect.bisect_left(d['tick'], max(0, defuse_tick - 720))
            hi = bisect.bisect_right(d['tick'], defuse_tick)
            j = hi - 1
            while j >= lo and int(d['tick'][j]) >= defuse_tick - 700:
                sp = math.hypot(nz(d['vx'][j]), nz(d['vy'][j]))
                dd = math.hypot(float(d['x'][j]) - bomb_xy[0],
                                float(d['y'][j]) - bomb_xy[1])
                if sp < 25 and dd < 220:
                    walked = defuse_tick - int(d['tick'][j])
                    j -= 1
                else:
                    break
    with_kit = bool(walked < 480)
    return with_kit, defuse_tick - (320 if with_kit else 640)


if __name__ == '__main__':
    main()
