"""
progress.py
How a player's technique has changed over time, per shot, measured the
same way every time so the numbers mean something:

- Starting level = the average of the player's first few analyses of
  that shot, and "now" = the average of their latest few (up to 3 each,
  never overlapping). Averaging smooths out one good or bad clip.
- A change under MEANINGFUL_CHANGE points is called "about the same":
  filming angle, lighting and an off day move a single score by that much.
- Phases are compared the same way, each from the analyses that measured it.
- If the scoring rules changed between the start and now (a different
  scoring version), that's flagged, since part of the change may be the
  rules rather than the player.
"""
from analysis.pose_analysis import build_phases

WINDOW = 3
MEANINGFUL_CHANGE = 5
SHOT_ORDER = ('serve', 'forehand', 'backhand', 'rally')


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


def _verdict(change):
    if change is None:
        return None
    if change >= MEANINGFUL_CHANGE:
        return 'improved'
    if change <= -MEANINGFUL_CHANGE:
        return 'dropped'
    return 'same'


def _shot_progress(shot_type, items):
    """items: this shot's analyses, oldest first, each with overall_score,
    scores, created_at and scoring_version."""
    n = len(items)
    points = [{'id': a['id'], 'date': a['created_at'].strftime('%b %-d, %Y'),
               'ts': a['created_at'].isoformat(), 'score': round(a['overall_score']),
               'label': a.get('overall_label')} for a in items]
    out = {'shot_type': shot_type, 'count': n, 'points': points, 'window': 0,
           'start': None, 'now': None, 'change': None, 'verdict': None, 'phases': [],
           'version_changed': False}
    if n < 2:
        return out

    k = min(WINDOW, n // 2)
    first, last = items[:k], items[-k:]
    start = _mean(a['overall_score'] for a in first)
    now = _mean(a['overall_score'] for a in last)
    change = round(now - start, 1)
    out.update(window=k, start=start, now=now, change=change, verdict=_verdict(change),
               start_dates=(first[0]['created_at'], first[-1]['created_at']),
               now_dates=(last[0]['created_at'], last[-1]['created_at']),
               version_changed={a.get('scoring_version') for a in first} != {a.get('scoring_version') for a in last})

    # Phase by phase, like for like.
    phase_runs = [build_phases(shot_type, a['scores']) for a in items]
    phases = []
    for i, p in enumerate(phase_runs[-1]):
        p_start = _mean(run[i]['score'] for run in phase_runs[:k])
        p_now = _mean(run[i]['score'] for run in phase_runs[-k:])
        if p_start is None or p_now is None:
            continue
        p_change = round(p_now - p_start, 1)
        phases.append({'number': p['number'], 'name': p['name'], 'start': p_start, 'now': p_now,
                       'change': p_change, 'verdict': _verdict(p_change)})
    out['phases'] = sorted(phases, key=lambda p: -p['change'])
    return out


def progress_summary(history):
    """Per-shot progress from a player's history (as load_history returns
    it, newest first). Shots with the most analyses come first."""
    by_shot = {}
    for a in reversed(history):
        if a.get('overall_score') is not None and a.get('shot_type') in SHOT_ORDER:
            by_shot.setdefault(a['shot_type'], []).append(a)
    shots = [_shot_progress(s, by_shot[s]) for s in SHOT_ORDER if s in by_shot]
    return sorted(shots, key=lambda s: -s['count'])
