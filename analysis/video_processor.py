"""
video_processor.py
Measures stroke mechanics from a clip using body tracking (MediaPipe pose):
finds each swing, locates its contact moment, and reads real joint angles
and body rotation there.

Every number this returns is a measurement off the tracked skeleton, in
plain units (degrees, or torso-lengths for heights so it doesn't depend on
the player's size or distance from the camera). When something can't be
measured — legs out of frame, only one serve in the clip — it comes back as
None and the score shows N/A instead of a guess.
"""

import math
import cv2
import numpy as np

from analysis.swing_analysis import (
    track_pose_detailed, _torso_len, MIN_VISIBILITY,
    NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
    L_HIP, R_HIP, L_ANKLE, R_ANKLE,
)

L_KNEE, R_KNEE = 25, 26

# Pose runs on ~15 frames/sec: plenty for joint angles at contact, and it
# keeps a 30-second clip affordable on a small server.
ANALYSIS_FPS = 15
MAX_SECONDS = 30.0
MIN_POSE_COVERAGE = 0.3
# A standing player is about this many torso lengths tall (head to feet).
BODY_TORSOS = 3.3
# Below this share of the frame's height, the player is too small for
# reliable measurements: the tracker loses the fast racquet wrist, and a
# camera that far away is usually also high up, which shortens heights.
SMALL_PLAYER = 0.33

NO_PLAYER_MSG = ("We couldn't find a player clearly in that video. Film from the side or "
                 "behind with your whole body in frame, in decent light, and try again.")
NO_SWING_MSG = ("We could see you, but couldn't find a swing in that clip. Make sure the "
                "video includes the full stroke, from backswing through follow-through.")
UNREADABLE_MSG = "We couldn't read that video file. Try an MP4 or MOV under 30 seconds."


def _angle(a, b, c):
    """Angle ABC in degrees (works for 2D or 3D points)."""
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return None
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0)))


def _visible(pose, *idxs):
    return all(pose[i][2] >= MIN_VISIBILITY for i in idxs)


def _yaw(world, left, right):
    """Direction (degrees) the line between two joints faces, seen from
    above — the shoulder line's yaw changing is the shoulders turning."""
    v = world[right] - world[left]
    return math.degrees(math.atan2(v[2], v[0]))


# Fastest plausible change in a body line's direction between two samples
# ~1/15 s apart. Faster "turns" are MediaPipe's depth estimate flipping the
# skeleton front-to-back for a frame, not the player rotating.
MAX_YAW_STEP = 60.0


def _rotation_track(yaws):
    """Unwraps a yaw series into a continuous turn, dropping samples that
    jump implausibly far from the last good one. Returns the cleaned
    series (degrees)."""
    out = []
    for y in yaws:
        if not out:
            out.append(y)
            continue
        step = ((y - out[-1]) + 180) % 360 - 180
        if abs(step) <= MAX_YAW_STEP:
            out.append(out[-1] + step)
    return out


def _robust_range(xs):
    # 5th-95th percentile spread, so one bad frame can't define the turn.
    return float(np.percentile(xs, 95) - np.percentile(xs, 5)) if len(xs) >= 3 else None


def _find_peaks(times, values, min_value, min_gap):
    """Local maxima above min_value, at least min_gap seconds apart
    (keeping the bigger peak when two are close)."""
    peaks = []
    for i in range(1, len(values) - 1):
        if values[i] >= min_value and values[i] >= values[i - 1] and values[i] >= values[i + 1]:
            if peaks and times[i] - times[peaks[-1]] < min_gap:
                if values[i] > values[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    return peaks


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 1) if xs else None


def _mean_fine(xs):
    # For fractions of a torso length or 0-1 shares, where one decimal
    # would round the measurement away.
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def _wrist_height(pose, w, torso):
    """How far a wrist is above the nose, in torso lengths (None if unseen)."""
    return (pose[NOSE][1] - pose[w][1]) / torso if _visible(pose, NOSE, w) else None


def _higher_wrist(pose):
    return R_WRIST if pose[R_WRIST][1] <= pose[L_WRIST][1] else L_WRIST


def _top_height(pose, torso):
    hs = [h for h in (_wrist_height(pose, R_WRIST, torso), _wrist_height(pose, L_WRIST, torso)) if h is not None]
    return max(hs) if hs else None


# A hand this far above the nose (torso lengths) is "up": the toss or the
# racquet reaching for the ball.
HAND_UP = 0.3


def _serve_contacts(poses, tracked, t, torso):
    """Contact frame of each serve, and whether it's confirmed: (frame,
    toss wrist label or None).

    In each stretch of frames with a hand up above the head, the hand that
    goes up first is the toss. Contact is the other hand's highest point
    once it's the higher one, in the stretch or just after it: that is
    confirmed. A tossing hand held up looks just like a racquet hand at
    contact in a single frame, so without that hand-over (the tracker lost
    the blurred racquet arm) the stretch's last high point is kept for the
    scores but not confirmed, and no stage of it is shown as contact."""
    ups = [i for i in tracked if (_top_height(poses[i], torso) or -1) >= HAND_UP]
    stretches = []
    for i in ups:
        # A short dropout (a blurred or missed frame) doesn't end a stretch.
        if stretches and t[i] - t[stretches[-1][-1]] <= 0.35:
            stretches[-1].append(i)
        else:
            stretches.append([i])
    contacts = []
    for s in stretches:
        first = s[:max(2, round(len(s) * 0.6))]
        votes = [_higher_wrist(poses[i]) for i in first]
        toss = max(set(votes), key=votes.count)
        racquet = L_WRIST if toss == R_WRIST else R_WRIST
        found = None
        if votes.count(toss) > len(votes) / 2:
            hand_over = [i for i in tracked if t[s[0]] < t[i] <= t[s[-1]] + 0.35 and i not in first
                         and _higher_wrist(poses[i]) == racquet
                         and (_wrist_height(poses[i], racquet, torso) or -1) >= 0.5]
            if hand_over:
                found = (max(hand_over, key=lambda i: _wrist_height(poses[i], racquet, torso)), toss)
        if found is None:
            end = [i for i in s if t[i] >= t[s[-1]] - 0.3]
            c = max(end, key=lambda i: _top_height(poses[i], torso))
            if _top_height(poses[c], torso) < 0.5:
                continue
            found = (c, None)
        # Two serves at least 1.5 s apart; closer stretches are one serve
        # (a confirmed contact wins over an unconfirmed one).
        if contacts and t[found[0]] - t[contacts[-1][0]] < 1.5:
            if found[1] or not contacts[-1][1]:
                contacts[-1] = found
        else:
            contacts.append(found)
    return contacts


def _knee(pose, world, hp, kn, an):
    if not _visible(pose, hp, kn, an):
        return None
    pts = world if world is not None else pose[:, :2]
    return _angle(pts[hp], pts[kn], pts[an])


def _mean_knee(pose, world):
    ks = [k for k in (_knee(pose, world, L_HIP, L_KNEE, L_ANKLE), _knee(pose, world, R_HIP, R_KNEE, R_ANKLE)) if k is not None]
    return sum(ks) / len(ks) if ks else None


# The serve, stage by stage, in order (the way coaches break it down).
# 'trophy' is the loading phase and 'contact' is impact, the two stages
# TennisAC compared first.
SERVE_STAGES = ('initial', 'transfer1', 'toss', 'pre_extension', 'trophy', 'drive', 'contact', 'decel', 'recovery')


def _serve_stages(poses, worlds, tracked, t, torso, c, toss_w):
    """The frame of each stage of one serve whose contact (c) is confirmed
    and whose toss hand is known. A stage is left out when the video
    doesn't clearly show it (the clip starts after it, or two stages land
    on the same frame), rather than guessed.

      initial:       standing set before the motion starts, hands low
      transfer1:     weight rocking back as the arms drop (first weight
                     transfer), before the toss arm lifts
      toss:          toss arm passing the shoulders on its way up, weight
                     moving forward (second weight transfer and toss)
      pre_extension: toss arm reaching full extension
      trophy:        loading phase, the deepest knee bend with the toss
                     arm still up
      drive:         motion towards the ball, halfway from the load to
                     contact
      contact:       impact
      decel:         deceleration, about 0.2 s after contact
      recovery:      landed in a balanced, wide base, ready for the next
                     shot (the +1)"""
    racquet = L_WRIST if toss_w == R_WRIST else R_WRIST

    def between(t0, t1):
        return [i for i in tracked if t0 <= t[i] <= t1]

    def h(i, w):
        return _wrist_height(poses[i], w, torso)

    st = {'contact': c}
    # Toss peak: the toss hand's highest point before the swing up.
    up = [i for i in between(t[c] - 1.5, t[c] - 0.2) if (h(i, toss_w) or -9) >= HAND_UP]
    if not up:
        return st
    peak = max(up, key=lambda i: h(i, toss_w))
    # Release: back from the peak while the toss hand is above the
    # shoulders (a single missed frame doesn't end it).
    rel, miss = peak, 0
    for i in reversed(between(t[peak] - 1.0, t[peak])):
        if (h(i, toss_w) or -9) >= -0.3:
            rel, miss = i, 0
        else:
            miss += 1
            if miss > 1:
                break
    # Full extension: first frame at 80% of the toss's peak height.
    full = next(i for i in between(t[rel], t[peak]) if (h(i, toss_w) or -9) >= 0.8 * h(peak, toss_w))
    # Loading: deepest knee bend while the toss arm is still up.
    load = [i for i in between(t[peak] - 0.3, t[c] - 0.2) if i >= full and (h(i, toss_w) or -9) >= HAND_UP
            and _mean_knee(poses[i], worlds[i]) is not None]
    trophy = min(load, key=lambda i: _mean_knee(poses[i], worlds[i])) if load else peak
    st['trophy'] = trophy
    if rel < full < trophy:
        st['pre_extension'] = full
    if rel < trophy:
        st['toss'] = rel
    drive = [i for i in tracked if trophy < i < c]
    if drive:
        mid = (t[trophy] + t[c]) / 2
        st['drive'] = min(drive, key=lambda i: abs(t[i] - mid))
    decel = between(t[c] + 0.1, t[c] + 0.35)
    if decel:
        st['decel'] = min(decel, key=lambda i: abs(t[i] - t[c] - 0.2))

    # Recovery: the first frame, after landing, in a base at least as wide
    # as the shoulders with the knees bent.
    def wide(i):
        p, w = poses[i], worlds[i]
        if not _visible(p, L_ANKLE, R_ANKLE, L_SHOULDER, R_SHOULDER):
            return False
        pts = w if w is not None else p[:, :2]
        feet = np.linalg.norm(pts[L_ANKLE] - pts[R_ANKLE])
        return feet >= np.linalg.norm(pts[L_SHOULDER] - pts[R_SHOULDER])
    ready = [i for i in between(t[c] + 0.5, t[c] + 2.0) if wide(i) and (_mean_knee(poses[i], worlds[i]) or 180) <= 165]
    if ready:
        st['recovery'] = ready[0]

    # Before the toss: the set position is the frame with the hands lowest
    # and closest together; the first weight transfer comes after it.
    before = [i for i in between(t[rel] - 2.5, t[rel] - 0.4)
              if _visible(poses[i], L_WRIST, R_WRIST) and max(h(i, L_WRIST), h(i, R_WRIST)) < -0.5]
    if before:
        initial = min(before, key=lambda i: np.linalg.norm(poses[i][L_WRIST][:2] - poses[i][R_WRIST][:2]))
        st['initial'] = initial
        gap = [i for i in tracked if initial < i < rel and t[i] <= t[rel] - 0.1]
        if gap:
            # Weight back: the hips farthest from the way the player moves
            # into the court (side-on). Filmed from behind that's barely
            # visible, so then halfway between set and toss.
            def hip_x(i):
                p = poses[i]
                return (p[L_HIP][0] + p[R_HIP][0]) / 2 / torso
            forward = hip_x(c) - hip_x(initial)
            if abs(forward) >= 0.15:
                st['transfer1'] = min(gap, key=lambda i: hip_x(i) * np.sign(forward))
            else:
                st['transfer1'] = gap[len(gap) // 2]
    return st


def process_video(video_path, shot_type='serve', dominant_hand=None):
    cap = cv2.VideoCapture(video_path)
    opened = cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, first = cap.read() if opened else (False, None)
    cap.release()
    # From a decoded frame, not the file's header: phone videos are often
    # stored sideways with a rotate flag, and frames come out upright.
    frame_h = first.shape[0] if ok else 0
    if not opened or not ok or fps <= 0:
        return {"error": "unreadable", "error_message": UNREADABLE_MSG}
    duration = total_frames / fps if total_frames else 0

    stride = max(1, round(fps / ANALYSIS_FPS))
    poses, worlds, fps = track_pose_detailed(video_path, max_seconds=MAX_SECONDS, stride=stride)
    if poses is None:
        return {"error": "pose_unavailable",
                "error_message": "Analysis is temporarily unavailable on the server. Please try again shortly."}

    sampled = [i for i in range(len(poses)) if i % stride == 0]
    tracked = [i for i in sampled if poses[i] is not None]
    coverage = len(tracked) / len(sampled) if sampled else 0
    if len(tracked) < 6 or coverage < MIN_POSE_COVERAGE:
        return {"error": "no_player", "error_message": NO_PLAYER_MSG}

    torso = float(np.median([_torso_len(poses[i]) for i in tracked]))
    if torso < 5:
        return {"error": "no_player", "error_message": NO_PLAYER_MSG}
    # How much of the frame's height the player fills (0-1).
    player_size = min(1.0, torso * BODY_TORSOS / frame_h) if frame_h else None
    t = {i: i / fps for i in tracked}

    # --- Hitting hand: from the profile when we have it, otherwise the
    # wrist that moves fastest over the clip.
    def wrist_speeds(w):
        sp = {}
        for a, b in zip(tracked, tracked[1:]):
            if b - a > 3 * stride or not _visible(poses[a], w) or not _visible(poses[b], w):
                continue
            d = np.linalg.norm(poses[b][w][:2] - poses[a][w][:2]) / torso
            sp[b] = d / (t[b] - t[a])
        return sp

    if dominant_hand in ('Right', 'Left'):
        hit = R_WRIST if dominant_hand == 'Right' else L_WRIST
    else:
        r_sp, l_sp = wrist_speeds(R_WRIST), wrist_speeds(L_WRIST)
        r95 = np.percentile(list(r_sp.values()), 95) if r_sp else 0
        l95 = np.percentile(list(l_sp.values()), 95) if l_sp else 0
        hit = R_WRIST if r95 >= l95 else L_WRIST
    toss = L_WRIST if hit == R_WRIST else R_WRIST
    side = 'R' if hit == R_WRIST else 'L'
    shoulder, elbow = (R_SHOULDER, R_ELBOW) if side == 'R' else (L_SHOULDER, L_ELBOW)

    # --- Find each swing's contact moment.
    if shot_type == 'serve':
        # Serve contact: the end of the stretch where a hand is up above the
        # head. The toss arm goes up first (the trophy position), then the
        # racquet hand takes over and peaks at contact, then everything
        # drops. Read off whichever wrist is higher, not the left/right
        # labels: filmed from behind, the tracker often swaps them, and
        # the toss hand's peak would pass for contact.
        found = _serve_contacts(poses, tracked, t, torso)
        contacts = [c for c, _ in found]
        toss_at = dict(found)
        if contacts:
            # The hitting wrist's label is the one up at contact.
            votes = [_higher_wrist(poses[c]) for c in contacts]
            hit = max(set(votes), key=votes.count)
            toss = L_WRIST if hit == R_WRIST else R_WRIST
            side = 'R' if hit == R_WRIST else 'L'
            shoulder, elbow = (R_SHOULDER, R_ELBOW) if side == 'R' else (L_SHOULDER, L_ELBOW)
    else:
        # Groundstrokes: contact sits at the hand's peak speed.
        sp = wrist_speeds(hit)
        idx = sorted(sp)
        vals = [sp[i] for i in idx]
        peaks = _find_peaks([t[i] for i in idx], vals, min_value=4.0, min_gap=0.8)
        contacts = [idx[p] for p in peaks]
        if not contacts and vals and max(vals) > 2.0:
            contacts = [idx[int(np.argmax(vals))]]
    if not contacts:
        return {"error": "no_swing", "error_message": NO_SWING_MSG}

    def frames_between(t0, t1):
        return [i for i in tracked if t0 <= t[i] <= t1]

    per_swing = []
    for c in contacts:
        p = poses[c]
        wld = worlds[c]
        hip_mid = (p[L_HIP][:2] + p[R_HIP][:2]) / 2
        m = {}

        # Contact height: hitting hand above the hips, in torso lengths.
        if _visible(p, hit, L_HIP, R_HIP):
            m['contact_height'] = (hip_mid[1] - p[hit][1]) / torso

        # Arm extension: elbow angle at contact (3D when available, since
        # a 2D angle shrinks when the arm points toward the camera).
        if _visible(p, shoulder, elbow, hit):
            pts = wld if wld is not None else p[:, :2]
            m['elbow_angle'] = _angle(pts[shoulder], pts[elbow], pts[hit])

        # Knee bend: deepest knee angle while loading, before contact.
        load = frames_between(t[c] - 1.0, t[c]) if shot_type == 'serve' else frames_between(t[c] - 0.6, t[c] + 0.1)
        knees = []
        for i in load:
            q, wq = poses[i], worlds[i]
            pts = wq if wq is not None else q[:, :2]
            for hp, kn, an in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
                if _visible(q, hp, kn, an):
                    a = _angle(pts[hp], pts[kn], pts[an])
                    if a is not None:
                        knees.append(a)
        if len(knees) >= 2:
            # Near-lowest rather than the single lowest reading, so one
            # glitchy frame can't invent a deep knee bend.
            m['knee_angle'] = float(np.percentile(knees, 10))

        # Rotation through the swing, from the 3D skeleton: how far the
        # shoulder line turns, and the max gap between shoulder and hip
        # turn (hip-shoulder separation — the "coil").
        win = [i for i in frames_between(t[c] - 1.0, t[c] + 0.3) if worlds[i] is not None
               and _visible(poses[i], L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)]
        if len(win) >= 4:
            sh = _rotation_track([_yaw(worlds[i], L_SHOULDER, R_SHOULDER) for i in win])
            rot = _robust_range(sh)
            # A real stroke turns the shoulders well under 180°; more than
            # that means the tracking was unstable on this swing.
            if rot is not None and len(sh) >= 0.7 * len(win) and rot <= 180:
                m['shoulder_rotation'] = rot
            seps = []
            for i in win:
                d = abs(((_yaw(worlds[i], L_SHOULDER, R_SHOULDER) - _yaw(worlds[i], L_HIP, R_HIP)) + 180) % 360 - 180)
                # Shoulders and hips facing 90°+ apart isn't anatomically
                # possible; it's a mirrored frame.
                if d <= 80:
                    seps.append(d)
            if len(seps) >= 3:
                m['separation'] = float(np.percentile(seps, 90))

        # Serve toss: where the tossing hand peaks, relative to the hips.
        if shot_type == 'serve':
            # The highest hand well before contact is the toss arm (by
            # height, not label, as with contact). Ending 0.3 s before
            # contact keeps the racquet hand's swing up out of it.
            tw = [i for i in frames_between(t[c] - 1.5, t[c] - 0.3)
                  if _visible(poses[i], L_HIP, R_HIP) and (_top_height(poses[i], torso) or -1) >= HAND_UP]
            if tw:
                top = max(tw, key=lambda i: _top_height(poses[i], torso))
                up_hand = _higher_wrist(poses[top])
                r_sh, r_el = (L_SHOULDER, L_ELBOW) if up_hand == R_WRIST else (R_SHOULDER, R_ELBOW)
                m['trophy_frame'] = top
                m['trophy_hand'] = 'Left' if up_hand == R_WRIST else 'Right'
                hm = (poses[top][L_HIP][:2] + poses[top][R_HIP][:2]) / 2
                m['toss_x'] = (poses[top][up_hand][0] - hm[0]) / torso

                # Trophy position: the toss arm's peak is when the hitting
                # arm should be loaded, elbow at or above the shoulder.
                # Highest elbow in a short window around it, before the
                # racquet drop and swing up (when the elbow rises anyway).
                trophy = [i for i in frames_between(t[top] - 0.15, min(t[top] + 0.15, t[c] - 0.2))
                          if _visible(poses[i], r_sh, r_el)]
                if trophy:
                    m['trophy_elbow'] = max((poses[i][r_sh][1] - poses[i][r_el][1]) / torso for i in trophy)

        # Head stability: how far the head moves relative to the shoulders
        # in the instant around contact.
        heads = []
        # Kept tight (about 3 samples): on the serve the head is already
        # up before this, and that lift isn't the head moving at contact.
        for i in frames_between(t[c] - 0.14, t[c] + 0.14):
            q = poses[i]
            if _visible(q, NOSE, L_SHOULDER, R_SHOULDER):
                heads.append((q[NOSE][:2] - (q[L_SHOULDER][:2] + q[R_SHOULDER][:2]) / 2) / torso)
        if len(heads) >= 3:
            heads = np.array(heads)
            m['head_move'] = float(np.max(np.linalg.norm(heads - heads.mean(axis=0), axis=1)))

        # Balance after contact (the serve's landing): share of frames where
        # the hips stay over the feet and the torso isn't leaning hard.
        after = frames_between(t[c] + 0.3, t[c] + 1.2) if shot_type == 'serve' else frames_between(t[c] + 0.15, t[c] + 0.7)
        # Landing a serve you're still moving forward into the court, so a
        # bit more lean is normal than holding a groundstroke finish.
        max_lean = 40 if shot_type == 'serve' else 30
        steady = []
        for i in after:
            q = poses[i]
            if not _visible(q, L_HIP, R_HIP, L_ANKLE, R_ANKLE, L_SHOULDER, R_SHOULDER):
                continue
            hm = (q[L_HIP][:2] + q[R_HIP][:2]) / 2
            sm = (q[L_SHOULDER][:2] + q[R_SHOULDER][:2]) / 2
            lo, hi = sorted((q[L_ANKLE][0], q[R_ANKLE][0]))
            outside = max(lo - hm[0], hm[0] - hi, 0) / torso
            lean = math.degrees(math.atan2(abs(sm[0] - hm[0]), max(hm[1] - sm[1], 1e-6)))
            steady.append(outside < 0.15 and lean < max_lean)
        if len(steady) >= 2:
            m['balance'] = sum(steady) / len(steady)

        # Follow-through: how high the hitting hand finishes above the
        # shoulders after contact (groundstrokes finish over the shoulder).
        if shot_type != 'serve':
            fin = [(((poses[i][L_SHOULDER][1] + poses[i][R_SHOULDER][1]) / 2) - poses[i][hit][1]) / torso
                   for i in frames_between(t[c], t[c] + 0.6) if _visible(poses[i], hit, L_SHOULDER, R_SHOULDER)]
            if len(fin) >= 2:
                m['finish_height'] = max(fin)
        m['frame'] = c
        if shot_type == 'serve' and toss_at.get(c):
            m['stages'] = _serve_stages(poses, worlds, tracked, t, torso, c, toss_at[c])
            m['racquet_hand'] = 'Left' if toss_at[c] == R_WRIST else 'Right'
        # Groundstroke finish: where the racquet hand ends up highest
        # after contact.
        if shot_type != 'serve':
            fin_frames = [i for i in frames_between(t[c] + 0.1, t[c] + 0.7) if _visible(poses[i], hit)]
            if fin_frames:
                m['finish_frame'] = min(fin_frames, key=lambda i: poses[i][hit][1])
        per_swing.append(m)

    def all_of(key):
        return [s[key] for s in per_swing if s.get(key) is not None]

    # The swing shown in "You vs the pros": the one with the middle contact
    # height, so the picture is the player's typical swing, not their best
    # or worst.
    with_height = sorted((s for s in per_swing if s.get('contact_height') is not None), key=lambda s: s['contact_height'])
    key = with_height[len(with_height) // 2] if with_height else per_swing[0]
    hand = 'Right' if side == 'R' else 'Left'
    if shot_type == 'serve':
        # Each stage of a serve whose contact is confirmed (the one showing
        # the most stages), with the racquet arm's label in that serve.
        staged = [s for s in per_swing if s.get('stages')]
        key = max(staged, key=lambda s: len(s['stages'])) if staged else None
        frames = key['stages'] if key else {}
        hand = key['racquet_hand'] if key else hand
    else:
        frames = {'contact': key.get('frame'), 'finish': key.get('finish_frame')}
    # Each moment of that swing that "You vs the pros" can show.
    key_moments = {}
    for moment, frame in frames.items():
        if frame is not None and poses[frame] is not None:
            key_moments[moment] = {'frame': frame, 'hand': hand, 'pose': poses[frame].tolist(),
                                   'world': worlds[frame].tolist() if worlds[frame] is not None else None}

    toss_xs = all_of('toss_x')
    toss_std = round(float(np.std(toss_xs)), 3) if len(toss_xs) >= 2 else None
    elbows = all_of('elbow_angle')

    return {
        "shot_type":            shot_type,
        "frames_analyzed":      len(tracked),
        "duration_sec":         round(duration, 2),
        "swings_detected":      len(contacts),
        "contact_times":        [round(t[c], 2) for c in contacts],
        "pose_coverage":        round(coverage, 2),
        "hitting_hand":         'Right' if side == 'R' else 'Left',
        # The contact moment drawn next to a pro: frame number, and the
        # tracked body there (pixels, and 3D when available).
        "key_moments":          key_moments,
        # Share of the frame's height the player fills, and whether that's
        # too small to trust the measurements (see SMALL_PLAYER).
        "player_size":          round(player_size, 2) if player_size is not None else None,
        "far_camera":           player_size is not None and player_size < SMALL_PLAYER,
        # Heights in torso lengths above the hips.
        "contact_height_score": _mean(all_of('contact_height')),
        "contact_height_avg":   _mean(all_of('contact_height')),
        # Angles in degrees.
        "arm_extension_avg":    _mean(elbows),
        "arm_extension_max":    round(max(elbows), 1) if elbows else None,
        "knee_bend_avg":        _mean(all_of('knee_angle')),
        "shoulder_angle_avg":   _mean(all_of('shoulder_rotation')),
        "trunk_rotation_avg":   _mean(all_of('shoulder_rotation')),
        "hip_shoulder_separation": _mean(all_of('separation')),
        # Spread of the toss across serves, in torso lengths (needs 2+ serves).
        "toss_consistency_std": toss_std,
        # Elbow above (+) or below (-) the shoulder at the trophy position,
        # and the hand's highest point above the shoulders after contact,
        # both in torso lengths.
        "trophy_elbow_avg":     _mean_fine(all_of('trophy_elbow')),
        "follow_through_avg":   _mean_fine(all_of('finish_height')),
        # Head movement around contact (torso lengths) and share of
        # balanced frames after contact (0-1).
        "head_movement_avg":    _mean_fine(all_of('head_move')),
        "balance_after_avg":    _mean_fine(all_of('balance')),
    }
