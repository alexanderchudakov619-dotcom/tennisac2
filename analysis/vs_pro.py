"""
vs_pro.py
"You vs the pros" (a TennisAC Ace feature): the player's own frame at
contact next to a real photo of a pro at the same moment, both measured
the same way and marked with numbered callouts (green = tour-level,
red = something to fix).

The pro photos come from the admin's library, each with the tournament,
date, photographer, source and a license that allows this use. Nothing
here is made up: every callout is measured off the picture it's drawn
on, and angles are given as "about" (rounded to 5°), since a single 2D
picture can't be exact to the degree.
"""
import math

import cv2
import numpy as np

from analysis.swing_analysis import (_torso_len, NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
                                     L_WRIST, R_WRIST, L_HIP, R_HIP, L_ANKLE, R_ANKLE)

L_KNEE, R_KNEE = 25, 26
VS_SHOTS = ('serve', 'forehand', 'backhand')
# Elbow angle that counts as extended at contact, per groundstroke (the
# middle of the ranges pose_analysis scores against).
EXTENDED = {'forehand': 120, 'backhand': 110}
# Serve: full reach puts the hand ~2.1 torso lengths above the hips.
FULL_REACH = 2.1

GOOD = (74, 195, 139)   # BGR green
BAD = (53, 57, 229)     # BGR red
BONES = [(L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP), (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP),
         (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
         (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE)]
MIN_VIS = 0.4
# Believable limb lengths, as a share of the torso (shoulders to hips).
# A tracked limb outside these is a tracking mistake, not the player, so
# no callout is drawn from it.
LIMB_RANGE = {'upper_arm': (.35, 1.0), 'forearm': (.3, 1.0), 'thigh': (.5, 1.4), 'shin': (.5, 1.4)}
# Fewer believable callouts than this and the comparison isn't shown.
MIN_CALLOUTS = 3


def _angle(a, b, c):
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))) if n else None


def _about(deg):
    return f"about {int(5 * round(deg / 5))}°"


def _vis(pose, *idx):
    return all(pose[i][2] >= MIN_VIS for i in idx)


def _limb_ok(pose, a, b, kind, torso):
    lo, hi = LIMB_RANGE[kind]
    return lo <= np.linalg.norm(pose[a][:2] - pose[b][:2]) / torso <= hi


def _trustworthy(pose, torso):
    """Hips below the shoulders, an upright-ish trunk, and shoulders about
    as wide as expected: otherwise the skeleton is tangled."""
    sh_mid = (pose[L_SHOULDER][:2] + pose[R_SHOULDER][:2]) / 2
    hip_mid = (pose[L_HIP][:2] + pose[R_HIP][:2]) / 2
    up = sh_mid - hip_mid
    # Nobody leans more than ~50° off vertical at contact.
    lean = math.degrees(math.atan2(abs(up[0]), max(-up[1], 1e-6)))
    return (hip_mid[1] > sh_mid[1] and lean <= 50
            and np.linalg.norm(pose[L_SHOULDER][:2] - pose[R_SHOULDER][:2]) / torso <= 1.2)


def measure(pose, world, hand, shot_type):
    """Numbered callouts for one picture at contact: each {n, joint, good,
    title, detail}. Only what's visible in the picture is measured."""
    if pose is None:
        return []
    pose = np.asarray(pose, dtype=float)
    world = np.asarray(world, dtype=float) if world is not None else None
    right = hand != 'Left'
    sh, el, wr = (R_SHOULDER, R_ELBOW, R_WRIST) if right else (L_SHOULDER, L_ELBOW, L_WRIST)
    torso = _torso_len(pose)
    if torso < 5 or not _vis(pose, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP) or not _trustworthy(pose, torso):
        return []
    pts = world if world is not None else pose[:, :2]
    hip_mid = (pose[L_HIP][:2] + pose[R_HIP][:2]) / 2
    sh_mid = (pose[L_SHOULDER][:2] + pose[R_SHOULDER][:2]) / 2
    out = []

    def add(joint, good, title, detail):
        out.append({'n': len(out) + 1, 'joint': joint, 'good': good, 'title': title, 'detail': detail})

    # 1. Contact height
    if _vis(pose, sh, el, wr, L_HIP, R_HIP) and _limb_ok(pose, el, wr, 'forearm', torso):
        reach = (hip_mid[1] - pose[wr][1]) / torso
        if shot_type == 'serve':
            pct = max(0, min(100, round(reach / FULL_REACH * 100)))
            if pct >= 90:
                add(wr, True, 'Contact at full reach', f'about {pct}% of full reach')
            else:
                add(wr, False, 'Contact below full reach', f'about {pct}% of full reach')
        elif reach < 0.15:
            add(wr, False, 'Contact below the waist', 'taken low on the body')
        elif reach > 1.05:
            add(wr, False, 'Contact above the shoulder', 'taken high on the body')
        else:
            add(wr, True, 'Contact between waist and chest', 'the strike zone')

    # 2. Hitting arm
    if _vis(pose, sh, el, wr) and _limb_ok(pose, sh, el, 'upper_arm', torso) and _limb_ok(pose, el, wr, 'forearm', torso):
        elbow = _angle(pts[sh], pts[el], pts[wr])
        if elbow is not None:
            if shot_type == 'serve':
                good = elbow >= 155
                add(el, good, 'Arm almost straight' if good else 'Arm bent at contact', _about(elbow) + ' at the elbow')
            else:
                good = elbow >= EXTENDED[shot_type]
                add(el, good, 'Arm extended through contact' if good else 'Arm jammed at contact', _about(elbow) + ' at the elbow')

    # 3. Body: how far the trunk leans off vertical (in the picture).
    if _vis(pose, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP):
        up = sh_mid - hip_mid
        tilt = math.degrees(math.atan2(abs(up[0]), max(-up[1], 1e-6)))
        joint = R_SHOULDER if right else L_SHOULDER
        if shot_type == 'serve':
            good = tilt <= 25
            add(joint, good, 'Tall and stretched up' if good else 'Bent over at contact', _about(tilt) + ' of lean')
        else:
            good = tilt <= 20
            add(joint, good, 'Balanced and upright' if good else 'Leaning off the shot', _about(tilt) + ' of lean')

    # 4. Legs: the straighter leg on the serve (leg drive), the more bent
    # one on groundstrokes (loaded and low).
    knees = []
    for hp, kn, an in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        if _vis(pose, hp, kn, an) and _limb_ok(pose, hp, kn, 'thigh', torso) and _limb_ok(pose, kn, an, 'shin', torso):
            a = _angle(pts[hp], pts[kn], pts[an])
            if a is not None:
                knees.append((a, kn))
    if knees:
        if shot_type == 'serve':
            knee, joint = max(knees)
            good = knee >= 155
            add(joint, good, 'Legs driven up (leg drive)' if good else 'Knees still bent at contact', _about(knee) + ' at the knee')
        else:
            knee, joint = min(knees)
            good = knee <= 165
            add(joint, good, 'Knees flexed and loaded' if good else 'Standing tall, legs straight', _about(knee) + ' at the knee')
    return out if len(out) >= MIN_CALLOUTS else []


RESULT_BAD = {
    'serve': {1: 'less height', 2: 'less power', 3: 'less upward drive', 4: 'less leg power'},
    'forehand': {1: 'less control', 2: 'less power', 3: 'less balance', 4: 'less leg power'},
    'backhand': {1: 'less control', 2: 'less power', 3: 'less balance', 4: 'less leg power'},
}
RESULT_GOOD = {
    'serve': 'More height, more power, more margin.',
    'forehand': 'Clean contact, more power and control.',
    'backhand': 'Clean contact, more power and control.',
}


def result_line(callouts, shot_type):
    """The RESULT bar under a picture, from its callouts."""
    bad = [c for c in callouts if not c['good']]
    if not bad:
        return True, RESULT_GOOD[shot_type]
    words = [RESULT_BAD[shot_type][c['n']] for c in bad if c['n'] in RESULT_BAD[shot_type]]
    words = list(dict.fromkeys(words))  # no repeats
    return False, (', '.join(words).capitalize() + ', higher error risk.') if words else 'Room to improve.'


def draw(image, pose, callouts, shot_type, max_h=720):
    """The picture cropped around the player, with the skeleton and a
    numbered marker on each callout's joint. Returns JPEG bytes."""
    pose = np.asarray(pose, dtype=float)
    h, w = image.shape[:2]
    seen = pose[pose[:, 2] >= 0.3][:, :2]
    if not len(seen):
        return None
    x0, y0 = seen.min(axis=0)
    x1, y1 = seen.max(axis=0)
    bw, bh = x1 - x0, y1 - y0
    # Room around the body, and extra above it on the serve for the
    # racquet and ball.
    x0, x1 = x0 - .35 * bw - 20, x1 + .35 * bw + 20
    y0, y1 = y0 - (.45 if shot_type == 'serve' else .2) * bh - 20, y1 + .12 * bh + 20
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(w, x1)), int(min(h, y1))
    crop = image[y0:y1, x0:x1].copy()
    # Same height for both pictures; small players are enlarged, up to 2.5x.
    scale = min(2.5, max_h / max(1, crop.shape[0]))
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
    p = (pose[:, :2] - [x0, y0]) * scale
    t = max(2, int(round(crop.shape[0] / 240)))

    def pt(i):
        return int(p[i][0]), int(p[i][1])
    for a, b in BONES:
        if pose[a][2] >= MIN_VIS and pose[b][2] >= MIN_VIS:
            cv2.line(crop, pt(a), pt(b), (20, 20, 20), t + 3, cv2.LINE_AA)
            cv2.line(crop, pt(a), pt(b), (255, 255, 255), t, cv2.LINE_AA)
    for c in callouts:
        x, y = pt(c['joint'])
        r = 7 * t
        cv2.circle(crop, (x, y), r + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(crop, (x, y), r, GOOD if c['good'] else BAD, -1, cv2.LINE_AA)
        label = str(c['n'])
        size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, .45 * t, max(1, t // 2 + 1))
        cv2.putText(crop, label, (x - size[0] // 2, y + size[1] // 2), cv2.FONT_HERSHEY_DUPLEX, .45 * t,
                    (255, 255, 255), max(1, t // 2 + 1), cv2.LINE_AA)
    ok, jpg = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpg.tobytes() if ok else None


def read_frame(video_path, index):
    """Frame `index` of the video, decoded in order (seeking can land on
    the wrong frame with phone codecs)."""
    cap = cv2.VideoCapture(video_path)
    try:
        for _ in range(index):
            if not cap.grab():
                return None
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()
