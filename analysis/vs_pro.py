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
# Elbow angle that counts as extended at contact, per groundstroke.
# Calibrated, like the cutoffs below, on the 72 starter tour photos
# (seed/pro_photos): about 9 in 10 tour players come out green.
EXTENDED = {'forehand': 110, 'backhand': 100}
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


# The moments a picture can show, per shot. Most pro photos are taken at
# the trophy position (serve) or the finish (groundstrokes), not contact.
MOMENTS = {'serve': ('contact', 'trophy'), 'forehand': ('contact', 'finish'), 'backhand': ('contact', 'finish')}
MOMENT_NAMES = {'contact': 'contact', 'trophy': 'trophy position', 'finish': 'finish'}

# Serve-contact cutoffs, calibrated so tour players photographed at
# contact come out green: the elbow is slightly bent at impact, the body
# leans well into the court (35-50° in tour photos), and the knees are
# still extending (140-155°).
SERVE_REACH_PCT = 80
SERVE_ELBOW = 135
SERVE_LEAN = 50
SERVE_KNEE = 140
# Groundstrokes: tour players lean up to ~35° at contact, and take the
# ball anywhere from just below the hips (low balls) to the shoulders.
GROUND_LEAN = 35
LOW_CONTACT = -0.1


def measure(pose, world, hand, shot_type, moment='contact'):
    """Numbered callouts for one picture at a moment of the stroke: each
    {n, key, joint, good, title, detail}. Only what's visible and
    believable in the picture is measured."""
    if pose is None:
        return []
    pose = np.asarray(pose, dtype=float)
    world = np.asarray(world, dtype=float) if world is not None else None
    right = hand != 'Left'
    sh, el, wr = (R_SHOULDER, R_ELBOW, R_WRIST) if right else (L_SHOULDER, L_ELBOW, L_WRIST)
    tsh, tel, twr = (L_SHOULDER, L_ELBOW, L_WRIST) if right else (R_SHOULDER, R_ELBOW, R_WRIST)
    torso = _torso_len(pose)
    if torso < 5 or not _vis(pose, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP) or not _trustworthy(pose, torso):
        return []
    pts = world if world is not None else pose[:, :2]
    hip_mid = (pose[L_HIP][:2] + pose[R_HIP][:2]) / 2
    sh_mid = (pose[L_SHOULDER][:2] + pose[R_SHOULDER][:2]) / 2
    up = sh_mid - hip_mid
    lean = math.degrees(math.atan2(abs(up[0]), max(-up[1], 1e-6)))
    out = []

    def add(key, joint, good, title, detail):
        # bool(): comparisons on numpy values give numpy booleans, which
        # can't be saved as JSON.
        out.append({'n': len(out) + 1, 'key': key, 'joint': int(joint), 'good': bool(good), 'title': title, 'detail': detail})

    def arm_ok(s, e, w):
        return _vis(pose, s, e, w) and _limb_ok(pose, s, e, 'upper_arm', torso) and _limb_ok(pose, e, w, 'forearm', torso)

    knees = []
    for hp, kn, an in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        if _vis(pose, hp, kn, an) and _limb_ok(pose, hp, kn, 'thigh', torso) and _limb_ok(pose, kn, an, 'shin', torso):
            a = _angle(pts[hp], pts[kn], pts[an])
            if a is not None:
                knees.append((a, kn))

    if moment == 'trophy':
        # Toss arm up and straight, legs loaded, shoulders tilted up toward
        # the toss. (No hitting-elbow check: in photos of tour players at
        # the toss, the hitting elbow is usually still below the shoulder,
        # so "elbow dropped" would mark the pros wrong.)
        if arm_ok(tsh, tel, twr):
            straight = _angle(pts[tsh], pts[tel], pts[twr]) or 0
            high = pose[twr][1] < pose[tsh][1] - .5 * torso
            good = straight >= 140 and high
            add('toss', twr, good, 'Toss arm up and straight' if good else 'Toss arm low or bent', _about(straight) + ' at the elbow')
        if knees:
            knee, joint = min(knees)
            good = knee <= 160
            add('legs', joint, good, 'Knees bent, legs loaded' if good else 'Legs straight, not loaded', _about(knee) + ' at the knee')
        if _vis(pose, L_SHOULDER, R_SHOULDER):
            dx, dy = pose[sh][0] - pose[tsh][0], pose[sh][1] - pose[tsh][1]
            tilt = math.degrees(math.atan2(dy, abs(dx) or 1e-6))  # > 0: toss shoulder higher
            good = tilt >= 10
            add('tilt', tsh, good, 'Shoulders tilted up toward the toss' if good else 'Shoulders level, little tilt',
                _about(max(0, tilt)) + ' of tilt')
    elif moment == 'finish':
        # Racquet hand finishing over the shoulder, balanced, still down.
        if _vis(pose, wr, L_SHOULDER, R_SHOULDER) and _limb_ok(pose, el, wr, 'forearm', torso):
            good = pose[wr][1] < sh_mid[1]
            add('finish', wr, good, 'Finish over the shoulder' if good else 'Short finish, below the shoulder',
                'full follow-through' if good else 'the swing stops early')
        # Tour players finish leaning up to ~30° (one-handed backhands most).
        add('balance', sh, lean <= 30, 'Balanced finish' if lean <= 30 else 'Falling off the shot', _about(lean) + ' of lean')
        if knees:
            knee, joint = min(knees)
            good = knee <= 170
            add('legs', joint, good, 'Stayed down through the shot' if good else 'Stood up out of the shot', _about(knee) + ' at the knee')
    else:
        # Contact: height, hitting arm, trunk, legs.
        if _vis(pose, sh, el, wr, L_HIP, R_HIP) and _limb_ok(pose, el, wr, 'forearm', torso):
            reach = (hip_mid[1] - pose[wr][1]) / torso
            if shot_type == 'serve':
                pct = max(0, min(100, round(reach / FULL_REACH * 100)))
                good = pct >= SERVE_REACH_PCT
                add('height', wr, good, 'Contact at full reach' if good else 'Contact below full reach', f'about {pct}% of full reach')
            elif reach < LOW_CONTACT:
                add('height', wr, False, 'Contact below the waist', 'taken low on the body')
            elif reach > 1.05:
                add('height', wr, False, 'Contact above the shoulder', 'taken high on the body')
            else:
                add('height', wr, True, 'Contact in the strike zone', 'between the hips and shoulders')
        if arm_ok(sh, el, wr):
            elbow = _angle(pts[sh], pts[el], pts[wr])
            if elbow is not None:
                if shot_type == 'serve':
                    good = elbow >= SERVE_ELBOW
                    add('arm', el, good, 'Arm extended up' if good else 'Arm bent at contact', _about(elbow) + ' at the elbow')
                else:
                    good = elbow >= EXTENDED[shot_type]
                    add('arm', el, good, 'Arm extended through contact' if good else 'Arm jammed at contact', _about(elbow) + ' at the elbow')
        joint = R_SHOULDER if right else L_SHOULDER
        if shot_type == 'serve':
            good = lean <= SERVE_LEAN
            add('body', joint, good, 'Tall and stretched up' if good else 'Bent over at contact', _about(lean) + ' of lean')
        else:
            good = lean <= GROUND_LEAN
            add('body', joint, good, 'Balanced and upright' if good else 'Leaning off the shot', _about(lean) + ' of lean')
        if knees:
            if shot_type == 'serve':
                knee, joint = max(knees)
                good = knee >= SERVE_KNEE
                add('legs', joint, good, 'Legs driven up (leg drive)' if good else 'Knees still bent at contact', _about(knee) + ' at the knee')
            else:
                knee, joint = min(knees)
                good = knee <= 165
                add('legs', joint, good, 'Knees flexed and loaded' if good else 'Standing tall, legs straight', _about(knee) + ' at the knee')
    return out if len(out) >= MIN_CALLOUTS else []


# What each problem costs, by callout, for the RESULT bar.
RESULT_BAD = {
    'height': 'less height', 'arm': 'less power', 'body': 'less upward drive', 'legs': 'less leg power',
    'toss': 'a less reliable toss', 'tilt': 'less upward reach',
    'finish': 'less racquet speed', 'balance': 'less balance',
}
RESULT_GOOD = {
    ('serve', 'contact'): 'More height, more power, more margin.',
    ('serve', 'trophy'): 'Loaded and ready: more height and power to come.',
    ('forehand', 'contact'): 'Clean contact, more power and control.',
    ('backhand', 'contact'): 'Clean contact, more power and control.',
    ('forehand', 'finish'): 'Full, balanced finish: more speed and control.',
    ('backhand', 'finish'): 'Full, balanced finish: more speed and control.',
}


def moment_ok(pose, hand, shot_type, moment):
    """Whether a picture really shows the moment it's labeled with, so a
    trophy position is never set next to a pro at contact. Serve moments
    go by which hand is higher, not the left/right labels (filmed from
    behind, the tracker can swap them):
      contact: one hand reaching up, the other down at or below the
               shoulders (the toss arm has come down);
      trophy:  one hand up (the toss), the racquet hand up around the chest
               or higher, not still down by the hip.
    Groundstroke contact: the hitting hand below the head. Finish: the
    hitting hand is tracked."""
    if pose is None:
        return False
    pose = np.asarray(pose, dtype=float)
    torso = _torso_len(pose)
    if torso < 5 or not _vis(pose, NOSE):
        return False

    def height(w):
        # Above the nose, in torso lengths.
        return (pose[NOSE][1] - pose[w][1]) / torso if _vis(pose, w) else None

    hit = L_WRIST if hand == 'Left' else R_WRIST
    if shot_type == 'serve':
        hs = [height(R_WRIST), height(L_WRIST)]
        if moment == 'contact':
            # Filmed from behind, the toss hand is often hidden in front
            # of the body at contact: then its elbow says where it is.
            for i, (w, e) in enumerate(((R_WRIST, R_ELBOW), (L_WRIST, L_ELBOW))):
                if hs[i] is None and hs[1 - i] is not None:
                    hs[i] = height(e)
            if None in hs:
                return False
            return max(hs) >= 0.5 and min(hs) <= -0.3
        if None in hs:
            return False
        top, other = max(hs), min(hs)
        if moment == 'trophy':
            return top >= 0.3 and other > -0.7
        return False
    if moment == 'contact':
        h = height(hit)
        return h is not None and h < 0
    if moment == 'finish':
        return height(hit) is not None
    return False


def facing_angle(world):
    """Which way the body faces the camera, from the 3D hip line: 0° is
    facing the camera, ±180° facing away, and the sign says whether the
    player faces the right (+) or left (-) of the picture. None when
    there's no 3D estimate."""
    if world is None:
        return None
    w = np.asarray(world, dtype=float)
    hip = np.array([w[R_HIP][0] - w[L_HIP][0], w[R_HIP][2] - w[L_HIP][2]])
    mid = (w[L_HIP] + w[R_HIP]) / 2
    to_nose = np.array([w[NOSE][0] - mid[0], w[NOSE][2] - mid[2]])
    forward = np.array([hip[1], -hip[0]])
    if forward @ to_nose < 0:
        forward = -forward
    return float(math.degrees(math.atan2(forward[0], -forward[1])))


def angle_gap(player, pro):
    """How far apart two camera angles are, and whether mirroring the pro
    photo brings them closer: (degrees apart, mirror?)."""
    def wrap(d):
        return abs((d + 180) % 360 - 180)
    same, mirrored = wrap(player - pro), wrap(player + pro)
    return (mirrored, True) if mirrored < same else (same, False)


def result_line(callouts, shot_type, moment='contact'):
    """The RESULT bar under a picture, from its callouts."""
    bad = [c for c in callouts if not c['good']]
    if not bad:
        return True, RESULT_GOOD.get((shot_type, moment), 'Tour-level shape.')
    # Groundstroke contact height costs control rather than height.
    words = ['less control' if c['key'] == 'height' and shot_type != 'serve' else RESULT_BAD.get(c.get('key'), '')
             for c in bad]
    words = [w for w in dict.fromkeys(words) if w]  # no repeats
    return False, (', '.join(words).capitalize() + ', higher error risk.') if words else 'Room to improve.'


def draw(image, pose, callouts, shot_type, max_h=720, moment='contact'):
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
    y0, y1 = y0 - (.45 if shot_type == 'serve' or moment == 'finish' else .2) * bh - 20, y1 + .12 * bh + 20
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
