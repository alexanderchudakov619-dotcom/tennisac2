from flask import Flask, render_template, request, redirect, url_for, session, flash, abort, g, has_request_context
import os
import uuid
import secrets
import hashlib
import hmac
import base64
import json
import traceback
import unicodedata
import threading
import fcntl
import tempfile
import time
import urllib.request
import urllib.error
import urllib.parse
from contextlib import contextmanager
from datetime import timedelta, datetime, timezone
import cv2
import numpy as np
import psycopg2
from werkzeug.security import generate_password_hash, check_password_hash
from itsdangerous import URLSafeTimedSerializer, BadData
import psycopg2.extras
import psycopg2.pool
from analysis.video_processor import process_video
from analysis.pose_analysis import generate_feedback, build_phases, find_mistakes, SCORING_VERSION
from analysis.progress import progress_summary, WINDOW, MEANINGFUL_CHANGE
from analysis.vs_pro import (VS_SHOTS, MOMENTS, MOMENT_NAMES, SERVE_STAGES, STAGE_TITLES, measure as measure_contact,
                             result_line, moment_ok, draw as draw_contact, mirror as mirror_marked, read_frames,
                             facing_angle, angle_gap)
from analysis.swing_analysis import detect_pose_image
from analysis.greats import GREAT_COACHES, QUOTE_TOPICS, find_quotes, explain_quotes
from analysis.coach_review import clean_review, summarize, agreement, VERDICT_LABELS, OVERALL_VERDICTS
from analysis.coach_chat import build_context, build_point_context, clean_history, ask_coach
from analysis.coaching_styles import COACHING_STYLES
from analysis.pro_coaches import (TOPICS, METRIC_TOPICS, TACTIC_TOPICS, SHOT_TYPES, safe_url,
                                  topics_for_shot, topics_for_point, find_pro_tips, pro_tips_text)
from analysis.point_analyzer import analyze_point_with_ai, describe_ball_physics
from analysis.ball_physics import analyze_point_ball_physics, court_fully_visible
from analysis.trajectory_viz import render_trajectory_svg
from spam_review import review as review_spam, SIGNAL_LABELS
from plans import (PLANS, PAID_FEATURES, FREE_LIMITS, PAYWALL, is_paid, is_verified_coach, has_coach_plan, can,
                   monthly_limit, plan_name)

app = Flask(__name__)
# Signs the login cookie. If this leaks, anyone can forge a cookie and sign
# in as any user (including admin), so it lives in the environment, never
# in the code. Changing it signs everyone out once.
app.secret_key = os.environ.get('SECRET_KEY')
if not app.secret_key:
    raise RuntimeError(
        "SECRET_KEY is not set. Set it to a long random string (e.g. in Render's "
        "environment settings, or in your shell before running locally)."
    )
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
# Keep people signed in for 360 days. Without this, Flask's login cookie only
# lasts until the browser closes — and phones close background browsers
# constantly, so users kept finding themselves logged out.
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=360)

ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv'}

# Links in emails are always built from this, never from the request's Host
# header — a forged Host would otherwise point reset links at another site.
SITE_URL = os.environ.get('SITE_URL', 'https://tennisacapp.com').rstrip('/')
# Email goes out through Resend (resend.com). Without RESEND_API_KEY the app
# still runs; it just can't send password reset emails.
RESEND_API_KEY = os.environ.get('RESEND_API_KEY')
MAIL_FROM = os.environ.get('MAIL_FROM', 'TennisAC <noreply@tennisacapp.com>')
RESET_LINK_HOURS = 1
RESETS_PER_HOUR = 3

# Bot protection on the signup and password-reset forms. Cloudflare
# Turnstile (a mostly invisible CAPTCHA) turns on once both keys are set;
# the honeypot, speed check and per-network limits always run.
TURNSTILE_SITE_KEY = os.environ.get('TURNSTILE_SITE_KEY')
TURNSTILE_SECRET_KEY = os.environ.get('TURNSTILE_SECRET_KEY')
# Submissions per network per hour. High enough for a whole team signing
# up on school Wi-Fi; bots that hammer one form go well past it.
FORM_LIMITS_PER_HOUR = {'signup': 25, 'forgot': 10}
# Faster than a person can fill in the form after it loads.
MIN_FORM_SECONDS = 2

# Subscriptions go through Stripe's hosted checkout, so card details never
# touch TennisAC. Until STRIPE_SECRET_KEY and a plan's price ids are set,
# that plan's subscribe button says "Coming soon" and nothing is charged.
STRIPE_SECRET_KEY = os.environ.get('STRIPE_SECRET_KEY')
STRIPE_WEBHOOK_SECRET = os.environ.get('STRIPE_WEBHOOK_SECRET')
STRIPE_PRICES = {
    ('ace', 'monthly'): os.environ.get('STRIPE_PRICE_ACE_MONTHLY'),
    ('ace', 'yearly'): os.environ.get('STRIPE_PRICE_ACE_YEARLY'),
    ('coach', 'monthly'): os.environ.get('STRIPE_PRICE_COACH_MONTHLY'),
    ('coach', 'yearly'): os.environ.get('STRIPE_PRICE_COACH_YEARLY'),
}

# Only this account can view the /admin/users page.
ADMIN_EMAIL = 'alexanderchudakov619@gmail.com'

DATABASE_URL = os.environ.get('DATABASE_URL')
if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is not set. TennisAC now runs on Postgres — set DATABASE_URL "
        "to your database's connection string (e.g. in Render's environment settings, "
        "or in your shell before running locally)."
    )

# A pool of real connections, reused across requests, instead of opening a
# fresh TCP+TLS connection to Postgres on every single request. Sized above
# the gunicorn worker*thread count (see Procfile) so no request ever waits
# on a free connection under normal load.
_pool = psycopg2.pool.ThreadedConnectionPool(
    minconn=1,
    maxconn=20,
    dsn=DATABASE_URL,
    cursor_factory=psycopg2.extras.RealDictCursor,
)

class DB:
    """Thin wrapper so the rest of the app can keep using the same
    db.execute(...).fetchone()/.fetchall() / db.commit() / db.close() shape
    it used with sqlite3, while actually borrowing a pooled psycopg2
    connection underneath and returning it to the pool on close()."""
    def __init__(self, conn):
        self._conn = conn

    def execute(self, query, params=()):
        cur = self._conn.cursor()
        cur.execute(query, params)
        return cur

    def commit(self):
        self._conn.commit()

    def close(self):
        # Safe to call twice: the request teardown below closes anything a
        # route didn't (e.g. because it raised halfway through).
        if self._conn is None:
            return
        conn, self._conn = self._conn, None
        try:
            if not conn.closed:
                conn.rollback()  # never hand back a connection mid-transaction
            _pool.putconn(conn, close=bool(conn.closed))
        except Exception:
            # The pool must never be the thing that takes a request down.
            try:
                _pool.putconn(conn, close=True)
            except Exception:
                pass

def _healthy_connection():
    """A pooled connection that is actually alive. Neon's free tier suspends
    the database after ~5 idle minutes, which silently kills every pooled
    connection — handing one of those out would 500 the next request."""
    for _ in range(3):
        conn = _pool.getconn()
        try:
            if not conn.closed:
                with conn.cursor() as cur:
                    cur.execute('SELECT 1')
                conn.rollback()
                return conn
        except psycopg2.Error:
            pass
        _pool.putconn(conn, close=True)
    return _pool.getconn()

def get_db():
    db = DB(_healthy_connection())
    if has_request_context():
        g.setdefault('_dbs', []).append(db)
    return db

@app.teardown_request
def _return_db_connections(exc):
    for db in g.pop('_dbs', []):
        db.close()

def init_db():
    db = get_db()
    db.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            name TEXT NOT NULL,
            play_like TEXT,
            utr TEXT,
            player_type TEXT,
            tactical_pref TEXT,
            racquet TEXT,
            dominant_hand TEXT,
            backhand_style TEXT,
            best_shot TEXT,
            point_length TEXT,
            shot_order TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    db.execute('''
        CREATE TABLE IF NOT EXISTS analysis_history (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            shot_type TEXT NOT NULL,
            overall_score REAL,
            overall_label TEXT,
            scores_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # scores_json holds the per-metric breakdown (Contact Height, Arm Extension, etc.)
    # for each saved analysis. Databases created before this column existed need it
    # added on top of their existing table.
    existing_cols = [row['column_name'] for row in db.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'analysis_history'"
    ).fetchall()]
    if 'scores_json' not in existing_cols:
        db.execute('ALTER TABLE analysis_history ADD COLUMN scores_json TEXT')

    # Progress and Admin both filter analysis_history by user_id and sort by
    # created_at — without an index, that's a full table scan on every load,
    # and it gets slower as more users generate more history.
    db.execute('CREATE INDEX IF NOT EXISTS idx_analysis_history_user ON analysis_history (user_id, created_at DESC)')

    # plan gates paid features (the pro side-by-side) — 'free' until a user
    # sets up a payment plan. trial_visitor_id links an account back to the
    # free trial it came from, to measure trial -> signup conversion.
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS plan TEXT NOT NULL DEFAULT 'free'")
    db.execute('ALTER TABLE users ADD COLUMN IF NOT EXISTS trial_visitor_id TEXT')
    # Guest accounts: created automatically the first time someone uses the
    # app without signing up, so every feature works with no account. Signing
    # up turns the guest row into a real account (keeping everything);
    # was_guest records that, for the guest -> signup conversion number.
    db.execute('ALTER TABLE users ADD COLUMN IF NOT EXISTS is_guest BOOLEAN NOT NULL DEFAULT FALSE')
    db.execute('ALTER TABLE users ADD COLUMN IF NOT EXISTS was_guest BOOLEAN NOT NULL DEFAULT FALSE')
    # When the account holder agreed to the privacy policy. NULL means they
    # haven't yet (accounts made before the checkbox existed) and are asked
    # once, the next time they visit.
    db.execute('ALTER TABLE users ADD COLUMN IF NOT EXISTS privacy_accepted_at TIMESTAMP')
    # Which coaching style the AI coach uses with this player (see analysis/coaching_styles.py).
    db.execute('ALTER TABLE users ADD COLUMN IF NOT EXISTS coach_style TEXT')

    db.execute('''
        CREATE TABLE IF NOT EXISTS trial_uses (
            id SERIAL PRIMARY KEY,
            visitor_id TEXT NOT NULL,
            ip_hash TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    db.execute('CREATE INDEX IF NOT EXISTS idx_trial_uses_visitor ON trial_uses (visitor_id)')
    db.execute('CREATE INDEX IF NOT EXISTS idx_trial_uses_ip ON trial_uses (ip_hash)')

    # A snapshot of every analysis delivered (trial or signed-in), behind an
    # unguessable token so it can be shared as a public card at /r/<token>.
    db.execute('''
        CREATE TABLE IF NOT EXISTS result_cards (
            token TEXT PRIMARY KEY,
            user_id INTEGER REFERENCES users(id),
            visitor_id TEXT,
            shot_type TEXT NOT NULL,
            overall_score REAL,
            overall_label TEXT,
            scores_json TEXT,
            views INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Saved Point Play results, so players and their coaches can revisit
    # them. ball_physics_json keeps the per-shot numbers (speed, spin...).
    db.execute('''
        CREATE TABLE IF NOT EXISTS point_play_history (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id),
            point_result TEXT,
            point_context TEXT,
            analysis_json TEXT,
            ball_physics_json TEXT,
            trajectory_svg TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    db.execute('CREATE INDEX IF NOT EXISTS idx_point_play_user ON point_play_history (user_id, created_at DESC)')

    # Challenge leaderboard: set when the owner enters this result (shown
    # as first name + last initial); NULL means not entered.
    db.execute('ALTER TABLE result_cards ADD COLUMN IF NOT EXISTS challenge_name TEXT')

    # Coach mode: a coach owns a team; players join it with its code, which
    # lets that coach see their analysis history.
    db.execute('''
        CREATE TABLE IF NOT EXISTS teams (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            coach_id INTEGER NOT NULL REFERENCES users(id),
            join_code TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    db.execute('''
        CREATE TABLE IF NOT EXISTS team_members (
            team_id INTEGER NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL REFERENCES users(id),
            joined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (team_id, user_id)
        )
    ''')
    db.execute('CREATE INDEX IF NOT EXISTS idx_team_members_user ON team_members (user_id)')

    # One row per time someone shares their result — the core growth
    # metric is distinct shared cards per 100 cards delivered.
    # Password reset links. Only a hash of the token is stored, so a leaked
    # database can't be used to reset anyone's password.
    db.execute('''
        CREATE TABLE IF NOT EXISTS password_resets (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP NOT NULL,
            used_at TIMESTAMP
        )
    ''')
    db.execute('CREATE INDEX IF NOT EXISTS idx_password_resets_user ON password_resets (user_id, created_at DESC)')

    db.execute('''
        CREATE TABLE IF NOT EXISTS share_events (
            id SERIAL PRIMARY KEY,
            token TEXT NOT NULL REFERENCES result_cards(token),
            method TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Pro Coaches Feedback: instruction from coaches and academies who have
    # given TennisAC permission to use it, each tagged with the metric or
    # tactic it teaches. permission_note records how permission was given.
    db.execute('''
        CREATE TABLE IF NOT EXISTS coach_content (
            id SERIAL PRIMARY KEY,
            coach_name TEXT NOT NULL,
            coach_credential TEXT,
            coach_link TEXT,
            topic TEXT NOT NULL,
            shot_type TEXT,
            title TEXT NOT NULL,
            body TEXT NOT NULL,
            video_url TEXT,
            permission_note TEXT NOT NULL,
            active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    db.execute('CREATE INDEX IF NOT EXISTS idx_coach_content_topic ON coach_content (topic) WHERE active')

    # Every signup / password-reset submission and what the bot checks made
    # of it ('ok' or why it was blocked), for the per-network limits and the
    # "Bots blocked" stat. Only a salted hash of the IP is kept.
    db.execute('''
        CREATE TABLE IF NOT EXISTS form_submissions (
            id SERIAL PRIMARY KEY,
            form TEXT NOT NULL,
            ip_hash TEXT,
            outcome TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    db.execute('CREATE INDEX IF NOT EXISTS idx_form_submissions_ip ON form_submissions (form, ip_hash, created_at)')
    db.execute("DELETE FROM form_submissions WHERE created_at < NOW() - INTERVAL '90 days'")

    # Coach-validated accuracy: a coach who saw the stroke marks each metric
    # TennisAC scored as right / partly / wrong / unsure (metrics_json) and
    # says whether the overall score was fair. scoring_version on each
    # analysis says which version of the rules produced it.
    db.execute('ALTER TABLE analysis_history ADD COLUMN IF NOT EXISTS scoring_version TEXT')

    # Plans (see plans.py). plan is 'free', 'ace' or 'coach'; plan_status is
    # Stripe's subscription status ('active' etc.), or 'active' for a plan
    # the admin gave for free (plan_source 'gift').
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS plan_status TEXT")
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS plan_source TEXT")
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS plan_interval TEXT")
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS plan_renews_at TIMESTAMP")
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS plan_cancels BOOLEAN NOT NULL DEFAULT FALSE")
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS stripe_customer_id TEXT")
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS stripe_subscription_id TEXT")
    # Coach verification: NULL, 'pending', 'verified' or 'rejected'. Only a
    # verified coach can buy the coach plan (and make teams).
    db.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS coach_status TEXT")
    db.execute('''
        CREATE TABLE IF NOT EXISTS coach_applications (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            full_name TEXT NOT NULL,
            organization TEXT NOT NULL,
            role TEXT,
            certification TEXT,
            link TEXT,
            note TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            reviewed_at TIMESTAMP
        )
    ''')
    # One row per coach chat reply, for the free plan's monthly allowance.
    db.execute('''
        CREATE TABLE IF NOT EXISTS chat_messages (
            id SERIAL PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            kind TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    db.execute('CREATE INDEX IF NOT EXISTS idx_chat_messages_user ON chat_messages (user_id, created_at)')

    # "From the greats": real quotes from famous coaches, each with the
    # book, interview or video it came from (see analysis/greats.py).
    db.execute('''
        CREATE TABLE IF NOT EXISTS great_quotes (
            id SERIAL PRIMARY KEY,
            coach_key TEXT NOT NULL,
            quote TEXT NOT NULL,
            source TEXT NOT NULL,
            source_url TEXT,
            topic TEXT NOT NULL,
            shot_type TEXT,
            active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # The AI's notes on how each quote applies to a result, saved so a
    # reload doesn't pay for them again: {quote_id: note}.
    db.execute('ALTER TABLE result_cards ADD COLUMN IF NOT EXISTS greats_json TEXT')

    # "You vs the pros": real photos of pros at contact, each with its
    # tournament, date, photographer, source and license (see
    # analysis/vs_pro.py). image is the marked-up JPEG; callouts_json the
    # measurements drawn on it.
    db.execute('''
        CREATE TABLE IF NOT EXISTS pro_photos (
            id SERIAL PRIMARY KEY,
            pro_name TEXT NOT NULL,
            hand TEXT NOT NULL,
            shot_type TEXT NOT NULL,
            tournament TEXT NOT NULL,
            event_date TEXT NOT NULL,
            photographer TEXT NOT NULL,
            source_url TEXT NOT NULL,
            license TEXT NOT NULL,
            permission_note TEXT,
            image BYTEA NOT NULL,
            callouts_json TEXT NOT NULL,
            active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # Which moment of the stroke the photo shows: contact, trophy (serve)
    # or finish (groundstrokes).
    db.execute("ALTER TABLE pro_photos ADD COLUMN IF NOT EXISTS moment TEXT NOT NULL DEFAULT 'contact'")
    # Which way the pro faces the camera (see vs_pro.facing_angle), so a
    # player is shown a photo filmed from the same angle as their video.
    db.execute('ALTER TABLE pro_photos ADD COLUMN IF NOT EXISTS facing REAL')
    # Whether the photo really shows its moment (see vs_pro.moment_ok).
    db.execute('ALTER TABLE pro_photos ADD COLUMN IF NOT EXISTS moment_ok BOOLEAN')
    db.execute('''
        CREATE TABLE IF NOT EXISTS coach_reviews (
            id SERIAL PRIMARY KEY,
            analysis_id INTEGER NOT NULL REFERENCES analysis_history(id) ON DELETE CASCADE,
            coach_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            metrics_json TEXT NOT NULL,
            overall_verdict TEXT,
            coach_score REAL,
            missed TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (analysis_id, coach_id)
        )
    ''')

    db.commit()
    db.close()

os.makedirs('uploads', exist_ok=True)
init_db()

def hash_password(password):
    return generate_password_hash(password)

def password_matches(stored, password):
    """Accounts made before the switch to salted hashes still store a bare
    SHA-256 hex digest; accept those too (login then upgrades them)."""
    if stored.startswith(('scrypt:', 'pbkdf2:')):
        return check_password_hash(stored, password)
    return stored == hashlib.sha256(password.encode()).hexdigest()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Video analysis (OpenCV + MediaPipe) is the only heavy thing this app does.
# Render's instance has 512 MB, and one analysis peaks around 275 MB, so
# running them one at a time is what keeps several simultaneous uploads from
# crashing the server for everyone. Others wait their turn (they're quick).
# It's a lock file rather than a threading lock because gunicorn runs
# several worker processes, and a threading lock only covers one of them.
ANALYSIS_LOCK_PATH = os.path.join(tempfile.gettempdir(), 'tennisac-analysis.lock')
ANALYSIS_WAIT_SEC = 150

class ServerBusy(Exception):
    pass

@contextmanager
def analysis_turn(timeout=ANALYSIS_WAIT_SEC):
    """Waits (up to timeout seconds) for the one analysis slot shared by
    every worker process, and holds it while the caller works."""
    fd = os.open(ANALYSIS_LOCK_PATH, os.O_CREAT | os.O_RDWR)
    try:
        deadline = time.time() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise ServerBusy()
                time.sleep(0.25)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

@contextmanager
def uploaded_video(file):
    """Saves the upload, holds the analysis slot while the caller works on
    it, and always deletes the file afterwards — even if analysis raises."""
    ext = file.filename.rsplit('.', 1)[1].lower()
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{uuid.uuid4().hex}.{ext}")
    file.save(filepath)
    try:
        with analysis_turn():
            yield filepath
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

def safe_trajectory_svg(ball_physics):
    if not ball_physics:
        return None
    try:
        return render_trajectory_svg(ball_physics)
    except Exception:
        print("[TennisAC] Trajectory map failed:\n" + traceback.format_exc())
        return None

UNREADABLE_VIDEO_MSG = ("We couldn't read that video. Try a different clip — MP4 or MOV, "
                        "under 30 seconds, with you clearly in frame.")

def get_current_user():
    if 'user_id' not in session:
        return None
    db = get_db()
    user = db.execute('SELECT * FROM users WHERE id = %s', (session['user_id'],)).fetchone()
    db.close()
    return user

GUEST_NAME = 'Guest'
# Never a valid hash, so nobody can log into a guest row with a password.
GUEST_PASSWORD = '!guest'

def get_or_create_user():
    """The signed-in user, or — for someone using TennisAC without an
    account — a guest account made on the spot and remembered in this
    browser for 360 days."""
    user = get_current_user()
    if user:
        return user
    db = get_db()
    user = db.execute(
        'INSERT INTO users (email, password, name, is_guest) VALUES (%s, %s, %s, TRUE) RETURNING *',
        (f"guest-{uuid.uuid4().hex}@guest.tennisacapp.com", GUEST_PASSWORD, GUEST_NAME),
    ).fetchone()
    db.commit()
    db.close()
    session['user_id'] = user['id']
    session.permanent = True
    return user

def is_guest(user):
    return user is None or bool(user.get('is_guest'))

def take_display_name(db, user):
    """Guests are asked for a name where others will see it (a team
    roster, the leaderboard); save it when they give one."""
    name = request.form.get('display_name', '').strip()[:60]
    if name and is_guest(user):
        db.execute('UPDATE users SET name = %s WHERE id = %s', (name, user['id']))
        return name
    return user['name']

def merge_guest_into(db, guest_id, user_id):
    """Moves everything a guest did into the account they just logged into."""
    for table in ('analysis_history', 'result_cards', 'point_play_history'):
        db.execute(f'UPDATE {table} SET user_id = %s WHERE user_id = %s', (user_id, guest_id))
    db.execute('UPDATE teams SET coach_id = %s WHERE coach_id = %s', (user_id, guest_id))
    db.execute('''INSERT INTO team_members (team_id, user_id, joined_at)
                  SELECT team_id, %s, joined_at FROM team_members WHERE user_id = %s
                  ON CONFLICT DO NOTHING''', (user_id, guest_id))
    db.execute('DELETE FROM team_members WHERE user_id = %s', (guest_id,))
    db.execute('DELETE FROM users WHERE id = %s AND is_guest', (guest_id,))

def get_visitor_id():
    """A stable anonymous id for this browser, kept in the signed session
    cookie. Makes the session permanent so it survives closing the browser."""
    if 'visitor_id' not in session:
        session['visitor_id'] = uuid.uuid4().hex
        session.permanent = True
    return session['visitor_id']

def client_ip_hash():
    # Render sits behind a proxy, so the real client is the first
    # X-Forwarded-For hop. Only a salted hash is stored, never the raw IP.
    ip = (request.headers.get('X-Forwarded-For') or request.remote_addr or '').split(',')[0].strip()
    return hashlib.sha256(f"{app.secret_key}:{ip}".encode()).hexdigest()

def claim_guest_analyses(db, user_id):
    """Moves every analysis this browser ran as a guest into the account
    that just signed up or logged in, so nothing they did is lost."""
    visitor_id = session.get('visitor_id')
    if not visitor_id:
        return
    cards = db.execute('SELECT * FROM result_cards WHERE visitor_id = %s AND user_id IS NULL ORDER BY created_at',
                       (visitor_id,)).fetchall()
    for card in cards:
        db.execute('UPDATE result_cards SET user_id = %s WHERE token = %s', (user_id, card['token']))
        db.execute(
            '''INSERT INTO analysis_history (user_id, shot_type, overall_score, overall_label, scores_json, created_at)
               VALUES (%s, %s, %s, %s, %s, %s)''',
            (user_id, card['shot_type'], card['overall_score'], card['overall_label'],
             card['scores_json'], card['created_at']),
        )

def create_result_card(db, shot_type, feedback, user_id=None, visitor_id=None):
    token = uuid.uuid4().hex
    db.execute(
        '''INSERT INTO result_cards (token, user_id, visitor_id, shot_type, overall_score, overall_label, scores_json)
           VALUES (%s, %s, %s, %s, %s, %s, %s)''',
        (token, user_id, visitor_id, shot_type, feedback.get('overall_score'),
         feedback.get('overall_label'), json.dumps(feedback.get('scores', {}))),
    )
    return token

def parse_shot_order(shot_order_str):
    if not shot_order_str:
        return ['', '', '', '', '', '']
    parts = shot_order_str.split(', ')
    shots = []
    for part in parts:
        if '. ' in part:
            shots.append(part.split('. ', 1)[1].strip())
        else:
            shots.append(part.strip())
    while len(shots) < 6:
        shots.append('')
    return shots[:6]

@app.before_request
def keep_signed_in():
    # Upgrades sessions created before the 90-day setting existed, so people
    # already signed in don't have to log in again to get it.
    if 'user_id' in session and not session.permanent:
        session.permanent = True

# Pages someone who hasn't agreed to the privacy policy can still reach.
PRIVACY_EXEMPT = {'static', 'privacy', 'privacy_accept', 'logout', 'delete_account',
                  'forgot_password', 'reset_password', 'shared_card', 'log_share',
                  'robots_txt', 'sitemap_xml', 'favicon', 'pricing', 'stripe_webhook'}

@app.before_request
def require_privacy_agreement():
    """Accounts made before the signup checkbox existed are asked once to
    agree. The answer is remembered in the session, so this only touches
    the database until it's settled for this browser."""
    if 'user_id' not in session or session.get('privacy_ok') or request.endpoint in PRIVACY_EXEMPT:
        return None
    user = get_current_user()
    if user and not user['is_guest'] and not user['privacy_accepted_at']:
        return redirect(url_for('privacy_accept', next=request.full_path if request.method == 'GET' else None))
    # Guests agree when they sign up; logging in re-checks the account.
    session['privacy_ok'] = True
    return None

@app.context_processor
def inject_site_url():
    # The one public address (no www), for canonical links and structured data.
    return {'site_url': SITE_URL}

# Public pages for search engines. Pages that need an account, or that
# would create a guest account when a crawler visits them, stay out.
SITEMAP_PAGES = ('/', '/challenge', '/signup', '/login', '/privacy')

@app.route('/robots.txt')
def robots_txt():
    lines = ['User-agent: *', 'Allow: /',
             *(f'Disallow: {p}' for p in ('/admin', '/progress', '/compare', '/teams', '/profile', '/account',
                                          '/reset', '/forgot', '/point-play', '/r/', '/analyze', '/try')),
             f'Sitemap: {SITE_URL}/sitemap.xml']
    return '\n'.join(lines) + '\n', 200, {'Content-Type': 'text/plain; charset=utf-8'}

@app.route('/sitemap.xml')
def sitemap_xml():
    urls = ''.join(f'<url><loc>{SITE_URL}{p}</loc></url>' for p in SITEMAP_PAGES)
    body = f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>'
    return body, 200, {'Content-Type': 'application/xml'}

@app.route('/favicon.ico')
def favicon():
    # Browsers and Google ask for /favicon.ico at the site root.
    return app.send_static_file('favicon.ico')

@app.route('/privacy')
def privacy():
    return render_template('privacy.html', contact_email=ADMIN_EMAIL)

def safe_next(target):
    """Only follow redirects back into this site."""
    if target and target.startswith('/') and not target.startswith('//'):
        return target
    return url_for('index')

@app.route('/privacy/accept', methods=['GET', 'POST'])
def privacy_accept():
    user = get_current_user()
    if not user or user['is_guest']:
        return redirect(url_for('index'))
    next_url = safe_next(request.values.get('next'))
    if user['privacy_accepted_at']:
        session['privacy_ok'] = True
        return redirect(next_url)
    if request.method == 'POST':
        if not request.form.get('agree_privacy'):
            flash('Please tick the box to agree to the Privacy Policy.')
        else:
            db = get_db()
            db.execute('UPDATE users SET privacy_accepted_at = CURRENT_TIMESTAMP WHERE id = %s', (user['id'],))
            db.commit()
            db.close()
            session['privacy_ok'] = True
            return redirect(next_url)
    return render_template('privacy_accept.html', user=user, next_url=next_url)

_site_stats = {'at': 0, 'stats': None}

def site_stats():
    """Real usage counts for the homepage, cached for 10 minutes so every
    visit doesn't hit the database. None if the database can't be reached —
    the homepage then just leaves the numbers out."""
    if time.time() - _site_stats['at'] < 600:
        return _site_stats['stats']
    try:
        db = get_db()
        row = db.execute(
            '''
            SELECT
                (SELECT COUNT(*) FROM result_cards) AS shots,
                (SELECT COUNT(*) FROM point_play_history) AS points,
                (SELECT COUNT(*) FROM users) AS players
            '''
        ).fetchone()
        db.close()
        stats = dict(row)
    except Exception:
        app.logger.exception('Could not load homepage stats')
        stats = None
    _site_stats.update(at=time.time(), stats=stats)
    return stats

@app.route('/')
def index():
    user = get_current_user()
    quota = None
    if user:
        db = get_db()
        quota = allowance(db, user, 'analysis')
        db.close()
    return render_template('index.html', user=user, trial=is_guest(user),
                           is_admin=bool(user) and user['email'] == ADMIN_EMAIL,
                           stats=site_stats(), quota=quota)

@app.route('/try', methods=['GET', 'POST'])
def try_free():
    # Kept for old links and shared cards: everything now works from the
    # home page, account or not.
    if request.method == 'POST':
        return analyze()
    return redirect(url_for('index'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        db = get_db()
        blocked = bot_check(db, 'signup')
        db.commit()
        db.close()
        if blocked:
            flash(BOT_MESSAGES[blocked])
            return render_template('signup.html')
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        name = request.form.get('name', '').strip()
        if not email or not password or not name:
            flash('Please fill in all required fields.')
            return render_template('signup.html')
        if not request.form.get('agree_privacy'):
            flash('Please agree to the Privacy Policy to create your account.')
            return render_template('signup.html')
        db = get_db()
        existing = db.execute('SELECT id FROM users WHERE LOWER(email) = %s', (email,)).fetchone()
        if existing:
            flash('An account with that email already exists.')
            db.close()
            return render_template('signup.html')
        current = get_current_user()
        if current and current['is_guest']:
            # Turn this browser's guest account into the real one, so every
            # analysis, Point Play, and team it already has stays put.
            db.execute('''UPDATE users SET email = %s, password = %s, name = %s,
                          is_guest = FALSE, was_guest = TRUE,
                          privacy_accepted_at = CURRENT_TIMESTAMP WHERE id = %s''',
                       (email, hash_password(password), name, current['id']))
        else:
            db.execute('''INSERT INTO users (email, password, name, privacy_accepted_at)
                          VALUES (%s, %s, %s, CURRENT_TIMESTAMP)''',
                       (email, hash_password(password), name))
        db.commit()
        user = db.execute('SELECT * FROM users WHERE LOWER(email) = %s', (email,)).fetchone()

        # Coming from guest analyses: keep them in their history so signing
        # up doesn't throw away the results that convinced them.
        claim_guest_analyses(db, user['id'])
        if session.get('visitor_id'):
            db.execute('UPDATE users SET trial_visitor_id = %s WHERE id = %s', (session['visitor_id'], user['id']))
        db.commit()
        session['user_id'] = user['id']
        session['privacy_ok'] = True
        session.permanent = True
        db.close()
        return redirect(url_for('profile_setup'))
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        db = get_db()
        user = db.execute('SELECT * FROM users WHERE LOWER(email) = %s', (email,)).fetchone()
        if user and password_matches(user['password'], password):
            if not user['password'].startswith(('scrypt:', 'pbkdf2:')):
                db.execute('UPDATE users SET password = %s WHERE id = %s', (hash_password(password), user['id']))
            finish_sign_in(db, user)
            return redirect(url_for('index'))
        db.close()
        # Say which part is wrong — signup already reveals whether an email
        # has an account, so this gives nothing away and saves confusion.
        if user and not user['is_guest']:
            flash("That password doesn't match this email. Check it (passwords are case-sensitive), "
                  "or use \"Forgot password?\" below the password box to reset it.")
        else:
            flash("There's no account with that email. Double-check the spelling, or create a new account.")
    return render_template('login.html')

def finish_sign_in(db, user):
    """Signs this browser into `user`, bringing along anything it did as a
    guest. Commits and closes db."""
    claim_guest_analyses(db, user['id'])
    current = get_current_user()
    if current and current['is_guest'] and current['id'] != user['id']:
        merge_guest_into(db, current['id'], user['id'])
    db.commit()
    db.close()
    session['user_id'] = user['id']
    session['privacy_ok'] = bool(user['privacy_accepted_at'])
    session.permanent = True

_form_clock = URLSafeTimedSerializer(app.secret_key, salt='form-loaded-at')

@app.context_processor
def inject_bot_guard():
    # A signed "this form was loaded at" stamp for the speed check, and the
    # Turnstile key when the CAPTCHA is turned on.
    return {'form_stamp': _form_clock.dumps(time.time()), 'turnstile_site_key': TURNSTILE_SITE_KEY}

def turnstile_passed():
    """Asks Cloudflare whether the Turnstile check on this form passed.
    True when Turnstile is off. If Cloudflare can't be reached, lets the
    person through (and logs it) rather than locking real users out."""
    if not (TURNSTILE_SITE_KEY and TURNSTILE_SECRET_KEY):
        return True
    token = request.form.get('cf-turnstile-response', '')
    if not token:
        return False
    ip = (request.headers.get('X-Forwarded-For') or request.remote_addr or '').split(',')[0].strip()
    req = urllib.request.Request(
        'https://challenges.cloudflare.com/turnstile/v0/siteverify',
        data=urllib.parse.urlencode({'secret': TURNSTILE_SECRET_KEY, 'response': token, 'remoteip': ip}).encode(),
        method='POST')
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return bool(json.loads(resp.read()).get('success'))
    except Exception:
        app.logger.exception('Could not reach Turnstile; letting the submission through')
        return True

def bot_check(db, form):
    """Runs the bot checks on a signup or password-reset submission and
    records the result. Returns None if it looks like a person, else the
    reason: 'captcha', 'no_stamp', 'honeypot', 'too_fast' or 'rate'. Caller
    commits."""
    ip_hash = client_ip_hash()
    recent = db.execute(
        '''SELECT COUNT(*) AS n FROM form_submissions
           WHERE form = %s AND ip_hash = %s AND created_at > NOW() - INTERVAL '1 hour' ''', (form, ip_hash)
    ).fetchone()['n']
    try:
        loaded_at = _form_clock.loads(request.form.get('form_stamp', ''), max_age=7 * 86400)
    except BadData:
        # No stamp (a bot posting straight to the form) or an old one (a
        # page left open for days). The form comes back with a fresh stamp,
        # so a real person gets through on the next click.
        loaded_at = None
    human = turnstile_passed()
    if not human:
        reason = 'captcha'
    elif loaded_at is None:
        reason = 'no_stamp'
    elif request.form.get('tac_hp') and not (TURNSTILE_SITE_KEY and TURNSTILE_SECRET_KEY):
        # The hidden honeypot field only a bot would fill. When Turnstile is
        # on and already vouched for the person, trust it over the honeypot
        # (in case a browser autofilled the hidden field).
        reason = 'honeypot'
    elif time.time() - loaded_at < MIN_FORM_SECONDS:
        reason = 'too_fast'
    elif recent >= FORM_LIMITS_PER_HOUR[form]:
        reason = 'rate'
    else:
        reason = None
    db.execute('INSERT INTO form_submissions (form, ip_hash, outcome) VALUES (%s, %s, %s)',
               (form, ip_hash, reason or 'ok'))
    if reason:
        app.logger.info('Blocked %s submission: %s', form, reason)
    return reason

BOT_MESSAGES = {
    'captcha': "Please complete the quick check below and try again.",
    'honeypot': "Something went wrong. Please try again.",
    'no_stamp': "This page had expired. Please press the button again.",
    'too_fast': "That was quick! Please check your details and press the button again.",
    'rate': "Too many attempts from your network. Please try again in an hour.",
}

def send_email(to, subject, html, text):
    """Sends one email through Resend. Returns True if Resend accepted it."""
    if not RESEND_API_KEY:
        app.logger.error('RESEND_API_KEY is not set; could not email %s', to)
        return False
    req = urllib.request.Request(
        'https://api.resend.com/emails',
        data=json.dumps({'from': MAIL_FROM, 'to': [to], 'subject': subject,
                         'html': html, 'text': text}).encode('utf-8'),
        headers={'Authorization': f'Bearer {RESEND_API_KEY}',
                 'Content-Type': 'application/json',
                 'User-Agent': 'TennisAC/1.0'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            return True
    except urllib.error.HTTPError as e:
        app.logger.error('Resend refused email to %s: %s %s', to, e.code, e.read()[:500])
    except Exception:
        app.logger.exception('Could not reach Resend to email %s', to)
    return False

def reset_token_hash(token):
    return hashlib.sha256(token.encode()).hexdigest()

@app.route('/forgot', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        db = get_db()
        blocked = bot_check(db, 'forgot')
        db.commit()
        if blocked:
            db.close()
            return render_template('forgot_password.html', error=BOT_MESSAGES[blocked], email=email)
        user = db.execute('SELECT * FROM users WHERE LOWER(email) = %s AND NOT is_guest', (email,)).fetchone()
        if user:
            recent = db.execute(
                '''SELECT COUNT(*) AS n FROM password_resets
                   WHERE user_id = %s AND created_at > NOW() - INTERVAL '1 hour' ''', (user['id'],)
            ).fetchone()['n']
            if recent < RESETS_PER_HOUR:
                token = secrets.token_urlsafe(32)
                db.execute('''INSERT INTO password_resets (token_hash, user_id, expires_at)
                              VALUES (%s, %s, NOW() + %s * INTERVAL '1 hour')''',
                           (reset_token_hash(token), user['id'], RESET_LINK_HOURS))
                db.commit()
                link = f"{SITE_URL}{url_for('reset_password', token=token)}"
                send_email(
                    user['email'], 'Reset your TennisAC password',
                    render_template('email_reset.html', name=user['name'], link=link, hours=RESET_LINK_HOURS),
                    render_template('email_reset.txt', name=user['name'], link=link, hours=RESET_LINK_HOURS),
                )
        db.close()
        # Same answer whether or not the email has an account.
        return render_template('forgot_password.html', sent=True, email=email)
    return render_template('forgot_password.html')

def valid_reset(db, token):
    return db.execute(
        '''SELECT r.token_hash, u.* FROM password_resets r JOIN users u ON u.id = r.user_id
           WHERE r.token_hash = %s AND r.used_at IS NULL AND r.expires_at > NOW()''',
        (reset_token_hash(token),)
    ).fetchone()

@app.route('/reset/<token>', methods=['GET', 'POST'])
def reset_password(token):
    db = get_db()
    user = valid_reset(db, token)
    if not user:
        db.close()
        return render_template('reset_password.html', invalid=True)
    if request.method == 'POST':
        password = request.form.get('password', '')
        if not password:
            flash('Please choose a new password.')
        elif password != request.form.get('confirm', ''):
            flash("Those two passwords don't match. Try again.")
        else:
            db.execute('UPDATE users SET password = %s WHERE id = %s', (hash_password(password), user['id']))
            # This link is now spent, and so is any other one still out there.
            db.execute('UPDATE password_resets SET used_at = NOW() WHERE user_id = %s AND used_at IS NULL',
                       (user['id'],))
            finish_sign_in(db, user)
            return render_template('reset_password.html', done=True, name=user['name'])
    db.close()
    return render_template('reset_password.html', token=token, name=user['name'])

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

def save_profile(user):
    """Saves the profile form (setup and edit share it)."""
    user_id = user['id']
    shot_order = ", ".join(f"{i}. {request.form.get(f'shot{i}', '')}" for i in range(1, 7))
    hand = request.form.get('dominant_hand')
    if hand not in ('Right', 'Left'):
        hand = None  # unknown: the analysis guesses from which wrist moves fastest
    coach_style = request.form.get('coach_style')
    if coach_style not in COACHING_STYLES:
        coach_style = None  # the default, balanced coach
    if not can(user, 'coach_style'):
        coach_style = user['coach_style']  # picking a style is an Ace feature
    db = get_db()
    db.execute('''UPDATE users SET play_like=%s, utr=%s, player_type=%s, tactical_pref=%s,
                  racquet=%s, dominant_hand=%s, backhand_style=%s, best_shot=%s,
                  point_length=%s, shot_order=%s, coach_style=%s WHERE id=%s''',
               (request.form.get('play_like'), request.form.get('utr'),
                request.form.get('player_type'), request.form.get('tactical_pref'),
                request.form.get('racquet'), hand,
                request.form.get('backhand_style'), request.form.get('best_shot'),
                request.form.get('point_length'), shot_order, coach_style, user_id))
    db.commit()
    db.close()

@app.route('/profile/setup', methods=['GET', 'POST'])
def profile_setup():
    user = get_or_create_user()
    if request.method == 'POST':
        save_profile(user)
        return redirect(url_for('index'))
    saved_shots = parse_shot_order(user['shot_order'])
    return render_template('profile_setup.html', user=user, saved_shots=saved_shots, styles=COACHING_STYLES)

@app.route('/profile/edit', methods=['GET', 'POST'])
def profile_edit():
    user = get_or_create_user()
    if request.method == 'POST':
        save_profile(user)
        return redirect(url_for('index'))
    saved_shots = parse_shot_order(user['shot_order'])
    return render_template('profile_setup.html', user=user, edit=True, saved_shots=saved_shots, styles=COACHING_STYLES)

def delete_account_data(db, user, visitor_ids):
    """Erases an account and everything tied to it, as the privacy policy
    promises. Teams the user coaches go too (members' own results stay
    with them). Caller commits."""
    uid = user['id']
    visitor_ids = [v for v in visitor_ids if v]
    cancel_subscription(user)
    cards = '(SELECT token FROM result_cards WHERE user_id = %s OR visitor_id = ANY(%s))'
    db.execute(f'DELETE FROM share_events WHERE token IN {cards}', (uid, visitor_ids))
    db.execute('DELETE FROM result_cards WHERE user_id = %s OR visitor_id = ANY(%s)', (uid, visitor_ids))
    db.execute('''DELETE FROM coach_reviews WHERE coach_id = %s
                  OR analysis_id IN (SELECT id FROM analysis_history WHERE user_id = %s)''', (uid, uid))
    db.execute('DELETE FROM analysis_history WHERE user_id = %s', (uid,))
    db.execute('DELETE FROM point_play_history WHERE user_id = %s', (uid,))
    db.execute('DELETE FROM team_members WHERE user_id = %s', (uid,))
    db.execute('DELETE FROM teams WHERE coach_id = %s', (uid,))  # members cascade
    db.execute('DELETE FROM trial_uses WHERE visitor_id = ANY(%s)', (visitor_ids,))
    db.execute('DELETE FROM password_resets WHERE user_id = %s', (uid,))
    db.execute('DELETE FROM coach_applications WHERE user_id = %s', (uid,))
    db.execute('DELETE FROM chat_messages WHERE user_id = %s', (uid,))
    db.execute('DELETE FROM users WHERE id = %s', (uid,))

@app.route('/account/delete', methods=['GET', 'POST'])
def delete_account():
    user = get_current_user()
    if not user or user['is_guest']:
        return redirect(url_for('index'))
    db = get_db()
    coached = db.execute(
        '''SELECT t.name, COUNT(m.user_id) AS players FROM teams t
           LEFT JOIN team_members m ON m.team_id = t.id
           WHERE t.coach_id = %s GROUP BY t.id, t.name ORDER BY t.name''', (user['id'],)
    ).fetchall()
    if request.method == 'POST':
        if not password_matches(user['password'], request.form.get('password', '')):
            db.close()
            flash("That password isn't right. Your account has not been deleted.")
            return render_template('account_delete.html', user=user, coached=coached)
        delete_account_data(db, user, [user['trial_visitor_id'], session.get('visitor_id')])
        db.commit()
        db.close()
        session.clear()
        return render_template('account_delete.html', deleted=True)
    db.close()
    return render_template('account_delete.html', user=user, coached=coached)

@app.route('/analyze', methods=['POST'])
def analyze():
    user = get_or_create_user()

    if 'video' not in request.files:
        return redirect(url_for('index'))

    file = request.files['video']
    shot_type = request.form.get('shot_type', 'serve')
    if shot_type not in ('serve', 'forehand', 'backhand', 'rally'):
        shot_type = 'serve'

    if file.filename == '' or not allowed_file(file.filename):
        return redirect(url_for('index'))

    db = get_db()
    quota = allowance(db, user, 'analysis')
    db.close()
    if quota['left'] == 0:
        flash(out_of('analysis', quota['limit']))
        return redirect(url_for('pricing'))

    ball_physics, fence_view = None, False
    started = time.time()
    timing = {}
    with uploaded_video(file) as filepath:
        timing['upload_mb'] = round(os.path.getsize(filepath) / 1e6, 1)
        metrics = process_video(filepath, shot_type, dominant_hand=user['dominant_hand'])
        timing['pose'] = round(time.time() - started, 1)
        # Filmed from the fence with the whole court in view? Then the ball
        # can be measured too — speed, spin, depth, net clearance — same as
        # Point Play. Otherwise skip it rather than show shaky numbers.
        if not metrics.get('error'):
            try:
                fence_view = court_fully_visible(filepath)
                # Ball speed and spin are an Ace feature (and double the work).
                if fence_view and can(user, 'ball_physics'):
                    ball_physics = analyze_point_ball_physics(filepath, dominant_hand=user['dominant_hand'])
            except Exception:
                print("[TennisAC] Ball physics failed on /analyze:\n" + traceback.format_exc())
                ball_physics = None
            timing['ball'] = round(time.time() - started - timing['pose'], 1)
        you_vs = pro_photo = stages = None
        if not metrics.get('error') and shot_type in VS_LIVE and metrics.get('key_moments'):
            # A pro photo of a moment this video has (any moment for the
            # teaser), then the player's own frame at that same moment.
            paid = can(user, 'vs_pro')
            db = get_db()
            # Only moments the player's frame clearly shows: a trophy
            # position is never set next to a pro at contact.
            facings = {m: facing_angle(k['world']) for m, k in metrics['key_moments'].items()
                       if moment_ok(k['pose'], k.get('hand', metrics.get('hitting_hand')), shot_type, m)}
            if paid and shot_type == 'serve':
                # The serve stage by stage: the player's frame of each stage
                # next to a pro photo of that same stage.
                # A pro photo of every stage, even one the video doesn't show
                # clearly (matched to the camera angle where it does).
                pros = find_stage_photos(db, shot_type, user['play_like'],
                                         {s: facings.get(s) for s in SERVE_STAGES})
                db.close()
                try:
                    pictures = moment_pictures(filepath, metrics, shot_type, list(facings))
                except Exception:
                    print("[TennisAC] You-vs-pro pictures failed:\n" + traceback.format_exc(), flush=True)
                    pictures = {}
                stages = [{'key': s, 'title': STAGE_TITLES[s], 'you': pictures.get(s), 'pro': pros.get(s)}
                          for s in SERVE_STAGES]
                if not any(s['you'] for s in stages):
                    stages = None
            else:
                pro_photo = find_pro_photo(db, shot_type, user['play_like'], facings if paid else None) if facings or not paid else None
                db.close()
                if pro_photo and paid:
                    try:
                        you_vs = moment_pictures(filepath, metrics, shot_type, [pro_photo['moment']]).get(pro_photo['moment'])
                    except Exception:
                        print("[TennisAC] You-vs-pro picture failed:\n" + traceback.format_exc(), flush=True)
    # How long each step took, in Render's logs, to see what makes people wait.
    print(f"[TennisAC] /analyze timing: shot={shot_type} upload={timing['upload_mb']}MB "
          f"pose={timing['pose']}s ball={timing.get('ball', 0)}s fence={fence_view} "
          f"total={round(time.time() - started, 1)}s player_size={metrics.get('player_size')} "
          f"error={metrics.get('error')}", flush=True)
    if metrics.get('error'):
        flash(metrics.get('error_message', UNREADABLE_VIDEO_MSG))
        return redirect(url_for('index') + '#analyze')

    profile = {
        'name': user['name'],
        'play_like': user['play_like'],
        'utr': user['utr'],
        'player_type': user['player_type'],
        'tactical_pref': user['tactical_pref'],
        'dominant_hand': user['dominant_hand'],
        'backhand_style': user['backhand_style'],
        'best_shot': user['best_shot'],
        'point_length': user['point_length'],
        'shot_order': user['shot_order'],
    }

    if is_guest(user) and not user['play_like']:
        profile = None  # no profile yet: skip the "Here's your analysis, Guest" intro
    feedback = generate_feedback(metrics, shot_type, profile=profile)

    db = get_db()
    db.execute(
        '''
        INSERT INTO analysis_history
        (user_id, shot_type, overall_score, overall_label, scores_json, scoring_version)
        VALUES (%s, %s, %s, %s, %s, %s)
        ''',
        (
            user['id'],
            shot_type,
            feedback.get('overall_score'),
            feedback.get('overall_label'),
            json.dumps(feedback.get('scores', {})),
            SCORING_VERSION,
        )
    )
    token = create_result_card(db, shot_type, feedback, user_id=user['id'])
    db.commit()
    pro_tips = find_pro_tips(db, topics_for_shot(feedback['scores']), shot_type)
    greats = find_quotes(db, topics_for_shot(feedback['scores']), shot_type)
    db.close()

    return render_template(
        'results.html',
        metrics=metrics,
        feedback=feedback,
        shot_type=shot_type,
        user=user,
        trial=is_guest(user),
        card_token=token,
        fence_view=fence_view,
        ball_physics=ball_physics,
        trajectory_svg=safe_trajectory_svg(ball_physics),
        pro_tips=pro_tips,
        ball_locked=fence_view and not can(user, 'ball_physics'),
        greats=greats,
        vs=({'stages': stages, 'goal': user['play_like']} if stages
            else {'you': you_vs, 'pro': pro_photo, 'goal': user['play_like']} if pro_photo and (you_vs or not can(user, 'vs_pro'))
            # No pro photo of the same moment: say so rather than show a mismatch.
            else {'missing': True} if shot_type in VS_LIVE and can(user, 'vs_pro') else None),
        analyses_left=None if quota['left'] is None else quota['left'] - 1,
        analyses_limit=quota['limit'],
    )

@app.route('/point-play', methods=['GET', 'POST'])
def point_play():
    user = get_or_create_user()
    if request.method == 'POST':
        if 'video' not in request.files:
            return redirect(url_for('point_play'))
        file = request.files['video']
        point_result = request.form.get('point_result', 'lost')
        point_context = request.form.get('point_context', '').strip()
        if file.filename == '' or not allowed_file(file.filename):
            return redirect(url_for('point_play'))
        db = get_db()
        quota = allowance(db, user, 'point_play')
        db.close()
        if quota['left'] == 0:
            flash(out_of('point_play', quota['limit']))
            return redirect(url_for('pricing'))
        # Get motion data from video, plus real per-shot ball physics
        # (speed, depth, net clearance, spin, heaviness) tracked straight
        # off the pixels — both need the file before it's cleaned up.
        with uploaded_video(file) as filepath:
            motion_metrics = process_video(filepath, 'rally', dominant_hand=user['dominant_hand'])
            try:
                ball_physics = analyze_point_ball_physics(filepath, dominant_hand=user['dominant_hand'])
            except Exception:
                # Ball/swing tracking is the most fragile part (it depends on the
                # clip and on OpenCV/MediaPipe versions). If it breaks, still give
                # the player their coaching instead of an "Internal Server Error",
                # and log the real error for Render's Logs tab.
                print("[TennisAC] Ball physics failed:\n" + traceback.format_exc())
                ball_physics = None
        # Only an unreadable file stops Point Play — if the body mechanics
        # couldn't be read (player small or far away), the point breakdown
        # and ball physics are still worth showing.
        if motion_metrics.get('error') == 'unreadable':
            flash(motion_metrics['error_message'])
            return redirect(url_for('point_play'))
        # Build profile
        profile = {
            'name': user['name'], 'play_like': user['play_like'],
            'utr': user['utr'], 'player_type': user['player_type'],
            'tactical_pref': user['tactical_pref'], 'dominant_hand': user['dominant_hand'],
            'backhand_style': user['backhand_style'], 'best_shot': user['best_shot'],
            'point_length': user['point_length'], 'shot_order': user['shot_order'],
            'coach_style': user['coach_style'] if can(user, 'coach_style') else None,
        }
        # Run AI analysis
        analysis = analyze_point_with_ai(motion_metrics, point_result, point_context, profile, ball_physics=ball_physics)
        trajectory_svg = safe_trajectory_svg(ball_physics)
        db = get_db()
        play = db.execute(
            '''INSERT INTO point_play_history
               (user_id, point_result, point_context, analysis_json, ball_physics_json, trajectory_svg)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING id''',
            (user['id'], point_result, point_context[:2000], json.dumps(analysis),
             # numpy scalars (np.bool_, np.int64) from the trackers -> plain JSON
             json.dumps(ball_physics, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) if ball_physics else None,
             trajectory_svg),
        ).fetchone()
        db.commit()
        pro_tips = find_pro_tips(db, topics_for_point(analysis), 'point')
        db.close()
        return render_template('point_play_results.html',
                               analysis=analysis,
                               point_result=point_result,
                               ball_physics=ball_physics,
                               trajectory_svg=trajectory_svg,
                               user=user,
                               chat_play_id=play['id'],
                               pro_tips=pro_tips,
                               fresh=True)
    db = get_db()
    quota = allowance(db, user, 'point_play')
    db.close()
    return render_template('point_play.html', user=user, quota=quota)

def load_point_plays(user_id):
    db = get_db()
    rows = db.execute(
        '''SELECT id, point_result, point_context, analysis_json, created_at
           FROM point_play_history WHERE user_id = %s ORDER BY created_at DESC''', (user_id,)
    ).fetchall()
    db.close()
    out = []
    for r in rows:
        row = dict(r)
        try:
            breakdown = (json.loads(row['analysis_json'] or '{}').get('breakdown') or [''])
        except (TypeError, ValueError, AttributeError):
            breakdown = ['']
        first = breakdown[0] if breakdown else ''
        # Newer plays store each item as {text, detail}; older ones as plain text.
        row['summary'] = first.get('text', '') if isinstance(first, dict) else first
        out.append(row)
    return out

@app.route('/point-play/<int:play_id>')
def point_play_saved(play_id):
    """A saved Point Play result, for the player or their coach."""
    user = get_or_create_user()
    db = get_db()
    play = db.execute('SELECT * FROM point_play_history WHERE id = %s', (play_id,)).fetchone()
    allowed = play is not None and can_view_player(db, user, play['user_id'])
    if not allowed:
        db.close()
        abort(404)
    analysis, ball_physics = load_play(play)
    pro_tips = find_pro_tips(db, topics_for_point(analysis), 'point')
    db.close()
    # The chat is the player's own; a coach viewing it sees the analysis only.
    chat_play_id = play_id if play['user_id'] == user['id'] else None
    return render_template('point_play_results.html', analysis=analysis, point_result=play['point_result'],
                           ball_physics=ball_physics, trajectory_svg=play['trajectory_svg'], user=user,
                           chat_play_id=chat_play_id, pro_tips=pro_tips)

def load_play(play):
    """A saved point's analysis and ball physics, parsed."""
    try:
        return (json.loads(play['analysis_json'] or '{}'),
                json.loads(play['ball_physics_json']) if play['ball_physics_json'] else None)
    except (TypeError, ValueError):
        return {}, None

@app.route('/point-play/<int:play_id>/chat', methods=['POST'])
def point_play_chat(play_id):
    """The coach chat about one Point Play point. Only the player who
    played it can ask, under the same hourly cap as the shot chat."""
    db = get_db()
    play = db.execute('SELECT * FROM point_play_history WHERE id = %s', (play_id,)).fetchone()
    if not play or play['user_id'] != session.get('user_id'):
        db.close()
        return {'error': "You can only ask about your own points."}, 403
    user = db.execute('SELECT * FROM users WHERE id = %s', (play['user_id'],)).fetchone()
    analysis, ball_physics = load_play(play)
    pro_tips = find_pro_tips(db, topics_for_point(analysis), 'point')
    db.close()
    context = build_point_context(play['point_result'], play['point_context'], analysis,
                                  describe_ball_physics(ball_physics), chat_profile(user))
    return run_chat(context + "\n\n" + pro_tips_text(pro_tips), 'point', user)


def load_history(user_id):
    """A player's saved analyses, newest first, each with its per-metric
    breakdown (Contact Height, Arm Extension, etc.) parsed for display."""
    db = get_db()
    history = db.execute(
        'SELECT * FROM analysis_history WHERE user_id = %s ORDER BY created_at DESC',
        (user_id,)
    ).fetchall()
    reviews = db.execute(
        '''SELECT r.analysis_id, r.coach_id, r.metrics_json, u.name AS coach_name
           FROM coach_reviews r JOIN users u ON u.id = r.coach_id
           JOIN analysis_history a ON a.id = r.analysis_id
           WHERE a.user_id = %s ORDER BY r.updated_at''', (user_id,)
    ).fetchall()
    db.close()
    by_analysis = {}
    for r in reviews:
        verdicts = json.loads(r['metrics_json'] or '{}').values()
        by_analysis.setdefault(r['analysis_id'], []).append(
            {'coach_id': r['coach_id'], 'coach_name': r['coach_name'], 'agreement': agreement(verdicts)})
    rows = []
    for item in history:
        row = dict(item)
        try:
            row['scores'] = json.loads(row['scores_json']) if row['scores_json'] else {}
        except (TypeError, ValueError):
            row['scores'] = {}
        row['phases'] = build_phases(row['shot_type'], row['scores'])
        row['reviews'] = by_analysis.get(row['id'], [])
        rows.append(row)
    return rows

@app.route('/progress')
def progress():
    user = get_or_create_user()
    history = load_history(user['id'])
    return render_template('progress.html', user=user, player=user, history=history,
                           trends=progress_summary(history), window=WINDOW, meaningful=MEANINGFUL_CHANGE,
                           point_plays=load_point_plays(user['id']))

# ── Coach mode ────────────────────────────────────────────────────────────

JOIN_CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'  # no 0/O or 1/I mix-ups

@app.template_filter('nicedate')
def nicedate(value):
    try:
        return value.strftime('%b %-d, %Y')
    except AttributeError:
        return value or ''

def can_view_player(db, viewer, player_id):
    """A player's analyses are visible to themselves and to the coach of
    any team they've joined."""
    if viewer['id'] == player_id:
        return True
    return db.execute(
        '''SELECT 1 FROM team_members m JOIN teams t ON t.id = m.team_id
           WHERE m.user_id = %s AND t.coach_id = %s LIMIT 1''', (player_id, viewer['id'])
    ).fetchone() is not None

@app.route('/compare')
def compare():
    """Before/after: two analyses of the same player side by side, metric
    by metric, so the effect of working on a fix is visible."""
    user = get_or_create_user()
    if not can(user, 'compare'):
        flash('Before & after compare is part of TennisAC Ace.')
        return redirect(url_for('pricing'))
    try:
        ids = [int(request.args['a']), int(request.args['b'])]
    except (KeyError, ValueError):
        abort(404)
    db = get_db()
    rows = db.execute('SELECT * FROM analysis_history WHERE id = ANY(%s)', (ids,)).fetchall()
    if len(rows) != 2 or rows[0]['user_id'] != rows[1]['user_id'] or not can_view_player(db, user, rows[0]['user_id']):
        db.close()
        abort(404)
    player = db.execute('SELECT * FROM users WHERE id = %s', (rows[0]['user_id'],)).fetchone()
    db.close()
    before, after = sorted((dict(r) for r in rows), key=lambda r: r['created_at'])
    for r in (before, after):
        try:
            r['scores'] = json.loads(r['scores_json']) if r['scores_json'] else {}
        except (TypeError, ValueError):
            r['scores'] = {}
    names = list(after['scores']) + [n for n in before['scores'] if n not in after['scores']]
    metrics = []
    for n in names:
        b, a = before['scores'].get(n, {}), after['scores'].get(n, {})
        delta = (round(a['score'] - b['score'], 1)
                 if isinstance(a.get('score'), (int, float)) and isinstance(b.get('score'), (int, float)) else None)
        metrics.append({'name': n, 'before': b, 'after': a, 'delta': delta})
    overall_delta = (round(after['overall_score'] - before['overall_score'], 1)
                     if after['overall_score'] is not None and before['overall_score'] is not None else None)
    return render_template('compare.html', user=user, player=player, before=before, after=after,
                           metrics=metrics, overall_delta=overall_delta)

def coached_team(db, team_id, user):
    return db.execute('SELECT * FROM teams WHERE id = %s AND coach_id = %s', (team_id, user['id'])).fetchone()

@app.route('/teams')
def teams():
    user = get_or_create_user()
    db = get_db()
    coaching = db.execute(
        '''SELECT t.*, COUNT(m.user_id) AS players
           FROM teams t LEFT JOIN team_members m ON m.team_id = t.id
           WHERE t.coach_id = %s GROUP BY t.id ORDER BY t.created_at''', (user['id'],)
    ).fetchall()
    member_of = db.execute(
        '''SELECT t.*, u.name AS coach_name
           FROM team_members m JOIN teams t ON t.id = m.team_id JOIN users u ON u.id = t.coach_id
           WHERE m.user_id = %s ORDER BY m.joined_at''', (user['id'],)
    ).fetchall()
    db.close()
    return render_template('teams.html', user=user, coaching=coaching, member_of=member_of)

@app.route('/teams/create', methods=['POST'])
def create_team():
    user = get_or_create_user()
    if not can(user, 'create_team'):
        if not is_verified_coach(user):
            flash('Making a team is for verified coaches. Apply here and we will get back to you.')
            return redirect(url_for('coach_apply'))
        flash('Making teams is part of the TennisAC Coach plan. Your players join for free.')
        return redirect(url_for('pricing'))
    name = request.form.get('name', '').strip()[:80]
    if not name:
        flash('Give your team a name.')
        return redirect(url_for('teams'))
    db = get_db()
    take_display_name(db, user)
    for _ in range(10):
        code = ''.join(secrets.choice(JOIN_CODE_ALPHABET) for _ in range(6))
        if not db.execute('SELECT 1 FROM teams WHERE join_code = %s', (code,)).fetchone():
            break
    team = db.execute('INSERT INTO teams (name, coach_id, join_code) VALUES (%s, %s, %s) RETURNING id',
                      (name, user['id'], code)).fetchone()
    db.commit()
    db.close()
    return redirect(url_for('team_detail', team_id=team['id']))

@app.route('/teams/join', methods=['POST'])
def join_team():
    user = get_or_create_user()
    code = ''.join(ch for ch in request.form.get('code', '').upper() if ch.isalnum())
    db = get_db()
    team = db.execute('SELECT * FROM teams WHERE join_code = %s', (code,)).fetchone()
    if not team:
        db.close()
        flash("That team code didn't match a team. Check it with your coach and try again.")
        return redirect(url_for('teams'))
    take_display_name(db, user)
    db.execute('INSERT INTO team_members (team_id, user_id) VALUES (%s, %s) ON CONFLICT DO NOTHING',
               (team['id'], user['id']))
    db.commit()
    db.close()
    flash(f"You joined {team['name']}. Your coach can now see your analyses.")
    return redirect(url_for('teams'))

@app.route('/teams/<int:team_id>/leave', methods=['POST'])
def leave_team(team_id):
    user = get_or_create_user()
    db = get_db()
    db.execute('DELETE FROM team_members WHERE team_id = %s AND user_id = %s', (team_id, user['id']))
    db.commit()
    db.close()
    flash("You left the team. That coach can no longer see your analyses.")
    return redirect(url_for('teams'))

@app.route('/teams/<int:team_id>')
def team_detail(team_id):
    user = get_or_create_user()
    db = get_db()
    team = coached_team(db, team_id, user)
    if not team:
        db.close()
        abort(404)
    roster = db.execute(
        '''SELECT u.id, u.name, u.email, u.utr, m.joined_at,
                  COUNT(a.id) AS analyses, MAX(a.created_at) AS last_active
           FROM team_members m JOIN users u ON u.id = m.user_id
           LEFT JOIN analysis_history a ON a.user_id = u.id
           WHERE m.team_id = %s GROUP BY u.id, m.joined_at ORDER BY u.name''', (team_id,)
    ).fetchall()
    players = []
    for r in roster:
        p = dict(r)
        recent = db.execute(
            '''SELECT shot_type, overall_score FROM analysis_history
               WHERE user_id = %s AND overall_score IS NOT NULL ORDER BY created_at DESC LIMIT 6''', (r['id'],)
        ).fetchall()
        p['latest'] = recent[0] if recent else None
        p['point_plays'] = db.execute('SELECT COUNT(*) AS n FROM point_play_history WHERE user_id = %s',
                                      (r['id'],)).fetchone()['n']
        # Trend: last three scores against the three before them.
        if len(recent) >= 4:
            new = [x['overall_score'] for x in recent[:3]]
            old = [x['overall_score'] for x in recent[3:]]
            p['trend'] = round(sum(new) / len(new) - sum(old) / len(old), 1)
        else:
            p['trend'] = None
        players.append(p)
    db.close()
    return render_template('team.html', user=user, team=team, players=players)

@app.route('/teams/<int:team_id>/players/<int:player_id>')
def team_player(team_id, player_id):
    user = get_or_create_user()
    db = get_db()
    team = coached_team(db, team_id, user)
    player = db.execute(
        '''SELECT u.* FROM team_members m JOIN users u ON u.id = m.user_id
           WHERE m.team_id = %s AND m.user_id = %s''', (team_id, player_id)
    ).fetchone() if team else None
    db.close()
    if not player:
        abort(404)
    history = load_history(player_id)
    return render_template('progress.html', user=user, player=player, team=team,
                           trends=progress_summary(history), window=WINDOW, meaningful=MEANINGFUL_CHANGE,
                           history=history, point_plays=load_point_plays(player_id))

@app.route('/teams/<int:team_id>/players/<int:player_id>/remove', methods=['POST'])
def remove_player(team_id, player_id):
    user = get_or_create_user()
    db = get_db()
    if coached_team(db, team_id, user):
        db.execute('DELETE FROM team_members WHERE team_id = %s AND user_id = %s', (team_id, player_id))
        db.commit()
    db.close()
    return redirect(url_for('team_detail', team_id=team_id))

# ── Plans & billing ───────────────────────────────────────────────────────

USAGE_TABLES = {'analysis': 'analysis_history', 'point_play': 'point_play_history', 'chat': 'chat_messages'}
USAGE_WORDS = {'analysis': 'shot analyses', 'point_play': 'Point Play analyses', 'chat': 'coach chat messages'}

def used_this_month(db, user_id, kind):
    return db.execute(
        f"SELECT COUNT(*) AS n FROM {USAGE_TABLES[kind]} "
        "WHERE user_id = %s AND created_at >= date_trunc('month', LOCALTIMESTAMP)", (user_id,)
    ).fetchone()['n']

def allowance(db, user, kind):
    """What's left of this month's allowance: {'limit', 'used', 'left'};
    limit and left are None on a paid plan."""
    limit = monthly_limit(user, kind)
    if limit is None:
        return {'limit': None, 'used': None, 'left': None}
    used = used_this_month(db, user['id'], kind)
    return {'limit': limit, 'used': used, 'left': max(0, limit - used)}

def out_of(kind, limit):
    return (f"You've used all {limit} free {USAGE_WORDS[kind]} for this month. "
            f"They reset on the 1st, or go Ace for unlimited.")

app.jinja_env.globals.update(can=can, is_paid=is_paid, plan_name=plan_name, PLANS=PLANS, PAYWALL=PAYWALL,
                             is_verified_coach=is_verified_coach, has_coach_plan=has_coach_plan)

def payments_ready(plan):
    return bool(STRIPE_SECRET_KEY and STRIPE_PRICES[(plan, 'monthly')] and STRIPE_PRICES[(plan, 'yearly')])

def stripe_call(method, path, params=None):
    """One Stripe API request (form-encoded, as Stripe expects). Nested
    params use Stripe's bracket keys, e.g. 'line_items[0][price]'."""
    data = urllib.parse.urlencode(params or {}).encode() if method == 'POST' else None
    req = urllib.request.Request('https://api.stripe.com/v1/' + path, data=data, method=method,
                                 headers={'Authorization': 'Bearer ' + STRIPE_SECRET_KEY})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())

def cancel_subscription(user):
    """Stops billing right away (used when an account is deleted)."""
    if not (STRIPE_SECRET_KEY and user.get('stripe_subscription_id')):
        return
    try:
        stripe_call('DELETE', 'subscriptions/' + user['stripe_subscription_id'])
    except Exception:
        print("[TennisAC] Couldn't cancel Stripe subscription:\n" + traceback.format_exc(), flush=True)

@app.route('/pricing')
def pricing():
    user = get_current_user()
    usage = None
    if user and not is_paid(user):
        db = get_db()
        usage = {k: allowance(db, user, k) for k in ('analysis', 'point_play', 'chat')}
        db.close()
    return render_template('pricing.html', user=user, usage=usage, features=PAID_FEATURES,
                           ready={p: payments_ready(p) for p in ('ace', 'coach')})

@app.route('/billing/checkout', methods=['POST'])
def billing_checkout():
    """Sends the player to Stripe's hosted checkout for a plan."""
    user = get_current_user()
    plan = request.form.get('plan')
    interval = request.form.get('interval')
    if not user or user['is_guest']:
        flash('Create a free account first, then pick your plan. Everything you did as a guest comes with you.')
        return redirect(url_for('signup', next=url_for('pricing')))
    if (plan, interval) not in STRIPE_PRICES:
        abort(400)
    if plan == 'coach' and not is_verified_coach(user):
        flash('The coach plan is for verified coaches. Apply below and we will get back to you.')
        return redirect(url_for('coach_apply'))
    if is_paid(user):
        return redirect(url_for('account_plan'))
    if not payments_ready(plan):
        flash('Subscriptions are coming soon.')
        return redirect(url_for('pricing'))
    params = {
        'mode': 'subscription',
        'line_items[0][price]': STRIPE_PRICES[(plan, interval)],
        'line_items[0][quantity]': 1,
        'client_reference_id': str(user['id']),
        'metadata[plan]': plan,
        'subscription_data[metadata][plan]': plan,
        'subscription_data[metadata][user_id]': str(user['id']),
        'allow_promotion_codes': 'true',
        'success_url': SITE_URL + url_for('account_plan') + '?welcome=1',
        'cancel_url': SITE_URL + url_for('pricing'),
    }
    if user['stripe_customer_id']:
        params['customer'] = user['stripe_customer_id']
    else:
        params['customer_email'] = user['email']
    try:
        checkout = stripe_call('POST', 'checkout/sessions', params)
    except Exception:
        print("[TennisAC] Stripe checkout failed:\n" + traceback.format_exc(), flush=True)
        flash("Couldn't open checkout right now. Please try again in a minute.")
        return redirect(url_for('pricing'))
    return redirect(checkout['url'], code=303)

@app.route('/billing/portal', methods=['POST'])
def billing_portal():
    """Stripe's page for changing card, switching monthly/yearly or cancelling."""
    user = get_current_user()
    if not user or not user['stripe_customer_id'] or not STRIPE_SECRET_KEY:
        return redirect(url_for('account_plan'))
    try:
        portal = stripe_call('POST', 'billing_portal/sessions', {
            'customer': user['stripe_customer_id'], 'return_url': SITE_URL + url_for('account_plan')})
    except Exception:
        print("[TennisAC] Stripe portal failed:\n" + traceback.format_exc(), flush=True)
        flash("Couldn't open billing right now. Please try again in a minute.")
        return redirect(url_for('account_plan'))
    return redirect(portal['url'], code=303)

def stripe_signature_ok(payload, header, secret, tolerance=300):
    """Checks the Stripe-Signature header: an HMAC of '<timestamp>.<body>'
    with the webhook secret, made in the last few minutes."""
    try:
        parts = dict(p.split('=', 1) for p in header.split(',') if '=' in p)
        sigs = [p.split('=', 1)[1] for p in header.split(',') if p.startswith('v1=')]
        stamp = int(parts['t'])
    except (KeyError, ValueError, AttributeError):
        return False
    if abs(time.time() - stamp) > tolerance:
        return False
    expected = hmac.new(secret.encode(), f"{stamp}.".encode() + payload, hashlib.sha256).hexdigest()
    return any(hmac.compare_digest(expected, s) for s in sigs)

def _period_end(sub):
    # Newer Stripe API versions keep the period on the subscription item.
    end = sub.get('current_period_end') or next(
        (i.get('current_period_end') for i in (sub.get('items') or {}).get('data', []) if i.get('current_period_end')), None)
    return datetime.fromtimestamp(end, timezone.utc).replace(tzinfo=None) if end else None

def _interval(sub):
    for i in (sub.get('items') or {}).get('data', []):
        rec = (i.get('price') or {}).get('recurring') or {}
        if rec.get('interval'):
            return 'yearly' if rec['interval'] == 'year' else 'monthly'
    return None

@app.route('/stripe/webhook', methods=['POST'])
def stripe_webhook():
    """Stripe tells TennisAC when someone subscribes, renews, changes plan
    or cancels. Only signed events from Stripe are believed."""
    payload = request.get_data()
    if not STRIPE_WEBHOOK_SECRET or not stripe_signature_ok(payload, request.headers.get('Stripe-Signature', ''),
                                                            STRIPE_WEBHOOK_SECRET):
        return {'error': 'bad signature'}, 400
    event = json.loads(payload)
    obj = event['data']['object']
    db = get_db()
    if event['type'] == 'checkout.session.completed' and obj.get('mode') == 'subscription':
        plan = (obj.get('metadata') or {}).get('plan')
        if plan in ('ace', 'coach') and str(obj.get('client_reference_id') or '').isdigit():
            db.execute('''UPDATE users SET plan = %s, plan_status = 'active', plan_source = 'stripe',
                          plan_cancels = FALSE, stripe_customer_id = %s, stripe_subscription_id = %s
                          WHERE id = %s''',
                       (plan, obj.get('customer'), obj.get('subscription'), int(obj['client_reference_id'])))
    elif event['type'] in ('customer.subscription.created', 'customer.subscription.updated',
                           'customer.subscription.deleted'):
        plan = (obj.get('metadata') or {}).get('plan')
        uid = (obj.get('metadata') or {}).get('user_id')
        ended = event['type'] == 'customer.subscription.deleted' or obj.get('status') in ('canceled', 'unpaid',
                                                                                          'incomplete_expired')
        where, key = ('id = %s', int(uid)) if str(uid or '').isdigit() else ('stripe_subscription_id = %s', obj['id'])
        if ended:
            # Only the subscription that ended: a newer one, or a plan
            # the admin gave, stays.
            db.execute(f'''UPDATE users SET plan = 'free', plan_status = 'canceled', plan_cancels = FALSE,
                           plan_renews_at = NULL WHERE {where} AND stripe_subscription_id = %s''', (key, obj['id']))
        elif plan in ('ace', 'coach'):
            db.execute(f'''UPDATE users SET plan = %s, plan_status = %s, plan_source = 'stripe',
                           plan_interval = %s, plan_renews_at = %s, plan_cancels = %s,
                           stripe_customer_id = %s, stripe_subscription_id = %s WHERE {where}''',
                       (plan, obj.get('status'), _interval(obj), _period_end(obj),
                        bool(obj.get('cancel_at_period_end')), obj.get('customer'), obj['id'], key))
    db.commit()
    db.close()
    return {'ok': True}

@app.route('/account/plan')
def account_plan():
    user = get_current_user()
    if not user or user['is_guest']:
        return redirect(url_for('pricing'))
    db = get_db()
    usage = {k: allowance(db, user, k) for k in ('analysis', 'point_play', 'chat')}
    application = db.execute('SELECT * FROM coach_applications WHERE user_id = %s ORDER BY created_at DESC LIMIT 1',
                             (user['id'],)).fetchone()
    db.close()
    return render_template('account_plan.html', user=user, usage=usage, application=application,
                           welcome=request.args.get('welcome'), words=USAGE_WORDS)

@app.route('/coach/apply', methods=['GET', 'POST'])
def coach_apply():
    """Coaches ask to be verified; the admin approves each one by hand."""
    user = get_current_user()
    if not user or user['is_guest']:
        flash('Create a free account first, then apply as a coach.')
        return redirect(url_for('signup', next=url_for('coach_apply')))
    if request.method == 'POST':
        f = {k: (request.form.get(k) or '').strip()[:300] for k in
             ('full_name', 'organization', 'role', 'certification', 'link')}
        note = (request.form.get('note') or '').strip()[:2000]
        if not f['full_name'] or not f['organization']:
            flash('Add your name and the academy, club or school you coach at.')
            return render_template('coach_apply.html', user=user, form=f, note=note)
        if user['coach_status'] == 'verified':
            return redirect(url_for('account_plan'))
        db = get_db()
        db.execute('''INSERT INTO coach_applications (user_id, full_name, organization, role, certification, link, note)
                      VALUES (%s, %s, %s, %s, %s, %s, %s)''',
                   (user['id'], f['full_name'], f['organization'], f['role'], f['certification'],
                    safe_url(f['link']) or None, note or None))
        db.execute("UPDATE users SET coach_status = 'pending' WHERE id = %s", (user['id'],))
        db.commit()
        db.close()
        flash("Thanks! We'll check your details and email you when you're verified, usually within a couple of days.")
        return redirect(url_for('account_plan'))
    return render_template('coach_apply.html', user=user, form={}, note='')

def email_coach_decision(coach, verified):
    """Tells a coach whether they were verified, as the coach page promises."""
    if verified:
        subject = "You're a verified coach on TennisAC"
        link, button = SITE_URL + (url_for('pricing') if PAYWALL else url_for('teams')), \
            ('See the coach plan' if PAYWALL else 'Create your team')
    else:
        subject = 'About your TennisAC coach application'
        link, button = SITE_URL + url_for('coach_apply'), 'Update your application'
    first = (coach['name'] or '').split()[0] if coach['name'] else 'there'
    args = dict(name=first, verified=verified, subject=subject, link=link, button=button)
    return send_email(coach['email'], subject, render_template('email_coach.html', **args),
                      render_template('email_coach.txt', **args))

@app.route('/admin/approvals', methods=['GET', 'POST'])
def admin_approvals():
    """Verify coaches, and give plans for free (e.g. NOVA during the pilot)."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    db = get_db()
    if request.method == 'POST':
        action = request.form.get('action')
        target = request.form.get('user_id', '')
        target = db.execute('SELECT * FROM users WHERE id = %s', (int(target),)).fetchone() if target.isdigit() else None
        if action == 'gift':
            email = (request.form.get('email') or '').strip().lower()
            target = db.execute('SELECT * FROM users WHERE LOWER(email) = %s AND NOT is_guest', (email,)).fetchone()
        if not target:
            flash('No account found.')
        elif action in ('verify', 'reject'):
            status = 'verified' if action == 'verify' else 'rejected'
            db.execute('UPDATE users SET coach_status = %s WHERE id = %s', (status, target['id']))
            db.execute('''UPDATE coach_applications SET status = %s, reviewed_at = CURRENT_TIMESTAMP
                          WHERE user_id = %s AND status = 'pending' ''', (status, target['id']))
            emailed = email_coach_decision(target, status == 'verified')
            flash(f"{target['name']} is {'now a verified coach' if status == 'verified' else 'not verified'}."
                  + (" We emailed them." if emailed else " (The email didn't send; check RESEND_API_KEY.)"))
        elif action == 'gift':
            plan = request.form.get('plan')
            if plan == 'free':
                db.execute('''UPDATE users SET plan = 'free', plan_status = NULL, plan_source = NULL
                              WHERE id = %s AND plan_source = 'gift' ''', (target['id'],))
                flash(f"Removed the free plan from {target['name']}. (Stripe subscriptions aren't touched.)")
            elif plan in ('ace', 'coach'):
                if plan == 'coach' and target['coach_status'] != 'verified':
                    flash(f"Verify {target['name']} as a coach first.")
                elif target['plan_source'] == 'stripe' and is_paid(target):
                    flash(f"{target['name']} already pays through Stripe.")
                else:
                    db.execute('''UPDATE users SET plan = %s, plan_status = 'active', plan_source = 'gift'
                                  WHERE id = %s''', (plan, target['id']))
                    flash(f"{target['name']} now has {PLANS[plan]['name']} for free.")
        db.commit()
        db.close()
        return redirect(url_for('admin_approvals'))
    applications = db.execute(
        '''SELECT a.*, u.email, u.name, u.coach_status FROM coach_applications a JOIN users u ON u.id = a.user_id
           ORDER BY (a.status = 'pending') DESC, a.created_at DESC LIMIT 200''').fetchall()
    # Coaches whose teams were made before verification existed.
    unverified_team_coaches = db.execute(
        '''SELECT u.id, u.name, u.email, COUNT(t.id) AS teams FROM teams t JOIN users u ON u.id = t.coach_id
           WHERE u.coach_status IS DISTINCT FROM 'verified' GROUP BY u.id ORDER BY u.name''').fetchall()
    paid = db.execute(
        '''SELECT id, name, email, plan, plan_status, plan_source, plan_interval, plan_renews_at, plan_cancels
           FROM users WHERE plan IN ('ace', 'coach') ORDER BY plan, name''').fetchall()
    db.close()
    return render_template('admin_approvals.html', user=user, applications=applications,
                           unverified_team_coaches=unverified_team_coaches, paid=paid)

# ── Coach review (coach-validated accuracy) ───────────────────────────────

@app.route('/analyses/<int:analysis_id>/review', methods=['GET', 'POST'])
def review_analysis(analysis_id):
    """A coach checks one of their player's analyses: is each score TennisAC
    gave right, partly right or wrong, and was the overall score fair?
    The player can't review their own; the admin can enter a review a
    coach gave in person."""
    user = get_or_create_user()
    db = get_db()
    analysis = db.execute('SELECT * FROM analysis_history WHERE id = %s', (analysis_id,)).fetchone()
    is_admin = user['email'] == ADMIN_EMAIL
    if (not analysis or is_guest(user) or analysis['user_id'] == user['id']
            or not (is_admin or can_view_player(db, user, analysis['user_id']))):
        db.close()
        abort(404)
    analysis = dict(analysis)
    try:
        analysis['scores'] = json.loads(analysis['scores_json']) if analysis['scores_json'] else {}
    except (TypeError, ValueError):
        analysis['scores'] = {}
    rated = [n for n, d in analysis['scores'].items() if isinstance(d.get('score'), (int, float))]
    back = safe_next(request.values.get('next')) if request.values.get('next') else url_for('teams')

    if request.method == 'POST':
        review = clean_review(request.form, rated)
        if not review['metrics'] and not review['overall']:
            db.close()
            flash('Mark at least one score, or say whether the overall score was fair.')
            return redirect(url_for('review_analysis', analysis_id=analysis_id, next=back))
        db.execute(
            '''INSERT INTO coach_reviews (analysis_id, coach_id, metrics_json, overall_verdict, coach_score, missed)
               VALUES (%s, %s, %s, %s, %s, %s)
               ON CONFLICT (analysis_id, coach_id) DO UPDATE SET
                 metrics_json = EXCLUDED.metrics_json, overall_verdict = EXCLUDED.overall_verdict,
                 coach_score = EXCLUDED.coach_score, missed = EXCLUDED.missed, updated_at = CURRENT_TIMESTAMP''',
            (analysis_id, user['id'], json.dumps(review['metrics']), review['overall'],
             review['coach_score'], review['missed']))
        db.commit()
        db.close()
        flash('Thanks, your review is saved. It helps make TennisAC more accurate.')
        return redirect(back)

    player = db.execute('SELECT name FROM users WHERE id = %s', (analysis['user_id'],)).fetchone()
    existing = db.execute('SELECT * FROM coach_reviews WHERE analysis_id = %s AND coach_id = %s',
                          (analysis_id, user['id'])).fetchone()
    db.close()
    if existing:
        existing = dict(existing, metrics=json.loads(existing['metrics_json'] or '{}'))
    phases = [p for p in build_phases(analysis['shot_type'], analysis['scores'])
              if any(n in rated for n in p['metrics'])]
    unphased = [n for n in rated if not any(n in p['metrics'] for p in phases)]
    if unphased:
        phases.append({'number': '+', 'name': 'Other scores', 'metrics': unphased})
    return render_template('review_analysis.html', user=user, analysis=analysis, player=player,
                           phases=phases, rated=rated, existing=existing, back=back,
                           verdict_labels=VERDICT_LABELS, overall_verdicts=OVERALL_VERDICTS)

@app.errorhandler(ServerBusy)
def server_busy(e):
    return render_template('error.html', user=get_current_user_safe(), title="Lots of players right now",
                           message="TennisAC is analyzing other players' videos. Give it a minute and upload again."), 503

@app.errorhandler(413)
def too_large(e):
    return render_template('error.html', user=get_current_user_safe(), title="That video is too big",
                           message="Videos need to be under 100 MB. Trim it to just the shot or point you want analyzed and try again."), 413

@app.errorhandler(404)
def not_found(e):
    return render_template('error.html', user=get_current_user_safe(), title="Page not found",
                           message="That link doesn't go anywhere. It may have been typed wrong."), 404

@app.errorhandler(Exception)
def unexpected_error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return e
    # Logged with a [TennisAC] tag so it's easy to find in Render's Logs tab.
    print("[TennisAC] Unexpected error on " + request.path + ":\n" + traceback.format_exc())
    return render_template('error.html', user=get_current_user_safe(), title="Something went wrong",
                           message="That one's on us, not you. Try again — if it keeps happening, let us know what you were doing."), 500

def get_current_user_safe():
    # Error pages must render even when the database is what failed.
    try:
        return get_current_user()
    except Exception:
        return None

@app.route('/r/<token>')
def shared_card(token):
    """Public, read-only card for a shared result — what other players
    see when someone posts their analysis. Shows no name or email."""
    db = get_db()
    card = db.execute('SELECT * FROM result_cards WHERE token = %s', (token,)).fetchone()
    if not card:
        db.close()
        abort(404)
    db.execute('UPDATE result_cards SET views = views + 1 WHERE token = %s', (token,))
    db.commit()
    db.close()

    scores = json.loads(card['scores_json'] or '{}')
    rated = [(name, d) for name, d in scores.items() if isinstance(d.get('score'), (int, float))]
    biggest_fix = min(rated, key=lambda item: item[1]['score']) if rated else None
    # Rebuilt from the saved scores, so cards shared before phases existed get them too.
    phases = build_phases(card['shot_type'], scores)
    fix_phase = next((p for p in phases if biggest_fix and biggest_fix[0] in p['metrics']), None)
    return render_template('shared_card.html', card=card, scores=scores, biggest_fix=biggest_fix,
                           phases=phases, fix_phase=fix_phase, user=get_current_user())

@app.route('/r/<token>/share', methods=['POST'])
def log_share(token):
    """Records that the owner shared this card. Only the person who got
    the result can log a share for it, so the metric can't be padded."""
    db = get_db()
    card = db.execute('SELECT user_id, visitor_id FROM result_cards WHERE token = %s', (token,)).fetchone()
    owner = card and ((card['user_id'] and card['user_id'] == session.get('user_id'))
                      or (card['visitor_id'] and card['visitor_id'] == session.get('visitor_id')))
    if owner:
        method = request.form.get('method', '')[:20]
        db.execute('INSERT INTO share_events (token, method) VALUES (%s, %s)', (token, method))
        db.commit()
    db.close()
    return ('', 204) if owner else ('', 403)

CHAT_LIMIT_PER_HOUR = 30

@app.route('/r/<token>/chat', methods=['POST'])
def coach_chat(token):
    """Answers the player's questions about one of their analyses. Only the
    person who got the result can chat about it, and each browser gets a
    capped number of messages an hour, since every reply costs an API call."""
    db = get_db()
    card = db.execute('SELECT * FROM result_cards WHERE token = %s', (token,)).fetchone()
    owner = card and ((card['user_id'] and card['user_id'] == session.get('user_id'))
                      or (card['visitor_id'] and card['visitor_id'] == session.get('visitor_id')))
    if not owner:
        db.close()
        return {'error': "You can only ask about your own analysis."}, 403
    user = db.execute('SELECT * FROM users WHERE id = %s', (card['user_id'],)).fetchone() if card['user_id'] else None
    scores = json.loads(card['scores_json'] or '{}')
    pro_tips = find_pro_tips(db, topics_for_shot(scores), card['shot_type'])
    db.close()

    phases = build_phases(card['shot_type'], scores)
    context = build_context(card['shot_type'], card['overall_score'], card['overall_label'],
                            scores, phases, find_mistakes(scores, phases), chat_profile(user))
    return run_chat(context + "\n\n" + pro_tips_text(pro_tips), 'shot', user)

@app.route('/r/<token>/greats', methods=['POST'])
def greats_notes(token):
    """The AI's notes on how each "From the greats" quote applies to this
    result (an Ace feature). Only the person who got the result can ask."""
    db = get_db()
    card = db.execute('SELECT * FROM result_cards WHERE token = %s', (token,)).fetchone()
    owner = card and ((card['user_id'] and card['user_id'] == session.get('user_id'))
                      or (card['visitor_id'] and card['visitor_id'] == session.get('visitor_id')))
    user = db.execute('SELECT * FROM users WHERE id = %s', (card['user_id'],)).fetchone() if owner and card['user_id'] else None
    if not owner or not can(user, 'greats'):
        db.close()
        return {'error': 'Not available.'}, 403
    ids = [int(i) for i in ((request.get_json(silent=True) or {}).get('ids') or [])[:5] if str(i).isdigit()]
    saved = json.loads(card['greats_json'] or '{}')
    missing = [i for i in ids if str(i) not in saved]
    if missing:
        quotes = [dict(q) for q in db.execute('SELECT * FROM great_quotes WHERE id = ANY(%s) AND active',
                                              (missing,)).fetchall()]
        for q in quotes:
            q['coach_name'] = GREAT_COACHES.get(q['coach_key'], {}).get('name', q['coach_key'])
            q['known_for'] = GREAT_COACHES.get(q['coach_key'], {}).get('known_for', '')
        scores = json.loads(card['scores_json'] or '{}')
        phases = build_phases(card['shot_type'], scores)
        context = build_context(card['shot_type'], card['overall_score'], card['overall_label'],
                                scores, phases, find_mistakes(scores, phases), chat_profile(user))
        notes = explain_quotes(quotes, context)
        if notes:
            saved.update({str(k): v for k, v in notes.items()})
            db.execute('UPDATE result_cards SET greats_json = %s WHERE token = %s', (json.dumps(saved), token))
            db.commit()
    db.close()
    return {'notes': {i: saved[str(i)] for i in ids if str(i) in saved}}

def chat_profile(user):
    """The player's profile for the coach chat, or None for a guest who
    hasn't filled one in."""
    if not user or (user['is_guest'] and not user['play_like']):
        return None
    return {k: user[k] for k in ('utr', 'player_type', 'play_like', 'tactical_pref', 'racquet', 'dominant_hand',
                                 'backhand_style', 'best_shot', 'point_length')}

def run_chat(context, kind, user):
    """One chat reply for the conversation the browser sent, under the
    per-browser hourly cap (every reply is an API call) and, on the free
    plan, the monthly allowance."""
    now = time.time()
    recent = [t for t in session.get('chat_times', []) if now - t < 3600]
    if len(recent) >= CHAT_LIMIT_PER_HOUR:
        return {'error': "That's a lot of questions for one hour. Take it to the court and come back later."}, 429
    if user:
        db = get_db()
        quota = allowance(db, user, 'chat')
        db.close()
    else:
        # Old guest results with no account behind them: count in the browser.
        month_key = 'chat_' + time.strftime('%Y-%m')
        quota = {'limit': FREE_LIMITS['chat'], 'left': max(0, FREE_LIMITS['chat'] - session.get(month_key, 0))}
    if quota['left'] == 0:
        return {'error': out_of('chat', quota['limit']), 'upgrade': url_for('pricing')}, 402
    coach_style = user['coach_style'] if user and can(user, 'coach_style') else None

    history = clean_history((request.get_json(silent=True) or {}).get('messages'))
    if history is None:
        return {'error': "Type a question for the coach."}, 400

    reply, error = ask_coach(context, history, kind=kind, coach_style=coach_style)
    if error:
        return {'error': error}, 502
    session['chat_times'] = recent + [now]
    if user:
        db = get_db()
        db.execute('INSERT INTO chat_messages (user_id, kind) VALUES (%s, %s)', (user['id'], kind))
        db.commit()
        db.close()
    else:
        session[month_key] = session.get(month_key, 0) + 1
    left = None if quota['left'] is None else quota['left'] - 1
    return {'reply': reply, 'left': left}

CHALLENGE_SHOTS = ('serve', 'forehand', 'backhand')

@app.route('/r/<token>/challenge', methods=['POST'])
def enter_challenge(token):
    user = get_or_create_user()
    if not can(user, 'challenge'):
        flash('Entering the #TennisACServeChallenge is part of TennisAC Ace.')
        return redirect(url_for('pricing'))
    db = get_db()
    name = take_display_name(db, user)
    parts = (name or GUEST_NAME).split()
    display = parts[0] + (f" {parts[-1][0]}." if len(parts) > 1 else '')
    card = db.execute('SELECT * FROM result_cards WHERE token = %s AND user_id = %s', (token, user['id'])).fetchone()
    if card and card['shot_type'] in CHALLENGE_SHOTS and card['overall_score'] is not None:
        db.execute('UPDATE result_cards SET challenge_name = %s WHERE token = %s', (display, token))
        db.commit()
        db.close()
        return redirect(url_for('challenge', shot=card['shot_type']))
    db.close()
    abort(404)

@app.route('/challenge')
def challenge():
    """Public leaderboard — each entrant's best entered score per shot."""
    shot = request.args.get('shot', 'serve')
    if shot not in CHALLENGE_SHOTS:
        shot = 'serve'
    db = get_db()
    board = db.execute(
        '''SELECT DISTINCT ON (user_id) user_id, token, challenge_name, overall_score, created_at
           FROM result_cards
           WHERE challenge_name IS NOT NULL AND shot_type = %s AND overall_score IS NOT NULL
           ORDER BY user_id, overall_score DESC, created_at''', (shot,)
    ).fetchall()
    db.close()
    board = sorted(board, key=lambda r: (-r['overall_score'], r['created_at']))[:50]
    return render_template('challenge.html', user=get_current_user(), shot=shot, shots=CHALLENGE_SHOTS, board=board)

@app.route('/admin/users')
def admin_users():
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))

    db = get_db()
    users = db.execute(
        '''
        SELECT u.*,
               COUNT(a.id) AS analysis_count,
               MAX(a.created_at) AS last_active
        FROM users u
        LEFT JOIN analysis_history a ON a.user_id = u.id
        WHERE NOT u.is_guest
        GROUP BY u.id
        ORDER BY u.created_at DESC
        '''
    ).fetchall()

    growth = db.execute(
        '''
        SELECT
            (SELECT COUNT(*) FROM result_cards) AS delivered,
            (SELECT COUNT(DISTINCT token) FROM share_events) AS shared,
            (SELECT COUNT(*) FROM share_events) AS share_events,
            (SELECT COALESCE(SUM(views), 0) FROM result_cards) AS card_views,
            (SELECT COUNT(*) FROM trial_uses)
              + (SELECT COUNT(*) FROM analysis_history a JOIN users u ON u.id = a.user_id WHERE u.is_guest)
              + (SELECT COUNT(*) FROM point_play_history p JOIN users u ON u.id = p.user_id WHERE u.is_guest) AS guest_analyses,
            (SELECT COUNT(DISTINCT visitor_id) FROM trial_uses)
              + (SELECT COUNT(*) FROM users WHERE is_guest OR was_guest) AS trials,
            (SELECT COUNT(*) FROM users WHERE was_guest
               OR trial_visitor_id IN (SELECT visitor_id FROM trial_uses)) AS trial_signups
        '''
    ).fetchone()
    db.close()
    growth = dict(growth)
    growth['share_rate'] = round(100 * growth['shared'] / growth['delivered'], 1) if growth['delivered'] else None
    growth['trial_conversion'] = round(100 * growth['trial_signups'] / growth['trials'], 1) if growth['trials'] else None

    return render_template('admin_users.html', user=user, users=users, growth=growth)

@app.route('/admin/coaches', methods=['GET', 'POST'])
def admin_coaches():
    """Pro Coaches Feedback library: add instruction from coaches who have
    given TennisAC permission, tagged with the metric or tactic it teaches."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    form = {k: request.form.get(k, '').strip() for k in
            ('coach_name', 'coach_credential', 'coach_link', 'topic', 'shot_type', 'title', 'body',
             'video_url', 'permission_note')}
    error = None
    db = get_db()
    if request.method == 'POST':
        if not (form['coach_name'] and form['title'] and form['body']):
            error = "Coach name, title and the coaching content are all required."
        elif form['topic'] not in TOPICS or form['shot_type'] not in SHOT_TYPES:
            error = "Pick a topic and shot type from the lists."
        elif not form['permission_note'] or request.form.get('permission_confirmed') != 'yes':
            error = "Confirm the coach gave permission, and note how (e.g. \"Written OK by email, Oct 2026\")."
        elif (form['coach_link'] and not safe_url(form['coach_link'])) or (form['video_url'] and not safe_url(form['video_url'])):
            error = "Links must be full web addresses starting with https://"
        else:
            db.execute(
                '''INSERT INTO coach_content (coach_name, coach_credential, coach_link, topic, shot_type,
                                              title, body, video_url, permission_note)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)''',
                (form['coach_name'][:120], form['coach_credential'][:160] or None, safe_url(form['coach_link']),
                 form['topic'], form['shot_type'] or None, form['title'][:160], form['body'][:2000],
                 safe_url(form['video_url']), form['permission_note'][:300]))
            db.commit()
            db.close()
            flash(f"Added {form['coach_name']}'s tip on {form['topic']}.")
            return redirect(url_for('admin_coaches'))
    content = db.execute('SELECT * FROM coach_content ORDER BY active DESC, created_at DESC').fetchall()
    db.close()
    return render_template('admin_coaches.html', user=user, content=content, form=form, error=error,
                           metric_topics=METRIC_TOPICS, tactic_topics=TACTIC_TOPICS, shot_types=SHOT_TYPES)

@app.route('/admin/coaches/<int:content_id>/<action>', methods=['POST'])
def admin_coach_action(content_id, action):
    """Pause, resume or delete a piece of partner content (e.g. if a coach
    withdraws permission)."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL or action not in ('pause', 'resume', 'delete'):
        return redirect(url_for('index'))
    db = get_db()
    if action == 'delete':
        db.execute('DELETE FROM coach_content WHERE id = %s', (content_id,))
    else:
        db.execute('UPDATE coach_content SET active = %s WHERE id = %s', (action == 'resume', content_id))
    db.commit()
    db.close()
    return redirect(url_for('admin_coaches'))

@app.route('/admin/greats', methods=['GET', 'POST'])
def admin_greats():
    """From the greats: add real quotes from famous coaches, each with its
    source, tagged to the metric it speaks to."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    form = {k: request.form.get(k, '').strip() for k in
            ('coach_key', 'quote', 'source', 'source_url', 'topic', 'shot_type')}
    error = None
    db = get_db()
    if request.method == 'POST':
        if not (form['quote'] and form['source']):
            error = "Add the exact quote and where it's from (book and page, interview, or video)."
        elif form['coach_key'] not in GREAT_COACHES or form['topic'] not in QUOTE_TOPICS or form['shot_type'] not in SHOT_TYPES:
            error = "Pick a coach, topic and shot type from the lists."
        elif request.form.get('real_confirmed') != 'yes':
            error = "Confirm the quote is copied word for word from the source."
        elif form['source_url'] and not safe_url(form['source_url']):
            error = "The source link must be a full web address starting with https://"
        else:
            quote = form['quote'].strip().strip('"“”').strip()
            db.execute(
                '''INSERT INTO great_quotes (coach_key, quote, source, source_url, topic, shot_type)
                   VALUES (%s, %s, %s, %s, %s, %s)''',
                (form['coach_key'], quote[:1000], form['source'][:300], safe_url(form['source_url']),
                 form['topic'], form['shot_type'] or None))
            db.commit()
            db.close()
            flash(f"Added {GREAT_COACHES[form['coach_key']]['name']}'s quote on {form['topic']}.")
            return redirect(url_for('admin_greats'))
    quotes = db.execute('SELECT * FROM great_quotes ORDER BY active DESC, created_at DESC').fetchall()
    counts = {k: sum(1 for q in quotes if q['coach_key'] == k and q['active']) for k in GREAT_COACHES}
    db.close()
    return render_template('admin_greats.html', user=user, quotes=quotes, form=form, error=error, counts=counts,
                           coaches=GREAT_COACHES, topics=QUOTE_TOPICS, shot_types=SHOT_TYPES)

@app.route('/admin/greats/<int:quote_id>/<action>', methods=['POST'])
def admin_greats_action(quote_id, action):
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL or action not in ('pause', 'resume', 'delete'):
        return redirect(url_for('index'))
    db = get_db()
    if action == 'delete':
        db.execute('DELETE FROM great_quotes WHERE id = %s', (quote_id,))
    else:
        db.execute('UPDATE great_quotes SET active = %s WHERE id = %s', (action == 'resume', quote_id))
    db.commit()
    db.close()
    return redirect(url_for('admin_greats'))

def moment_pictures(filepath, metrics, shot_type, moments):
    """The player's own frame at each of these moments of the stroke (a
    serve stage, contact or the finish), measured and marked up for "You vs
    the pros": {moment: picture}, leaving out any that can't be measured.
    Shown once on the results page and never saved."""
    keys = {m: metrics['key_moments'][m] for m in moments if m in metrics['key_moments']}
    frames = read_frames(filepath, [k['frame'] for k in keys.values()])
    out = {}
    for moment, key in keys.items():
        frame = frames.get(key['frame'])
        if frame is None:
            continue
        callouts = measure_contact(key['pose'], key['world'], key.get('hand', metrics.get('hitting_hand')), shot_type, moment)
        # A serve has nine of these on the page: a little smaller each.
        jpg = draw_contact(frame, key['pose'], callouts, shot_type, max_h=560 if len(keys) > 1 else 720,
                           moment=moment) if callouts else None
        if not jpg:
            continue
        good, line = result_line(callouts, shot_type, moment)
        out[moment] = {'image': 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode(), 'callouts': callouts,
                       'result_good': good, 'result': line}
    return out

def find_pro_photo(db, shot_type, play_like, facings=None):
    """The pro photo to show next to the player's video. facings maps each
    moment the video has to the player's camera angle there (None for the
    teaser, which can use any photo). Prefers, in order: the pro the
    player wants to play like, a photo filmed from about the same angle
    (mirrored if that's closer), contact photos."""
    rows = ranked_pro_photos(db, shot_type, play_like, facings)
    return finish_pro_photo(db, min(rows, key=lambda r: (r['rank'][0], r['rank'][1], r['moment'] != 'contact', r['rank'][2])),
                            shot_type) if rows else None

def find_stage_photos(db, shot_type, play_like, facings):
    """The best pro photo of each moment the video has, by the same
    preferences as find_pro_photo: {moment: photo}."""
    best = {}
    for r in ranked_pro_photos(db, shot_type, play_like, facings):
        if r['moment'] not in best or r['rank'] < best[r['moment']]['rank']:
            best[r['moment']] = r
    return {m: finish_pro_photo(db, r, shot_type) for m, r in best.items()}

def ranked_pro_photos(db, shot_type, play_like, facings=None):
    """The active pro photos of this shot (of the moments in facings, when
    given), each with how well it matches: 'rank' sorts best first (the
    player's own pro, then the smallest angle gap). A photo taken from a
    clearly different camera angle than the player's video is left out:
    side by side, it would compare two different views of the body."""
    rows = db.execute('SELECT id, pro_name, hand, shot_type, moment, tournament, event_date, photographer, source_url, '
                      'license, callouts_json, facing, moment_ok FROM pro_photos WHERE active AND shot_type = %s ORDER BY random()',
                      (shot_type,)).fetchall()
    rows = [dict(r) for r in rows if facings is None or r['moment'] in facings]
    backfill_facing(db, rows)
    # Never a photo that doesn't really show its moment.
    rows = [r for r in rows if r['moment_ok'] is not False]
    def plain(text):
        # Accents off, so "Swiatek" finds Świątek.
        return ''.join(c for c in unicodedata.normalize('NFKD', text.lower()) if not unicodedata.combining(c)).replace('ł', 'l')
    goal = plain((play_like or '').strip())

    def is_goal(r):
        name = plain(r['pro_name'])
        return bool(goal) and (goal in name or any(part in goal for part in name.split() if len(part) > 3))
    for r in rows:
        player = (facings or {}).get(r['moment'])
        r['angle_gap'], r['mirror'] = angle_gap(player, r['facing']) if player is not None and r['facing'] is not None else (None, False)
        r['is_goal'] = is_goal(r)
        r['other_angle'] = r['angle_gap'] is not None and r['angle_gap'] > SAME_ANGLE
        r['rank'] = (not r['is_goal'], r['angle_gap'] is None, r['angle_gap'] if r['angle_gap'] is not None else 999)
    return [r for r in rows if not r['other_angle']]

def finish_pro_photo(db, photo, shot_type):
    """A chosen pro photo with its callouts and RESULT line ready to show."""
    photo['callouts'] = json.loads(photo['callouts_json'])
    if photo['mirror'] and any('at' not in c for c in photo['callouts']):
        # Added before marker positions were recorded: a mirrored copy
        # needs them to redraw readable numbers. A starter photo is marked
        # up again once from its file; any other is shown unmirrored.
        photo['callouts'] = redraw_starter(db, photo) or photo['callouts']
        if any('at' not in c for c in photo['callouts']):
            photo['mirror'] = False
    photo['result_good'], photo['result'] = result_line(photo['callouts'], shot_type, photo['moment'])
    photo['moment_name'] = MOMENT_NAMES[photo['moment']]
    return photo

def redraw_starter(db, photo):
    """Marks up a starter photo again from its file (recording where each
    marker sits) and saves it: its callouts, or None if it isn't one."""
    starter = next((p for p in load_starter_photos() if p['source_url'] == photo['source_url']), None)
    image = cv2.imread(os.path.join(STARTER_DIR, starter['file'])) if starter else None
    if image is None:
        return None
    scale = min(1.0, 1600 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
    pose, world = detect_pose_image(image)
    callouts = measure_contact(pose, world, photo['hand'], photo['shot_type'], photo['moment']) if pose is not None else []
    jpg = draw_contact(image, pose, callouts, photo['shot_type'], moment=photo['moment']) if callouts else None
    if not jpg:
        return None
    db.execute('UPDATE pro_photos SET image = %s, callouts_json = %s WHERE id = %s',
               (psycopg2.Binary(jpg), json.dumps(callouts), photo['id']))
    db.commit()
    return callouts

# Shots "You vs the pros" is shown for. The serve is off while its stage
# finder is reworked: it put frames under the wrong stages on real phone
# videos, and a wrong frame marked green is worse than no comparison.
VS_LIVE = ('forehand', 'backhand')

# Camera angles this close count as "the same angle" for the side-by-side.
SAME_ANGLE = 45

def backfill_facing(db, rows):
    """Photos added before camera angles and the moment check were
    recorded: work them out once from the starter photo file, and save."""
    starters = {p['source_url']: p for p in load_starter_photos()}
    for r in rows:
        if (r['facing'] is not None and r['moment_ok'] is not None) or r['source_url'] not in starters:
            continue
        image = cv2.imread(os.path.join(STARTER_DIR, starters[r['source_url']]['file']))
        if image is None:
            continue
        scale = min(1.0, 1600 / max(image.shape[:2]))
        if scale < 1:
            image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
        pose, world = detect_pose_image(image)
        r['facing'] = facing_angle(world)
        # Starter photos checked by eye are right; the pose check on a
        # still photo can misread a tucked or hidden arm.
        r['moment_ok'] = bool(starters[r['source_url']].get('verified')) or moment_ok(pose, r['hand'], r['shot_type'], r['moment'])
        db.execute('UPDATE pro_photos SET facing = %s, moment_ok = %s WHERE id = %s', (r['facing'], r['moment_ok'], r['id']))
        db.commit()

# Licenses that allow showing a photo in TennisAC with credit.
PHOTO_LICENSES = ['CC BY 2.0', 'CC BY 3.0', 'CC BY 4.0', 'CC BY-SA 2.0', 'CC BY-SA 3.0', 'CC BY-SA 4.0',
                  'CC0', 'Public domain', 'Written permission']
PHOTO_MAX_BYTES = 15 * 1024 * 1024

@app.route('/pro-photo/<int:photo_id>.jpg')
def pro_photo_image(photo_id):
    db = get_db()
    row = db.execute('SELECT image, callouts_json FROM pro_photos WHERE id = %s', (photo_id,)).fetchone()
    db.close()
    if not row:
        abort(404)
    data = bytes(row['image'])
    if request.args.get('mirror') == '1':
        # Flipped left-right so the pro faces the same way as the player,
        # with the numbered markers drawn again so they read right.
        data = mirror_marked(data, json.loads(row['callouts_json'])) or data
    resp = app.response_class(data, mimetype='image/jpeg')
    resp.headers['Cache-Control'] = 'public, max-age=86400'
    return resp

def add_pro_photo(db, data, form):
    """Checks one pro photo and its details, measures the body in it and
    saves it. Returns an error message, or None when it was added. A
    starter photo marked "verified" was checked by eye to show its moment,
    so it skips the pose check for that."""
    if not all(form.get(k) for k in ('pro_name', 'tournament', 'event_date', 'photographer', 'source_url')) or not data:
        return 'Add the photo, the pro, the tournament, the date, the photographer and the source link.'
    if form['hand'] not in ('Right', 'Left') or form['shot_type'] not in VS_SHOTS or form['license'] not in PHOTO_LICENSES:
        return 'Pick the hand, shot and license from the lists.'
    if form['moment'] not in MOMENTS[form['shot_type']]:
        return f"A {form['shot_type']} photo can be at: " + ' or '.join(MOMENT_NAMES[m] for m in MOMENTS[form['shot_type']]) + '.'
    if form['license'] == 'Written permission' and not form.get('permission_note'):
        return 'Note how you got permission (e.g. "Email from the photographer, Dec 2026").'
    if not safe_url(form['source_url']):
        return 'The source link must be a full web address starting with https://'
    if len(data) > PHOTO_MAX_BYTES:
        return 'That photo is over 15 MB.'
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return "That file isn't a photo TennisAC can read. Use a JPEG or PNG."
    scale = min(1.0, 1600 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
    pose, world = detect_pose_image(image)
    callouts = measure_contact(pose, world, form['hand'], form['shot_type'], form['moment']) if pose is not None else []
    jpg = draw_contact(image, pose, callouts, form['shot_type'], moment=form['moment']) if callouts else None
    if not jpg:
        return "TennisAC couldn't read the player's body clearly in this photo. Use a clear, side-on photo with the whole body in view."
    if not form.get('verified') and not moment_ok(pose, form['hand'], form['shot_type'], form['moment']):
        return {'contact': "This photo doesn't look like contact. For a serve, the racquet hand should be reaching up and the toss arm down.",
                'trophy': "This photo doesn't look like the trophy position: the racquet hand should be up by the shoulders or head while the toss arm is up.",
                'finish': "TennisAC couldn't find the hitting hand in this photo."}.get(
            form['moment'], f"This photo doesn't look like the {MOMENT_NAMES[form['moment']]}.")
    db.execute(
        '''INSERT INTO pro_photos (pro_name, hand, shot_type, moment, tournament, event_date, photographer,
                                  source_url, license, permission_note, image, callouts_json, facing, moment_ok)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE)''',
        (form['pro_name'][:120], form['hand'], form['shot_type'], form['moment'], form['tournament'][:160],
         form['event_date'][:60], form['photographer'][:160], safe_url(form['source_url']),
         form['license'], (form.get('permission_note') or '')[:300] or None, psycopg2.Binary(jpg), json.dumps(callouts),
         facing_angle(world)))
    return None

@app.route('/admin/pro-photos', methods=['GET', 'POST'])
def admin_pro_photos():
    """Pro photo library for "You vs the pros": upload a photo of a pro at
    contact, the trophy or the finish with its tournament, date,
    photographer, source and license. TennisAC measures the body in it the
    same way as a player's video."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    form = {k: request.form.get(k, '').strip() for k in
            ('pro_name', 'hand', 'shot_type', 'moment', 'tournament', 'event_date', 'photographer', 'source_url',
             'license', 'permission_note')}
    error = None
    db = get_db()
    if request.method == 'POST':
        file = request.files.get('photo')
        error = add_pro_photo(db, file.read(PHOTO_MAX_BYTES + 1) if file else b'', form)
        if not error:
            db.commit()
            db.close()
            flash(f"Added {form['pro_name']}'s {form['shot_type']} photo ({MOMENT_NAMES[form['moment']]}). Check the markers below look right.")
            return redirect(url_for('admin_pro_photos'))
    photos = [dict(r, callouts=json.loads(r['callouts_json'])) for r in db.execute(
        'SELECT id, pro_name, hand, shot_type, moment, tournament, event_date, photographer, source_url, license, '
        'permission_note, callouts_json, active, moment_ok FROM pro_photos ORDER BY active DESC, created_at DESC').fetchall()]
    have = {p['source_url'] for p in photos}
    starters_left = sum(1 for p in load_starter_photos() if p['source_url'] not in have)
    db.close()
    return render_template('admin_pro_photos.html', user=user, photos=photos, form=form, error=error,
                           licenses=PHOTO_LICENSES, shots=VS_SHOTS, moments=MOMENTS, moment_names=MOMENT_NAMES,
                           stage_titles=STAGE_TITLES,
                           starters_left=starters_left)

# Starter pro photos that ship with TennisAC (seed/pro_photos/): real
# tournament photos from Wikimedia Commons with licenses that allow use
# with credit. The admin adds them with one click.
STARTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seed', 'pro_photos')

def load_starter_photos():
    try:
        with open(os.path.join(STARTER_DIR, 'photos.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return []

@app.route('/admin/pro-photos/starters', methods=['POST'])
def admin_pro_photo_starters():
    """Adds the starter pro photos that aren't in the library yet, up to
    STARTERS_PER_CLICK at a time so the request finishes well inside the
    server's 120 s timeout (each photo is measured, about a second)."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    db = get_db()
    have = {r['source_url'] for r in db.execute('SELECT source_url FROM pro_photos').fetchall()}
    added, failed = 0, []
    for p in [p for p in load_starter_photos() if p['source_url'] not in have][:STARTERS_PER_CLICK]:
        with open(os.path.join(STARTER_DIR, p['file']), 'rb') as f:
            error = add_pro_photo(db, f.read(), p)
        if error:
            failed.append(f"{p['pro_name']} ({p['file']}): {error}")
        else:
            db.commit()
            added += 1
    db.close()
    flash(f"Added {added} starter photo{'' if added == 1 else 's'}." + (" Couldn't add: " + '; '.join(failed) if failed else '')
          + (" Click again to add the rest." if added == STARTERS_PER_CLICK else ''))
    return redirect(url_for('admin_pro_photos'))

STARTERS_PER_CLICK = 20

@app.route('/admin/pro-photos/<int:photo_id>/<action>', methods=['POST'])
def admin_pro_photo_action(photo_id, action):
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL or action not in ('pause', 'resume', 'delete'):
        return redirect(url_for('index'))
    db = get_db()
    if action == 'delete':
        db.execute('DELETE FROM pro_photos WHERE id = %s', (photo_id,))
    else:
        db.execute('UPDATE pro_photos SET active = %s WHERE id = %s', (action == 'resume', photo_id))
    db.commit()
    db.close()
    return redirect(url_for('admin_pro_photos'))

def inactive_accounts(db):
    """Accounts that never did anything: no analyses, Point Play or shared
    results, no profile, no team, and never used TennisAC as a guest
    first. The only accounts the spam review will ever offer to delete."""
    return [dict(r) for r in db.execute('''
        SELECT u.id, u.name, u.email, u.created_at FROM users u
        WHERE NOT u.is_guest AND NOT u.was_guest AND u.email <> %s
          AND u.play_like IS NULL AND u.utr IS NULL AND u.player_type IS NULL
          AND NOT EXISTS (SELECT 1 FROM analysis_history a WHERE a.user_id = u.id)
          AND NOT EXISTS (SELECT 1 FROM point_play_history p WHERE p.user_id = u.id)
          AND NOT EXISTS (SELECT 1 FROM result_cards c WHERE c.user_id = u.id)
          AND NOT EXISTS (SELECT 1 FROM team_members m WHERE m.user_id = u.id)
          AND NOT EXISTS (SELECT 1 FROM teams t WHERE t.coach_id = u.id)
        ORDER BY u.created_at''', (ADMIN_EMAIL,)).fetchall()]

@app.route('/admin/spam', methods=['GET', 'POST'])
def admin_spam():
    """Review accounts that look like bot signups and delete the ones you
    pick. Deletion only ever touches accounts that are still inactive."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    db = get_db()
    if request.method == 'POST':
        picked = {int(i) for i in request.form.getlist('user_id') if i.isdigit()}
        # Re-check on the server: anything that's been used since the page
        # loaded (or isn't inactive at all) is skipped, never deleted.
        doomed = [a for a in inactive_accounts(db) if a['id'] in picked]
        for a in doomed:
            delete_account_data(db, a, [])
        db.commit()
        skipped = len(picked) - len(doomed)
        flash(f"Deleted {len(doomed)} spam account{'' if len(doomed) == 1 else 's'}."
              + (f" Skipped {skipped} that {'is' if skipped == 1 else 'are'} no longer inactive." if skipped else ''))
        db.close()
        return redirect(url_for('admin_spam'))
    suspects = review_spam(inactive_accounts(db))
    db.close()
    return render_template('admin_spam.html', user=user, suspects=suspects, labels=SIGNAL_LABELS)

@app.route('/admin/accuracy')
def admin_accuracy():
    """How often coaches agree with TennisAC: overall, per metric (worst
    first, so it shows what to fix next), per scoring version and month."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    db = get_db()
    rows = db.execute(
        '''SELECT r.*, a.shot_type, a.overall_score AS app_score, a.scoring_version AS version,
                  TO_CHAR(a.created_at, 'YYYY-MM') AS month,
                  c.name AS coach_name, p.name AS player_name
           FROM coach_reviews r JOIN analysis_history a ON a.id = r.analysis_id
           JOIN users c ON c.id = r.coach_id JOIN users p ON p.id = a.user_id
           ORDER BY r.updated_at DESC''').fetchall()
    db.close()
    reviews = [dict(r, metrics=json.loads(r['metrics_json'] or '{}'), overall=r['overall_verdict']) for r in rows]
    for r in reviews:
        r['agreement'] = agreement(r['metrics'].values())
    return render_template('admin_accuracy.html', user=user, summary=summarize(reviews),
                           recent=reviews[:30], overall_verdicts=OVERALL_VERDICTS,
                           verdict_labels=VERDICT_LABELS)

# Admin stats: what can be picked as the range, in days (None = all time).
STATS_RANGES = {'7d': 7, '30d': 30, '90d': 90, '12m': 365, 'all': None}

def stats_series(db, start_sql, start_params, grain):
    """Counts per day/week/month from the range start until now, with a
    row for every period (zeros included). Signups are accounts made with
    an email; guest tries are browsers that used TennisAC without one
    (whether or not they signed up later)."""
    step = {'day': '1 day', 'week': '1 week', 'month': '1 month'}[grain]
    rows = db.execute(f'''
        SELECT b.bucket,
          (SELECT COUNT(*) FROM users WHERE NOT is_guest AND date_trunc(%s, created_at) = b.bucket) AS signups,
          (SELECT COUNT(*) FROM users WHERE (is_guest OR was_guest) AND date_trunc(%s, created_at) = b.bucket) AS guests,
          (SELECT COUNT(*) FROM analysis_history WHERE date_trunc(%s, created_at) = b.bucket) AS shots,
          (SELECT COUNT(*) FROM point_play_history WHERE date_trunc(%s, created_at) = b.bucket) AS points,
          (SELECT COUNT(*) FROM share_events WHERE date_trunc(%s, created_at) = b.bucket) AS shares
        FROM generate_series(date_trunc(%s, ({start_sql})), date_trunc(%s, LOCALTIMESTAMP), %s::interval) AS b(bucket)
        ORDER BY b.bucket''',
        (grain,) * 5 + (grain,) + start_params + (grain, step)).fetchall()
    return [dict(r) for r in rows]

def stats_totals(db, since_sql, since_params, until_sql='LOCALTIMESTAMP', until_params=()):
    """Totals for one window of time, for the stat tiles."""
    where = f'created_at >= ({since_sql}) AND created_at < ({until_sql})'
    p = since_params + until_params
    return dict(db.execute(f'''
        SELECT (SELECT COUNT(*) FROM users WHERE NOT is_guest AND {where}) AS signups,
               (SELECT COUNT(*) FROM users WHERE (is_guest OR was_guest) AND {where}) AS guests,
               (SELECT COUNT(*) FROM analysis_history WHERE {where}) AS shots,
               (SELECT COUNT(*) FROM point_play_history WHERE {where}) AS points,
               (SELECT COUNT(*) FROM share_events WHERE {where}) AS shares,
               (SELECT COUNT(*) FROM form_submissions WHERE outcome <> 'ok' AND {where}) AS blocked''', p * 6).fetchone())

@app.route('/admin/stats')
def admin_stats():
    """Growth over time: signups, guest tries, analyses and shares per
    day, week or month, with charts and the numbers behind them."""
    user = get_current_user()
    if not user or user['email'] != ADMIN_EMAIL:
        return redirect(url_for('index'))
    range_key = request.args.get('range', '30d')
    if range_key not in STATS_RANGES:
        range_key = '30d'
    days = STATS_RANGES[range_key]

    db = get_db()
    if days:
        start_sql, start_params = "LOCALTIMESTAMP - %s * INTERVAL '1 day'", (days,)
        grain = 'day' if days <= 90 else 'week'
        current = stats_totals(db, start_sql, start_params)
        previous = stats_totals(db, "LOCALTIMESTAMP - %s * INTERVAL '1 day'", (2 * days,), start_sql, start_params)
    else:
        start_sql, start_params = "SELECT COALESCE(MIN(created_at), LOCALTIMESTAMP) FROM users", ()
        span = db.execute(f"SELECT EXTRACT(DAY FROM LOCALTIMESTAMP - ({start_sql})) AS d").fetchone()['d'] or 0
        grain = 'day' if span <= 31 else ('week' if span <= 180 else 'month')
        current = stats_totals(db, "'-infinity'::timestamp", ())
        previous = None
    series = stats_series(db, start_sql, start_params, grain)
    first = series[0]['bucket'] if series else None
    accounts_before = db.execute('SELECT COUNT(*) AS n FROM users WHERE NOT is_guest AND created_at < %s',
                                 (first,)).fetchone()['n'] if first else 0
    total_accounts = db.execute('SELECT COUNT(*) AS n FROM users WHERE NOT is_guest').fetchone()['n']
    shot_mix = db.execute(f'''SELECT shot_type, COUNT(*) AS n FROM analysis_history
                              WHERE created_at >= ({start_sql}) GROUP BY shot_type''', start_params).fetchall()
    db.close()

    running = accounts_before
    for row in series:
        running += row['signups']
        row['accounts'] = running
        row['label'] = row['bucket'].strftime('%b %Y' if grain == 'month' else '%b %-d')
        row['bucket'] = row['bucket'].strftime('%Y-%m-%d')
    mix = {r['shot_type']: r['n'] for r in shot_mix}
    shot_mix = [{'name': n.capitalize(), 'n': mix.get(n, 0)} for n in ('serve', 'forehand', 'backhand', 'rally')]
    shot_mix.append({'name': 'Point Play', 'n': current['points']})

    return render_template('admin_stats.html', user=user, range_key=range_key, ranges=STATS_RANGES,
                           grain=grain, series=series, current=current, previous=previous,
                           total_accounts=total_accounts, shot_mix=shot_mix)

if __name__ == '__main__':
    app.run(debug=True)
