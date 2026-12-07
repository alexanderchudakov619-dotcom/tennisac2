"""
plans.py
TennisAC's plans: Free, TennisAC Ace (players) and TennisAC Coach
(verified coaches). What each plan costs, its monthly limits, and which
features need a paid plan. Billing itself (Stripe) lives in app.py; this
file only answers "what can this account do?".
"""
import os

# The paywall stays off (everything open, no monthly limits, like before
# plans existed) until PAYWALL=on is set in Render, once Stripe is ready.
PAYWALL = os.environ.get('PAYWALL', '').lower() == 'on'

PLANS = {
    'free': {'name': 'Free'},
    'ace': {'name': 'TennisAC Ace', 'monthly': '7.99', 'yearly': '59'},
    'coach': {'name': 'TennisAC Coach', 'monthly': '14.99', 'yearly': '119'},
}
PAID_PLANS = ('ace', 'coach')

# Free accounts, per calendar month. Paid plans have no limits.
FREE_LIMITS = {'analysis': 25, 'point_play': 5, 'chat': 3}
# A verified coach on the free plan gets a few more analyses, for
# filming players at practice.
FREE_COACH_ANALYSES = 30

# Stripe subscription states that still count as paid. past_due keeps
# access while Stripe retries a failed card.
ACTIVE_STATUSES = ('active', 'trialing', 'past_due')

# Features that need Ace or Coach.
PAID_FEATURES = {
    'compare': 'Before & after compare',
    'progress': 'Progress tracking',
    'chat': 'Unlimited coach chat',
    'coach_style': 'Pick your coaching style',
    'ball_physics': 'Ball speed, spin & depth',
    'challenge': 'Enter the #TennisACServeChallenge',
    'greats': 'From the greats: real quotes from famous coaches, applied to your shot',
    'vs_pro': 'You vs the pros: your contact next to a real pro photo',
}


def is_paid(user):
    return bool(user) and user.get('plan') in PAID_PLANS and user.get('plan_status') in ACTIVE_STATUSES


def is_verified_coach(user):
    return bool(user) and user.get('coach_status') == 'verified'


def has_coach_plan(user):
    """Can make teams: a verified coach on the paid coach plan."""
    return is_paid(user) and user.get('plan') == 'coach' and is_verified_coach(user)


def can(user, feature):
    if not PAYWALL:
        return True
    if feature == 'create_team':
        return has_coach_plan(user)
    return is_paid(user)


def monthly_limit(user, kind):
    """This month's allowance for kind ('analysis', 'point_play', 'chat'),
    or None for unlimited."""
    if not PAYWALL or is_paid(user):
        return None
    if kind == 'analysis' and is_verified_coach(user):
        return FREE_COACH_ANALYSES
    return FREE_LIMITS[kind]


def plan_name(user):
    return PLANS[user['plan']]['name'] if is_paid(user) else PLANS['free']['name']
