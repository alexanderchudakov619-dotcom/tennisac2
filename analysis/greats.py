"""
greats.py
"From the greats" (a TennisAC Ace feature): real, sourced quotes from
famous coaches, matched to the player's weakest areas, with a short note
from the AI on how each one applies to this player's shot.

The quotes are only ever the ones the admin entered from a real source
(a book, interview or video) with that source attached. The AI never
writes or changes a quote: it only gets the quote ids and texts, and its
notes are shown next to the quote text from the database.
"""
from typing import List

import anthropic
from pydantic import BaseModel

from analysis.coach_chat import CHAT_MODEL
from analysis.pro_coaches import METRIC_TOPICS

GREAT_COACHES = {
    'mouratoglou': {'name': 'Patrick Mouratoglou', 'known_for': 'Coached Serena Williams'},
    'toni_nadal': {'name': 'Toni Nadal', 'known_for': 'Coached Rafael Nadal'},
    'gilbert': {'name': 'Brad Gilbert', 'known_for': 'Coached Andre Agassi and Andy Roddick'},
    'lendl': {'name': 'Ivan Lendl', 'known_for': 'Coached Andy Murray'},
    'ferrero': {'name': 'Juan Carlos Ferrero', 'known_for': 'Coached Carlos Alcaraz'},
}

# A quote is tagged with a metric it speaks to, or 'General' for advice
# that fits any shot (shown when nothing more specific matches).
GENERAL = 'General'
QUOTE_TOPICS = METRIC_TOPICS + [GENERAL]
MAX_QUOTES = 2


def find_quotes(db, topics, shot_type):
    """Active quotes for the player's weakest topics (worst first, one per
    topic, at most MAX_QUOTES), or one general quote if none match."""
    rows = db.execute(
        '''SELECT * FROM great_quotes
           WHERE active AND (topic = ANY(%s) OR topic = %s)
             AND (shot_type IS NULL OR shot_type = '' OR shot_type = %s)
           ORDER BY random()''', (list(topics), GENERAL, shot_type)
    ).fetchall()
    by_topic = {}
    for r in rows:
        by_topic.setdefault(r['topic'], dict(r))
    picked = [by_topic[t] for t in topics if t in by_topic][:MAX_QUOTES]
    if not picked and GENERAL in by_topic:
        picked = [by_topic[GENERAL]]
    for q in picked:
        coach = GREAT_COACHES.get(q['coach_key'], {})
        q['coach_name'] = coach.get('name', q['coach_key'])
        q['known_for'] = coach.get('known_for')
    return picked


class QuoteNote(BaseModel):
    quote_id: int
    applies: str


class GreatsNotes(BaseModel):
    notes: List[QuoteNote]


SYSTEM = """You are TennisAC's coach. A player just got a shot analysis. You are given real quotes from famous coaches, each with an id, and the player's results.

For each quote, write 2-3 sentences (under 70 words) to the player on how that quote applies to THEIR shot: connect it to their specific scores and the phase it fits, and give one concrete thing to try at practice.

Rules:
- Never repeat, rewrite, extend or invent any quote. Don't put anything in quotation marks, and never claim a coach said anything beyond the quote you were given.
- Speak to the player as "you". Plain words, no jargon a high school player wouldn't know.
- Only use the numbers in the results. Don't guess at things that weren't measured."""


def explain_quotes(quotes, context):
    """The AI's note on how each quote applies to this shot, as
    {quote_id: text}. Empty if the AI can't be reached; the quotes still show."""
    if not quotes:
        return {}
    listing = "\n".join(f"[id {q['id']}] {q['coach_name']} ({q['known_for']}), on {q['topic']}: {q['quote']}"
                        for q in quotes)
    try:
        client = anthropic.Anthropic()
        response = client.with_options(timeout=45.0).messages.parse(
            model=CHAT_MODEL,
            max_tokens=1500,
            system=SYSTEM,
            messages=[{"role": "user", "content": f"The player's results:\n{context}\n\nThe quotes:\n{listing}"}],
            output_format=GreatsNotes,
        )
    # TypeError: no API key on this server (the SDK raises it at request time).
    except (anthropic.AnthropicError, ValueError, TypeError) as e:
        print(f"[TennisAC] From the greats: couldn't get notes ({type(e).__name__}: {e})", flush=True)
        return {}
    if response.parsed_output is None:
        return {}
    wanted = {q['id'] for q in quotes}
    return {n.quote_id: n.applies.strip() for n in response.parsed_output.notes
            if n.quote_id in wanted and n.applies.strip()}
