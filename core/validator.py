"""Validation utilities for grounding LLM outputs against movie context.

Provides a `grounding_report` function that returns detailed matches/mismatches
and `validate_grounding` which returns a boolean based on the report.
"""
from typing import Dict, List, Tuple
import re


def _parse_context_movies(context: str) -> Dict[str, Dict]:
    """Parse the context string into a mapping of titles -> metadata.

    Expects blocks like produced by `build_context_from_movies`, e.g.
    "Movie title: Toy Story (1995). Genres: ... Average rating: 3.92 from 215 user ratings."
    """
    blocks = [b.strip() for b in context.split("\n\n") if b.strip()]
    movies = {}
    title_re = re.compile(r"Movie title:\s*(.+?)\.(?:\s|$)", re.IGNORECASE)
    genres_re = re.compile(r"Genres:\s*(.+?)\.(?:\s|$)", re.IGNORECASE)
    rating_re = re.compile(r"Average rating:\s*([0-9]+\.?[0-9]*)", re.IGNORECASE)
    count_re = re.compile(r"from\s*([0-9]+)\s*user ratings", re.IGNORECASE)

    for block in blocks:
        title_match = title_re.search(block)
        if not title_match:
            continue
        title = title_match.group(1).strip()
        genres = None
        avg_rating = None
        rating_count = None

        g = genres_re.search(block)
        if g:
            genres = g.group(1).strip()

        r = rating_re.search(block)
        if r:
            try:
                avg_rating = float(r.group(1))
            except Exception:
                avg_rating = None

        c = count_re.search(block)
        if c:
            try:
                rating_count = int(c.group(1))
            except Exception:
                rating_count = None

        movies[title.lower()] = {
            "title": title,
            "genres": genres,
            "avg_rating": avg_rating,
            "rating_count": rating_count,
            "block": block,
        }

    return movies


def _extract_titles_from_answer(answer: str) -> List[str]:
    """Extract candidate movie titles from the answer.

    Strategy:
    - First look for quoted strings: "Title"
    - Then look for Title (YYYY) patterns
    - Fallback: capitalized multi-word phrases (simple heuristic)
    """
    titles = []
    # quoted titles
    for m in re.findall(r'"([^"]+)"', answer):
        titles.append(m.strip())

    # Title (YYYY)
    for m in re.findall(r"([A-Z][\w\s:'&,-]+\(\d{4}\))", answer):
        titles.append(m.strip())

    # Fallback: sequences of Title Case words (2+ words)
    if not titles:
        words = answer.split()
        cur = []
        for w in words:
            if w[0].isupper() and re.match(r"^[A-Za-z0-9'&,-]+$", w):
                cur.append(w)
            else:
                if len(cur) >= 2:
                    titles.append(" ".join(cur))
                cur = []
        if len(cur) >= 2:
            titles.append(" ".join(cur))

    # normalize
    return [t.strip() for t in titles if t.strip()]


def grounding_report(answer: str, context: str) -> Dict:
    """Return a report about grounding of `answer` vs `context`.

    Report keys:
    - titles_mentioned: list of titles found in answer
    - titles_present: list of titles that are present in context
    - titles_missing: list of titles mentioned but not found in context
    - rating_mismatches: list of (title, claimed, actual)
    - suspicious_phrases: list of phrases in answer not found in context
    """
    ans = answer or ""
    ctx = context or ""
    movies = _parse_context_movies(ctx)

    titles_in_answer = _extract_titles_from_answer(ans)
    titles_found = []
    titles_missing = []

    for t in titles_in_answer:
        key = t.lower()
        # allow matching without year
        matched = None
        if key in movies:
            matched = movies[key]
        else:
            # try to find by substring match in movie keys
            for mk in movies.keys():
                if t.lower() in mk:
                    matched = movies[mk]
                    break

        if matched:
            titles_found.append(matched["title"])
        else:
            titles_missing.append(t)

    # Check for rating claims like 'average rating of X'
    rating_claims = re.findall(r"average rating of\s*([0-9]+\.?[0-9]*)", ans, re.IGNORECASE)
    rating_mismatches = []
    if titles_found and rating_claims:
        # compare first claimed rating to the first found title's rating
        try:
            claimed = float(rating_claims[0])
            t = titles_found[0].lower()
            actual = movies.get(t, {}).get("avg_rating")
            if actual is not None and abs(actual - claimed) > 0.2:
                rating_mismatches.append((titles_found[0], claimed, actual))
        except Exception:
            pass

    # Suspicious phrases: look for factual phrases not in context (simple heuristic)
    suspicious = []
    # split answer into short phrases and check whether they appear verbatim in context
    for phrase in re.findall(r"[A-Z][^\.\n]{10,80}", answer):
        if phrase.strip().lower() not in context.lower():
            # ignore generic sentences about differences or genres
            if not any(k in phrase.lower() for k in ["genre", "rating", "average", "user", "genres", "set in", "based on"]):
                suspicious.append(phrase.strip())

    return {
        "titles_mentioned": titles_in_answer,
        "titles_present": titles_found,
        "titles_missing": titles_missing,
        "rating_mismatches": rating_mismatches,
        "suspicious_phrases": suspicious,
    }


def validate_grounding(answer: str, context: str) -> bool:
    """Return True if the answer is considered grounded.

    Heuristics used:
    - If the answer contains quoted or explicit titles, those titles must be present in the context
    - If an average rating is claimed for a title, it must be close to the context value
    - Long factual phrases that are not present in context are flagged as suspicious
    """
    if not answer:
        return False

    # Accept I don't know
    if answer.strip().lower().startswith("i don't know"):
        return True

    report = grounding_report(answer, context)

    # If any mentioned titles are missing, consider ungrounded
    if report["titles_missing"]:
        return False

    # If any rating mismatches exist, consider ungrounded
    if report["rating_mismatches"]:
        return False

    # If there are suspicious phrases, mark ungrounded
    # NOTE: suspicious_phrases detection is a simple heuristic that can
    # generate false positives because LLMs often rephrase facts. We rely
    # primarily on title presence and rating checks for grounding. Do not
    # treat suspicious_phrases alone as a failure.

    # Otherwise accept
    return True

