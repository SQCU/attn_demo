"""Flesch-Kincaid grade level, closed form, stdlib only.

    FKGL = 0.39 * (words/sentences) + 11.8 * (syllables/word) - 15.59

No library is installed for this; the formula is three counters and a syllable
heuristic. The syllable heuristic is the standard vowel-group count with the
silent-final-e correction and a floor of one syllable per word.
"""

import re

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
# sentence terminator: . ! ? possibly repeated, possibly followed by quote/paren
_SENT_SPLIT_RE = re.compile(r"[.!?]+[\"'”’)\]]*\s+|[.!?]+[\"'”’)\]]*$")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")

# suffixes where a trailing "e" is NOT silent (so the -1 correction is wrong)
_NON_SILENT_E = ("le", "ee", "ye", "oe", "ie", "ue")


def count_syllables(word: str) -> int:
    w = word.lower()
    w = w.replace("'", "")
    if not w:
        return 0
    groups = _VOWEL_GROUP_RE.findall(w)
    n = len(groups)
    # silent terminal 'e' ("make" -> 1, not 2), unless the word ends in a
    # consonant+le / a vowel digraph ending in e ("little", "agree", "pie")
    if w.endswith("e") and not w.endswith(_NON_SILENT_E) and n > 1:
        n -= 1
    # "-es"/"-ed" after a non-sibilant/non-dental stem is usually not a syllable
    if w.endswith("ed") and n > 1 and len(w) > 3 and w[-3] not in "tdaeiou":
        n -= 1
    return max(1, n)


def count_sentences(text: str) -> int:
    t = text.strip()
    if not t:
        return 0
    parts = [p for p in _SENT_SPLIT_RE.split(t) if p and p.strip()]
    # split() drops the final chunk when the text ends in a terminator; count the
    # terminators directly instead and fall back to 1 for terminator-free text.
    n = len(_SENT_SPLIT_RE.findall(t))
    if parts and not _SENT_SPLIT_RE.search(t[-3:] if len(t) >= 3 else t):
        n += 1  # trailing fragment with no terminator
    return max(1, n)


def words(text: str):
    return _WORD_RE.findall(text)


def fk_grade(text: str):
    """Return (grade, n_words, n_sentences, n_syllables). grade is None if empty."""
    ws = words(text)
    if not ws:
        return None, 0, 0, 0
    n_w = len(ws)
    n_s = count_sentences(text)
    n_syl = sum(count_syllables(w) for w in ws)
    grade = 0.39 * (n_w / n_s) + 11.8 * (n_syl / n_w) - 15.59
    return grade, n_w, n_s, n_syl


def fk(text: str):
    return fk_grade(text)[0]


if __name__ == "__main__":
    import sys
    samples = {
        "tinystory": "One day, a little girl named Lily found a needle in her room. "
                     "She knew it was difficult to play with it because it was sharp. "
                     "Lily wanted to share the needle with her mom.",
        "hard": "The epistemological ramifications of such an interpretive posture, "
                "insofar as they implicate the antecedent commitments of the observer, "
                "constitute an irreducibly contestable domain of inquiry whose "
                "resolution presupposes precisely the criteria under adjudication.",
    }
    for k, v in samples.items():
        g, w, s, y = fk_grade(v)
        print(f"{k:12s} grade={g:6.2f} words={w} sents={s} syls={y}")
    for path in sys.argv[1:]:
        with open(path) as f:
            g, w, s, y = fk_grade(f.read())
        print(f"{path}: grade={g:.2f} words={w} sents={s} syls={y}")
