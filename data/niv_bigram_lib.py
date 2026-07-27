"""Lexical-constraint tooling for the "NIV bigram" augmentation split.

TEXT PROVENANCE (read this before trusting the split name)
---------------------------------------------------------
The task named the 1973 NIV.  The NIV (New Testament 1973, full Bible 1978, revised
1984/2011) is under copyright held by Biblica; there is no lawful bulk plaintext of it,
and none was used here.  The bigram set below is built from the BEREAN STANDARD BIBLE
(BSB), a complete contemporary-English translation explicitly DEDICATED TO THE PUBLIC
DOMAIN, downloaded from https://bereanbible.com/bsb.txt.

The file name `niv_bigram.jsonl` is kept because it is the name the split was requested
under.  The constraint it actually encodes is BSB bigrams, not NIV bigrams.

Tokenisation contract
---------------------
* lowercase; a word is [a-z']+ after unicode quotes/dashes are folded to ascii.
* bigrams are collected WITHIN A SENTENCE only (split on . ! ? and line breaks), so no
  pair is admitted that only ever occurred across a sentence boundary.
* commas, semicolons, colons and dashes DO NOT reset the chain. An earlier version of
  this file also split on ; and :, and the first workers immediately found it -- they
  wrote "Her name: Daisy" to buy a free reset. Sentence-terminal punctuation is the only
  reset, and even that is watched: `mean_words_per_sentence` is reported next to the
  violation rate, because "The. Dog. Ran." is a zero-violation degenerate solution and
  the rate alone cannot see it.
* punctuation is otherwise free on the story side: the constraint is on adjacent WORDS.
"""

import re
import unicodedata

_FOLD = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": " ", "—": " ", "…": ". ", " ": " ",
}

_SENT_SPLIT = re.compile(r"[.!?\n\r]+")
_WORD = re.compile(r"[a-z']+")


def fold(text: str) -> str:
    for k, v in _FOLD.items():
        text = text.replace(k, v)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def sentences(text: str):
    return _SENT_SPLIT.split(fold(text).lower())


def words(sentence: str):
    return [w.strip("'") for w in _WORD.findall(sentence) if w.strip("'")]


def bigrams(text: str):
    """Yield (w1, w2) for every adjacent word pair inside a sentence."""
    for s in sentences(text):
        ws = words(s)
        for a, b in zip(ws, ws[1:]):
            yield (a, b)


def load_bsb(path: str) -> str:
    """Strip the BSB tsv wrapper: lines are 'Book C:V\\tverse text'."""
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if "\t" not in line:
                continue
            ref, _, verse = line.partition("\t")
            if not re.match(r"^[0-9A-Za-z ]+ \d+:\d+$", ref.strip()):
                continue
            out.append(verse.strip())
    return "\n".join(out)


def build_bigram_set(path: str):
    text = load_bsb(path)
    return set(bigrams(text)), text


def verify(text: str, allowed: set):
    """Return (n_pairs, n_violations, [violating pairs])."""
    pairs = list(bigrams(text))
    bad = [p for p in pairs if p not in allowed]
    return len(pairs), len(bad), bad


def violation_rate(text: str, allowed: set) -> float:
    n, b, _ = verify(text, allowed)
    return (b / n) if n else 0.0


def oov_words(text: str, allowed: set):
    """Words in `text` that occur nowhere in the corpus.

    A one-word sentence contributes no adjacent pair, so it is invisible to the
    violation rate -- "Squirrel." scores a clean zero while smuggling in a word the
    corpus does not contain. Seven such sentences survived pass 1 across 1100 stories.
    The rate cannot see them, so vocabulary membership is checked separately and the
    constraint is only satisfied when both are zero.
    """
    vocab = _vocab(allowed)
    seen = set()
    for s in sentences(text):
        for w in words(s):
            if w not in vocab:
                seen.add(w)
    return sorted(seen)


_VOCAB_CACHE = {}


def _vocab(allowed: set) -> set:
    key = id(allowed)
    v = _VOCAB_CACHE.get(key)
    if v is None:
        v = set()
        for a, b in allowed:
            v.add(a)
            v.add(b)
        _VOCAB_CACHE[key] = v
    return v


def mean_words_per_sentence(text: str) -> float:
    """Companion statistic to the violation rate.

    A rewrite can drive the violation rate to zero by chopping the text into
    one- and two-word sentences, because a sentence break is the one legal reset.
    That collapse is invisible to the rate and obvious in this number, so the two
    are always reported together.
    """
    lens = [len(words(s)) for s in sentences(text)]
    lens = [n for n in lens if n]
    return (sum(lens) / len(lens)) if lens else 0.0
