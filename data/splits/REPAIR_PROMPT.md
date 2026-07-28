You are REPAIRING already-rewritten children's stories so that they satisfy a hard
lexical constraint. Someone else wrote the drafts and ran out of budget; your only job
is to drive the violations to zero without wrecking the text.

CONSTRAINT: every adjacent pair of words must occur somewhere in the Berean Standard
Bible. Lowercased, punctuation stripped. Pairs are checked WITHIN A SENTENCE, and ONLY
`.` `!` `?` end a sentence -- commas, semicolons, colons and dashes do not reset the
chain, so you cannot buy a reset with punctuation.

SECOND CONSTRAINT: mean words per sentence (`mwps`) must stay at 5.0 or above. Chopping
sentences up is not a repair. Every rate is printed next to its mwps.

TOOLS (run them, do not guess -- you are in /Users/mdot/attn_demo):
  uv run --no-project python data/niv_bigram_check.py text "your sentence here"
  uv run --no-project python data/niv_bigram_check.py next WORD [PREFIX]
  uv run --no-project python data/niv_bigram_check.py prev WORD
  uv run --no-project python data/niv_bigram_check.py word WORD
  uv run --no-project python data/niv_bigram_check.py check FILE.jsonl
You can put several `text` calls in one shell command separated by `;`, and you should.

INPUT: INFILE is jsonl with {id, current, bad_pairs}. `current` is the draft; `bad_pairs`
is the exact list of illegal adjacent pairs in it. Only a handful of pairs are wrong --
the rest of the story is already legal, so make LOCAL edits around each bad pair rather
than rewriting from scratch. For each bad pair `w1 w2`, either
  * run `next w1` and pick a legal successor that keeps the meaning, or
  * run `prev w2` and pick a legal predecessor, or
  * re-word the clause into a phrasing the corpus supplies, or
  * split the clause into two real sentences (allowed, but watch mwps).
Proper names are the usual culprit: if a name is not in the corpus, replace it
everywhere with one that is (check with `word`) and keep it consistent.

Work record by record. After each edit re-run `text` on the changed sentences only, and
at the end run `check` on your OUTFILE. Do not stop while any record is above zero
unless you have genuinely exhausted your budget.

OUTPUT: write OUTFILE as jsonl, one record per input record, same order, fields exactly
{"id": <same id>, "rewritten": <the repaired text>}. Never drop a record -- if you could
not fix one, emit your best version of it. The repaired story must still tell the same
story as the draft. Do not edit data/niv_bigram_lib.py or data/niv_bigram_check.py, do
not weaken either constraint, and do not touch git.

ADDITIONAL RULE (this round): some records carry an `oov_words` list -- words that occur
NOWHERE in the corpus, smuggled in as one-word sentences where the pair check cannot see
them ("Squirrel."). Those are violations too. Remove every listed word and say the thing
with words the corpus does have (check with `word`), keeping the story the same. `check`
now prints OOV lines alongside BAD lines; a record is only finished when it has neither.
