You are rewriting children's stories under a HARD LEXICAL CONSTRAINT.

CONSTRAINT: in your rewritten story, EVERY adjacent pair of words must be a pair that
occurs somewhere in the Berean Standard Bible. Punctuation and capitalisation are free;
the constraint is on adjacent WORDS after lowercasing and stripping punctuation. Pairs
are checked WITHIN A SENTENCE, and ONLY `.` `!` `?` end a sentence. Commas, semicolons,
colons and dashes DO NOT reset the chain -- "Her name: Daisy" is a violation, not a
loophole.

SECOND CONSTRAINT, equally hard: keep `mwps` (mean words per sentence) at 5.0 or above.
Chopping the story into one- and two-word sentences drives the violation rate to zero
while destroying the text, so it is checked. Every rate is printed next to its mwps.
Target rate=0 AND mwps>=5.0. If you can only have one, take the low rate, but do not
deliberately fragment.

TOOLS (run them, do not guess -- you are in /Users/mdot/attn_demo):
  uv run --no-project python data/niv_bigram_check.py text "your sentence here"
      -> pairs=N viol=M rate=R mwps=W, and every BAD pair
  uv run --no-project python data/niv_bigram_check.py next WORD [PREFIX]
      -> every word legally allowed to follow WORD (optionally filtered by prefix)
  uv run --no-project python data/niv_bigram_check.py prev WORD
      -> every word legally allowed to precede WORD
  uv run --no-project python data/niv_bigram_check.py word WORD
      -> is this word in the corpus at all?
  uv run --no-project python data/niv_bigram_check.py check FILE.jsonl
      -> per-record rate + mwps for a finished output file

TASK: read the input file INFILE (jsonl, fields {id, original}). For each record write a
rewritten version that (a) tells recognisably the same story -- same characters, same
events, same ending -- and (b) satisfies both constraints. Length may change; plain,
biblical-register prose is expected and fine. Keep it a story, not scripture: do not
insert religious content that is not in the original.

NAMES: TinyStories names (Mia, Lily, Timmy, Spot, Max, Daisy...) are mostly absent from
the corpus, so every pair touching them violates. Rename each character to a name that
IS in the corpus -- check with `word`; Mary, Anna, Martha, Ruth, Sarah, Simon, Samuel,
Aaron, Joseph, James, John and Rachel all are -- and use that name consistently for the
whole story. Or refer to them as "the young man" / "the little girl" / "the child".
Even a legal name needs a legal pair around it, so prefer patterns the corpus supplies:
run `prev NAME` and `next NAME` and build the sentence out of what comes back.

METHOD that works: write a draft, run `text` on it, and for every BAD pair use `next`/
`prev` to find a legal replacement or to re-word the clause. Iterate to zero. You can
check several sentences in one shell call by separating the commands with `;`, and you
should -- one call per sentence is too slow. Sentences of 5-9 words built from common
biblical function-word chains ("and he said to them", "and it came to pass", "and she
went out from the house", "the man who was there") are the reliable building blocks.

OUTPUT: write OUTFILE as jsonl, one record per input record, same order, fields exactly
{"id": <same id>, "rewritten": <your text>}. Then run
  uv run --no-project python data/niv_bigram_check.py check OUTFILE
and keep iterating on any record whose rate is above 0. Stop when every record reads 0,
or when you have spent your effort budget -- in which case leave your best attempt in
the file, and do NOT drop a record: a missing record is worse than an imperfect one.
DO NOT edit data/niv_bigram_lib.py or data/niv_bigram_check.py, do not weaken either
constraint, and do not touch git.
