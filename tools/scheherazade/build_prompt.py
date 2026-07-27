import json
import sys

TEMPLATE = """You are a text-generation worker. Do NOT read files, do NOT run commands, do NOT
edit anything. Produce only the final JSON answer.

TASK: Scheherazade the story below into FIVE nested levels of narrative -- a frame
tale containing a tale, containing a tale, containing a tale, containing a tale.
Depth 1 is the outermost frame; depth 5 is the innermost.

HARD CONSTRAINT: the Flesch-Kincaid grade level must STRICTLY INCREASE with depth.
FKGL = 0.39*(words/sentences) + 11.8*(syllables/word) - 15.59.
Aim for these grades, each comfortably above the one before it:
  depth 1: ~3    simple short sentences, one-syllable words, a child voice.
  depth 2: ~8    longer sentences, ordinary multi-syllable vocabulary.
  depth 3: ~13   subordinate clauses, abstract nouns, some latinate diction.
  depth 4: ~18   long periodic sentences, dense polysyllabic abstraction.
  depth 5: ~24+  extremely long single sentences, heavily nominalised technical
                 and philosophical vocabulary, near-impenetrable register.
To raise the grade: lengthen sentences and use longer words. To keep it low: short
sentences, short words.

CONTENT: depth 1 must retell the source story faithfully (same characters, same
events). Each deeper level is a story told BY a character inside the level above
it, and must end by handing off to the next level -- e.g. a character starts to
recount something -- except depth 5, which ends the descent. Each level text must
stand alone as a passage: do not include the deeper level text inside it.
Each level: 90-160 words.

SOURCE STORY:
{story}

Answer with JSON: {{"levels":[{{"depth":1,"text":"..."}}, ... ,{{"depth":5,"text":"..."}}]}}
"""

d = json.load(open(sys.argv[1]))
sys.stdout.write(TEMPLATE.format(story=d["stories"][0]["original"]))
