# What a Homestuck tag tells the tokenizer

26 December 2026 · [GIF motion, Flash, sound and the mixed loader](2026-12-26-homestuck-media.md) · [Interactive measurements](../cmux-assets/main/closure-atlas/ccc/homestuck/index.html) · [Tables](../cmux-assets/main/closure-atlas/ccc/homestuck/) · [ccctok and clodtok](../docs/ccctok-clodtok.md)

**Keep the markup.** In this archive the opening span often tells us where to look for the next dialogue label. It also tells us something about the spelling inside that dialogue. A reversible rewrite can use the same fact to avoid repeating a long tag. These are separate claims with different evidence.

On the 6,476,538 bytes of titles, contents and tooltips, the fixed 768-entry clodtok book took 4,872,997 positions. The most complete field rewrite took 2,765,499 and recovered every original byte. Removing the tags outright took 2,717,189. Keeping the distinction cost 48,310 positions over that destructive control, about 1.78%. With the whole ccctok wire spelled through the same book the three prices were 5,171,832, 3,022,966 and 2,971,856.

The new markup experiments are opt-in transformations of a text field. Ordinary `ccctok` and `clodtok` retain their existing spellings. All comparisons count positions. The private tapes store each position as an unsigned 16-bit integer.

## One example, byte for byte

Use this invented field, with a space after each colon.

```html
<b>Q: hi</b><br /><b>Q: ok</b>
```

1. The first opening is new. Emit the literal bytes `<b>Q:`. Remember the complete spelling in the first of four recent slots. Push just the name `b` for matching a close.
2. Emit ` hi`. At `</b>` the active name determines every byte of the close. Emit `FE` and pop.
3. Emit the new self-closing spelling `<br />`. It becomes the most recent spelling. It leaves no open name.
4. The next `<b>Q:` equals the second-most-recent spelling. Emit `FB` and move that spelling to the front. Push its name. Emit ` ok` and `FE`.

The observation before word marking is thus

```text
literal("<b>Q: hi")  FE  literal("<br />")  FB  literal(" ok")  FE
```

The inverse reads from the left. The first `FE` recovers `</b>` even though no closing name was transmitted. `FB` recovers the exact tag, case, punctuation and label. Had `Q:` changed to `R:` the writer would have had to communicate that distinction. Nothing maps a color deterministically to a person.

The analogy to [Sander Land's analysis](https://tokencontributions.substack.com/p/on-the-biology-of-claudes-tokenizer) is specific. A case instruction can let many observations reuse the spelling of a lowercase word. A pair of boundary marks can determine a missing space. Here the opening supplies the name that is missing at the close. In both cases, make the context explicit, remove only the consequent and let the ordinary dictionary cover the resulting bytes. The storage needed by the context varies.

| Rule | What the reader needs | What can disappear |
|---|---|---|
| Fixed delimiter | The selected finite substitution table | Bytes of that delimiter |
| Repeated tag | Four offsets and lengths into reconstructed text | Complete earlier spelling, including attribute values |
| Exact close | Top open name, then the enclosing name | The repeated closing name and punctuation |
| Local change | Earlier spelling, two lengths, and the new middle | Shared prefix and suffix |
| Joint tag and label | The exact earlier compound as a value | A repeated label only when the spelling says so |

Fixed substitutions are local string rewrites. A fixed number of references to arbitrarily long strings needs access to earlier bytes. Arbitrarily deep matching needs stack state. The page fields reached depth three and the separate game resources reached depth 32 under this scanner. A literal finite-state generalization with bounded storage would need explicit limits. None of this establishes that a closed production Claude tokenizer implements markup references.

### What “canonical” means here

For one specified mode, one exact sequence of fields and a fixed dictionary, the writer chooses one spelling. Two observations differing by attribute case, order, quoting, whitespace, a digit or a control byte must remain distinguishable. If `D(E(x)) = x`, equality of encoded streams implies equality of those exact inputs. A canonical DOM serialization that identifies those differences would need residuals to recover both originals.

The [field rewrite](../tools/closure_atlas/homestuck_markup.h) scans a restricted tag syntax. A tag starts with an ASCII letter after `<` or `</`, permits name continuations and quoted attributes, and ends at an unquoted `>`. A new `<` or a reserved reference byte aborts the candidate. Only an explicit `/>` is self-closing. A close is abbreviated only for the exact active name and exact punctuation. A nonmatch stays literal. The lexer has no renderer or repair pass.

- The delimiter control uses `FA` through `FE` for `</`, ` />`, `/>`, `="` and `">` in that order.
- The contextual modes instead use `FA` through `FD` for ranks zero through three and `FE` for a matched close. Exact matches win. Opening and self-closing spellings update recency. The most recent opening alone is the one-level control. Nested modes keep the open-name stack.
- For a miss, the edit mode computes the longest prefix and then the longest remaining nonoverlapping suffix against each recent spelling. Choose the largest copied length, with recency breaking ties. Require more than five bytes saved before charging the five-byte edit instruction. Write `FF`, rank plus one, three lengths biased by 128, and the changed bytes. Each length is at most 121. Otherwise transmit the literal opening. Literal bytes `FA` through `FF` use the two-byte escape `FF x`.
- The joint mode extends an opening by an immediately following ASCII colon label of at most 32 characters before the colon. It must begin with a letter and may continue with letters, digits, spaces or underscores. It has no list of speaker names or tag names. The close still refers only to the tag name. There were 53,910 such candidates and 49,336 repeated exactly in the four slots. This broader lexical predicate differs from the 53,845 colored dialogue observations below.

Induct on complete instructions. A literal teaches the decoder the same spelling. A reference selects equal prior bytes, an edit copies equal prior intervals around the same residual, and a matched close consults equal active names. Each instruction updates both states identically. Every reference and residual goes through the same 256 byte atoms and the same budget of dictionary pieces. The transform mode is a public tape configuration, named by its view. The reported counts assume a fixed mode per tape and charge no per-field selector. Interleaving unknown modes would require a declaration.

This argument concerns canonical encoder outputs. The encoder may need the rest of a tag, a label or a dictionary interval to commit its choice. A whole field is the release unit. No claim is made that truncating a UTF-8 character, an unclosed quote or an arbitrary dictionary parse gives a uniquely final spelling.

## What was measured

The [source adapter](../tools/closure_atlas/homestuck_index.swift) follows the story-6 selection in Unofficial Homestuck Collection 2.5.7 and the local v2 Asset Pack. It includes 8,124 numbered pages and the four secret pages. “Original” here refers to the actual pack, which stores page records in `archive/data/mspa.json`. No live website reconstruction is assumed.

| View | Fields | Source bytes | clodtok 768 | ccctok → clodtok 768 |
|---|---:|---:|---:|---:|
| Original page properties, including inner CRLF and JSON escapes | 8,128 | 8,955,625 | 6,674,863 | 6,940,285 |
| Unescaped title, content and optional scratch tooltip, with tags | 16,276 | 6,476,538 | 4,872,997 | 5,171,832 |
| Stripped reading control | 16,276 | 3,846,900 | 2,717,189 | 2,971,856 |
| Optional Damara dialogue | 10 | 25,529 | 19,881 | 20,439 |
| Game text resources, including XML and scripts | 88 | 1,748,735 | 1,273,961 | 1,303,137 |

These are overlapping views. The record starts at its property key quote and ends at the corresponding object brace. Empty fields stay in the roster. The stripped view maps `<br />` to a newline, removes recognized tags and decodes the four observed entities. It cannot recover tags. The 88 game resources also appear in the file census. As a separate public API check, one continuous 10,090,113-byte `mspa.json`, including other stories and the outer JSON, yielded 7,460,173 standalone positions and 7,620,354 through ccctok. Both inverses recovered the file.

### What the separate rewrites bought

| Page field spelling | Rewritten bytes | Direct IDs | Wire bytes | Full IDs |
|---|---:|---:|---:|---:|
| Literal tags | 6,476,538 | 4,872,997 | 7,556,941 | 5,171,832 |
| Fixed delimiter substitutions | 6,160,646 | 4,557,091 | 7,199,632 | 4,850,573 |
| Four recent spellings and one active name | 4,237,960 | 3,090,175 | 5,031,786 | 3,352,591 |
| Four recent spellings and a name stack | 4,236,688 | 3,089,309 | 5,030,384 | 3,351,713 |
| Stack plus tag edits | 4,139,589 | 3,019,333 | 4,921,029 | 3,280,125 |
| Stack, edits and exact label binding | 3,931,377 | 2,765,499 | 4,686,288 | 3,022,966 |

The first two alternatives use different codes. The delimiter baseline does not run before the four-slot modes. There were 187,070 tags, 731 distinct spellings, 60,201 span pairs, 573 anchor pairs, 64,831 breaks, 691 images and 61 color values. The four slots reused 115,726 of 126,296 openings and self-closing tags. A single active name recovered 60,560 closes. The stack recovered all 60,774. Most of the savings come from repeated openings. The stack accounts for 214 additional recoverable closes in this corpus. On game resources the corresponding counts were 2,536 and 3,775, with 16 other lexical closes preserved literally.

The outer reader sees one `TEXT` enclosure per field. With literal markup, 114,912 header IDs, 48,828 metadata IDs and 135,095 support IDs accompany the 4,872,997 value IDs. Of these structural positions, 150,123 use multi-byte pieces. The value IDs exactly equal standalone clodtok for every field here. The fields contain no NUL and all source sites of each spelling are occupied. This is an observation about these fields. ccctok does not parse a DOM or establish a separate scope for each HTML tag.

All 136 measured combinations of view and book (730,744 field comparisons including repeats) recovered the input declared for that view, including the inverse rewrite. Every canonical tape retiled identically. The [on-disk reader](../tools/closure_atlas/homestuck_replay.cc) separately sought through all 28 saved pairs and compared each decoded byte sequence with source. [Text and role counts](../cmux-assets/main/closure-atlas/ccc/homestuck/text.tsv) · [Rewrite counts](../cmux-assets/main/closure-atlas/ccc/homestuck/edits.tsv) · [Disk replay](../cmux-assets/main/closure-atlas/ccc/homestuck/replay.tsv)

## Did clodtok match the reference?

The external reference is [Land’s public ctok reconstruction](https://github.com/sanderland/ctok) 1.4.0. The study compares its versions 3.0 and 4.7, without querying a private Anthropic tokenizer. The [reference adapter](../tools/closure_atlas/homestuck_reference.cc) calls `ctok.engine.tile` and inspects its pieces before display notation. The 7 and 11 fixed positions per message, respectively, are tabulated separately. A framing effect can still occur *inside* a content piece.

The vocabulary census and occurrence census have different denominators. “Merged mark” means a piece with at least one of the four word or case marks and at least two expansion bytes. “Mark + content” additionally requires an ordinary byte in the piece. An opening plus a shift alone satisfies only the former. “Both” counts openings and endings on the same piece. Punctuation may have borders too. Binary bytes that happen to equal a marker are excluded from the lexical census.

| Published or frozen vocabulary | Entries | Open | Close | Both | Merged mark | Mark + content |
|---|---:|---:|---:|---:|---:|---:|
| ctok 3.0 | 48,813 | 30,852 | 27,851 | 19,675 | 39,026 | 39,026 |
| ctok 4.7 | 15,283 | 5,747 | 5,022 | 2,127 | 8,640 | 8,640 |
| clodtok 768 | 768 | 125 | 127 | 43 | 207 | 206 |
| clodtok 2,048 | 2,048 | 451 | 497 | 205 | 746 | 745 |

The 3.0 and 4.7 imports contain 48,975 and 15,443 entries. Their 256 byte atoms include raw fallback support. Engine spellings add end marks to seven and four contraction forms respectively. See the separate `published`, `engine` and `available` rows.

| Occurrences on original markup | Positions | Open | Close | Both | Merged mark | Mark + content |
|---|---:|---:|---:|---:|---:|---:|
| ctok 3.0 | 2,251,196 | 1,255,468 | 1,283,819 | 964,741 | 1,553,084 | 1,553,084 |
| Reversible import 3.0 | 2,248,067 | 1,244,479 | 1,283,837 | 964,737 | 1,544,830 | 1,544,830 |
| ctok 4.7 | 2,792,492 | 1,255,468 | 1,283,819 | 724,715 | 1,776,018 | 1,776,018 |
| Reversible import 4.7 | 2,787,119 | 1,244,479 | 1,283,837 | 724,709 | 1,768,116 | 1,768,116 |
| clodtok 768 | 4,872,997 | 1,244,479 | 1,283,837 | 199,049 | 1,677,317 | 1,657,050 |
| clodtok 2,048 | 3,938,594 | 1,244,479 | 1,283,837 | 322,437 | 1,886,043 | 1,882,896 |

**Where the disagreement comes from.** Give native clodtok the reference’s fully marked input and imported dictionary. The ordered expansion of every piece matched across all five source views, 40,778 fields per version. Now start from the original markup and let each front end do its own marking. In each version 5,246 fields match outright. In 10,985 more, the reference has exactly one extra initial opening mark, including the 2,699 empty fields. Among the remaining 45, the first discrepancy after allowing that leading mark occurs at 24 space–apostrophe seams, 18 punctuation boundaries next to repeated spaces and three non-ASCII symbol borders. The reference normalization changes one markup field and all 8,128 raw properties. Adopting destructive normalization would forfeit byte recovery unless those differences were encoded separately.

The smaller books share the reversible marking convention. They absorb fewer marks per vocabulary and leave many standalone occurrences. On the original markup the 768-entry book used 341,315 bare opens and 310,635 bare closes, against 3,543 and 35,011 in ctok 4.7. No measured text stream had a piece spanning an end mark followed by a new opening. [Reference census](../cmux-assets/main/closure-atlas/ccc/homestuck/reference.tsv) · [Native census](../cmux-assets/main/closure-atlas/ccc/homestuck/markers.tsv) · [Field agreement](../cmux-assets/main/closure-atlas/ccc/homestuck/agreement.tsv) · [Message charges](../cmux-assets/main/closure-atlas/ccc/homestuck/frames.tsv)

## What the markup predicts

I split at archive page ID 008400, an explicit early/later comparison within this story. The four secrets follow the numbered pages. The early block has 13,012 fields and 5,178,964 bytes. The later block has 3,264 fields and 1,297,574 bytes. This treats the four secrets as held out regardless of their story placement. The experiments use two distinct notions of history.

### An already visible opening

Take an exact `<span style="color: …">` followed immediately by a label matching `[A-Za-z][A-Za-z0-9_ ]{0,31}:`. This is a label observation, with no character identity inferred. There were 41,883 earlier and 11,962 later observations. A rolling lookup uses only previous labels. It updates after every observation, including on the later pages.

| Later observations | Number | Copy preceding label | Copy preceding label under this color |
|---|---:|---:|---:|
| All recognized labels | 11,962 | 7,964 | 11,833 |
| Color changed since previous label | 3,961 | 26 | 3,895 |
| Same color already seen in this field | 10,756 | 7,588 | 10,678 |

All later colors occurred earlier. Freezing the earlier most frequent label for each color gives only 845 correct. The global earlier mode gives seven. A color is useful as an address into recent history, and a poor fixed identity. Even the best rolling lookup made 129 errors. The encoder always pays for distinctions the decoder cannot recover.

The joint tag/label rewrite predicts a single compound action. It would be leakage to consume that action and then claim to have predicted the label it contains. The label comparison reads the literal opener before the label. [Counts and controls](../cmux-assets/main/closure-atlas/ccc/homestuck/cue.tsv)

### A spelling distribution inside a span

On stripped text, 23,965 of 715,057 ASCII alphanumeric runs contain both letters and digits. Of these, 14,948 have digits between letter groups. They create 19,540 extra letter stretches relative to one stretch per mixed run. There are also 76,383 all-capitals, letters-only runs of length four or more. These counts include ordinary abbreviations and numbers. They do not classify intent.

For a more specific comparison, take the segment after each recognized colored label up to the next tag. In these segments under `#008282`, 13,395 of 20,470 runs mix letters and digits. Digits 1, 3 and 4 account for 20,241 of 20,265 digit occurrences in those runs. Under `#005682`, one digit, 8, accounts for 4,194 of 4,199. Under `#a10000` all 1,145 are 0. Exact spelling matters. Treating these characters indiscriminately as numerals would discard a large source of regularity.

Let \(D\) be the identity of a digit selected from such a mixed run and \(C\) its opening color. Over 27,627 occurrences, the pooled empirical mutual information \(\sum_{c,d}\hat p(c,d)\log_2[\hat p(c,d)/(\hat p(c)\hat p(d))]\) is **1.102 bits per selected digit**. This is a descriptive plug-in estimate. For a separately priced comparison, freeze tables on 22,024 earlier occurrences. Use a half-count for each possible digit, \(q(d\mid c)=(n_{cd}+1/2)/(n_c+5)\), and the same rule globally. On 5,603 later occurrences,

\[
  \frac{1}{5603}\sum_i \log_2\frac{q(d_i\mid c_i)}{q(d_i)}
  = 2.17748-1.23429 = 0.94319 \text{ bits per digit}.
\]

This is a held-out log-score difference for two specified predictors. Membership in a mixed run is supplied retrospectively. Costs for identifying those positions, the color, and all other bytes are outside this comparison. [Spelling counts](../cmux-assets/main/closure-atlas/ccc/homestuck/spellings.tsv) · [Full digit contingency table](../cmux-assets/main/closure-atlas/ccc/homestuck/digits.tsv) · [Scores](../cmux-assets/main/closure-atlas/ccc/homestuck/digit-cost.tsv)

## Where the unusual characters are

| Source | Non-ASCII scalars | Distinct | Locations | Split by clodtok 768 | Split by ctok 4.7 |
|---|---:|---:|---:|---:|---:|
| Title, content and tooltip | 38 | 29 | 7 pages | 38 | 9 |
| Optional Damara dialogue | 1,783 | 321 | 10 entries | 1,783 | 91 |
| Game resources | 1,847 | 353 | 8 XML files | 1,847 | 174 |

- Pages 005661, 005662 and 005663 contribute 6, 25 and 2 respectively. They stage a damaged disc with letters and symbols intruding into ordinary words. Examples include `Î`, `ø`, `€`, `œ` and `™`. The field on 005662 also contains BEL (U+0007) and DC1 (U+0011), which are ASCII controls. The other four pages contribute three `é` and two `™`. NFC changes none of these fields. NFKC would change four. No encoding repair or compatibility folding was applied.
- The optional dialogue includes 1,003 hiragana, 372 CJK ideographs and 145 katakana. Its counts belong to the separately stored `damara` array. The game resources contain dialogue of their own. Adding both as independent story text would risk counting related passages twice.
- In the XML, some letters function as drawing elements. The Greek `ω` appears 29 times, including in `=^･ω･^=`. Other faces use Kannada `ಠ`, Cyrillic `Д` and Canadian syllabics `ᕦ` and `ᕤ`. A script classifier alone would misdescribe their role. The 4.7 reference holds 27 omega occurrences in larger pieces and two alone. The frozen 768-entry book makes one internal byte cut in each. Every byte survives.
- There are also 1,572 `&quot;`, 831 `&gt;`, 814 `&lt;` and 464 `&amp;` spellings. They are ASCII sequences in the markup. Unescaping them changes spelling and therefore the object under measurement.

The [character inventory](../cmux-assets/main/closure-atlas/ccc/homestuck/unicode.tsv) includes every non-ASCII scalar and unusual control with names and locations. The [token cuts](../cmux-assets/main/closure-atlas/ccc/homestuck/unicode-tiling.tsv) count how many scalars cross boundaries, how many internal cuts occur, and whether unsplit scalars stand alone or share a piece. The 2,048-entry frozen book still splits every non-ASCII scalar in these views. “Split” means a code point spans multiple pieces, even when two of its UTF-8 bytes already share one piece.

## Which merged instructions survive on later pages?

Use the [existing native fitter](../src/data/clodtok_fit.h) on all disclosures in the early fields. The fitter uses 256 byte atoms, maximum piece length 12, a 1.15 seed multiplier, two recount iterations before pruning, a probability floor of \(10^{-30}\) and minimum pair frequency two. These are existing settings. The only change to the data budget is allowing the entire early block. The following entries are **direct positions on the same later bytes**. Each row keeps its fitted 768-entry dictionary fixed. The last column also prices the whole wire for the joint spelling.

| Fitted on | Literal | Tag edits | Tags with labels | Whole wire with labels |
|---|---:|---:|---:|---:|
| Earlier literal markup | 572,017 | 447,554 | 411,553 | 441,526 |
| Earlier tag edits | 664,986 | 419,490 | 384,843 | 415,080 |
| Earlier tags with labels | 674,222 | 447,402 | 375,216 | 405,447 |

The diagonal isolates what each scheme achieves after fitting. The third column isolates the effect of changing only the fitting inputs. On the joint later view the last dictionary used 16,657 pieces containing a markup instruction, of which 13,576 were multi-byte, drawn from 19 distinct merged pieces. In 75 positions a markup instruction and a Land marker occur in the same piece. Those are lexical rewrite bytes inside the value span. The actual ccctok header, metadata, support and close have separate counts and cannot fuse across their boundaries.

For a length control, the unmarked MinGram 768 book fitted to the corresponding early spelling took 425,273 later literal positions or 342,645 later joint positions. So the reversible rewrite also helps the unmarked dictionary, and the marked approach is longer by this measure. The reference reconstruction and the smaller fitted books differ in both vocabulary and training material. These numbers cannot rank GPT quality. [Fit settings and sizes](../cmux-assets/main/closure-atlas/ccc/homestuck/prefix-fit.tsv) · [ID frequencies by role](../cmux-assets/main/closure-atlas/ccc/homestuck/text-frequency.tsv)

### Actual Engram address reuse

The [disk replay](../tools/closure_atlas/homestuck_replay.cc) steps the repository's `EngramCursor` on the **frozen** 768-entry ccctok tapes. Each field resets its reader and cursor. For ID \(t\), the scope comes from the reader before ID \(t\), and the key uses ID \(t\) to look up its successor. No key spans the end of a field. Each of the 24 heads has 131,072 slots. An early observation overwrites the slot with its full 64-bit key and its actual successor. Later observations only look up. An occupied slot with a different key counts as a miss. The value/structure split is applied only when scoring.

| Later value targets | Positions | Serial three-ID key present | Correct successor | Wrong or absent |
|---|---:|---:|---:|---:|
| Literal markup | 1,006,088 | 88.56% | 57.39% | 428,649 |
| Tags with labels | 530,330 | 80.79% | 36.50% | 336,741 |
| Stripped control | 529,569 | 81.15% | 33.12% | 354,159 |

These are averages across serial heads 4–7, with misses rounded to the nearest position. The denominator for correctness is **all** value targets. The corresponding two three-ID enclosure heads 16–17 give 57.15%, 36.14% and 33.15%. The three-ID mixed head 21 gives 57.72%, 36.30% and 33.14%. There were only two pre-action scope IDs over the later value positions of each view. A single `TEXT` enclosure does not expose the speaker-color history to the native scope hash. The earlier color lookup explicitly uses a different observation.

The literal tape contains many easy repeated tags. Removing much of that repetition lowers the fraction of correct lookups while removing even more predictions. The joint rewrite has only 761 more later value positions than the stripped control and leaves roughly 17,417 fewer misses per serial three-ID head. This is an address and last-successor comparison. It measures neither a trained Engram nor a transformer loss. [All 24 heads](../cmux-assets/main/closure-atlas/ccc/homestuck/engram.tsv)

## What the file census covers

The page references resolve to 9,162 distinct direct media files, 169 additional inline files and 117 additional scratch banners. The census includes 1,920 more supporting files from `storyfiles/hs2`. Repeated references stay in their original records. The file measurements count each resolved path once.

| File result | Count |
|---|---:|
| Files recovered on both routes | 11,368 of 11,368 |
| Original bytes | 2,840,300,081 |
| Direct clodtok 768 positions | 2,817,277,569 |
| ccctok wire bytes | 3,189,839,066 |
| ccctok → clodtok 768 positions | 2,880,991,616 |
| Files yielding audio or video packet spans | 9,562 |
| Retained video and audio packet spans | 92,727 and 727,027 |
| Files with multiple video spans | 5,270 |

The [native driver](../tools/closure_atlas/homestuck_media.cc) consumes the actual file bytes. The repository's [shared FFmpeg reader](../src/data/cca/media_spans.h) provides packet offsets and a header/keyframe convention for GIF, MP4, MP3, WAV and Ogg files. Gaps and tails are preserved. Grouping aims for 8 MiB at whole-span boundaries with at most 65,534 spans per release. Earlier parents are represented at the new root. This is a file-order packet convention, with no claim of reproducing all decoder dependencies. Text resources use the text spelling. Other bytes, including 448 SWFs, PNGs, JPEGs and fonts, round-trip as opaque files. No OCR, Flash execution, embedded string extraction, rasterization or synthesized audio contributes to the text counts. [File census](../cmux-assets/main/closure-atlas/ccc/homestuck/assets.tsv) · [File frequencies](../cmux-assets/main/closure-atlas/ccc/homestuck/asset-frequency.tsv)

## Reproduction and retrieval

The full run used committed revision `aa411826` on an Apple Silicon M6 worker. The [driver](../tools/closure_atlas/homestuck_measure.sh) expects an authorized UHC v2 pack, Swift, C++20, Python with pybind11 and [ctok 1.4.0](https://pypi.org/project/ctok/1.4.0/), and FFmpeg libraries. The measured install used CPython 3.12.14, regex 2026.7.19 and a static [FFmpeg 8.0.1](https://ffmpeg.org/releases/) build. Only the reference oracle invokes the external Python tokenizer. Native code handles the archive, tag rewriting, vocabulary fits, primary tokenization and tape replay. The command takes the pack root containing `archive/data/mspa.json` and `storyfiles/hs2`. When transferring a subset also bring the externally referenced inline assets under `scraps2` at the pack root.

```sh
PY=/path/to/python AV_PREFIX=/path/to/ffmpeg \
  sh tools/closure_atlas/homestuck_measure.sh "$PACK" "$RUN"
```

`$RUN/public` contains the offline report and numeric tables. The repository retains only that material. `$RUN/private` holds a frozen book, nine local prefix fits and the saved frozen-book tapes. The uncompressed paired IDs take about 11 GiB. Keep `index`, `reference` and `private` out of version control. The two primary files in each pair use little-endian U16 positions. Offsets and release lengths in the private TSVs are in IDs. Each field starts a fresh rewrite and dictionary problem. The text index names the field and the file index gives the exact pack-relative path. From a checkout one may also compile only the reader, which requires neither the pack nor a model for individual retrieval.

```sh
clang++ -std=c++20 -O3 -pthread -Isrc/data \
  tools/closure_atlas/homestuck_replay.cc $(pkg-config --cflags --libs libzstd) -o "$RUN/hsreplay"
"$RUN/hsreplay" "$TAPES" direct text markup 005662 content > direct.field
"$RUN/hsreplay" "$TAPES" ccc text markup-label 005662 content > restored.field
cmp direct.field restored.field
"$RUN/hsreplay" "$TAPES" ccc text record 001901 property > page.property
"$RUN/hsreplay" "$TAPES" ccc media storyfiles/hs2/08074.gif > restored.gif
```

The saved tapes from the integrated run and from separately invoked stages compared byte for byte. The public surface for new standalone bytes is `clodtok.encode_content(data, book, text=True)` followed by `clodtok.decode_content(ids, book, text=True)` through `src.data.header`. Use `text=False` for opaque bytes. The optional markup modes remain source adapters in the archive experiment. They never change the global alphabet, the CCC reader, or the behavior of existing callers.
