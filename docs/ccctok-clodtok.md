# ccctok and clodtok

26 December 2026 · [Homestuck markup, character coverage and held-out counts](../reports/2026-12-26-homestuck-markup.md) · [Measured dictionaries and replay](../reports/2026-12-26-ccctok-clodtok.md) · [Disclosure law](metadata-register-execution.md) · [Output gradients](metadata-vocabulary-gradients.md)

**ccctok** is the causal closure collapsing tokenizer. It writes the CCA3 byte stream and reads it back into a forest of enclosures, supports and values. The source supplies the closure convention. **clodtok** clumps the bytes of that stream into dictionary entries. The clod is a reusable spelling. Its meaning comes from the reader's current question.

Both modules live in [the data header](../src/data/header.py). The [ccctok implementation](../src/data/ccctok.h) can operate alone. [clodtok](../src/data/clodtok.h) uses that same reader during fitting, prefill and incremental decoding.

```python
from pathlib import Path
from src.data.header import ccctok, clodtok

base = Path("cmux-assets/main/closure-atlas/ccc/ccctok-clodtok")
book = clodtok.vocab((base / "clodtok-768.ccv").read_bytes())
data = b"Closure collapsing tokenizer"
wire = ccctok.tokenize(data, kind_tag=int.from_bytes(b"TEXT", "little"))
document = ccctok.detokenize(wire)
actions = clodtok.encode_to_ids_with_scopes(wire, book)
replayed = clodtok.detokenize_ids(actions.ids_u16, book)
original = replayed.restore_bytes()
same_spelling = clodtok.encode_ids(replayed, book) == actions.ids_u16
```

Here `document` and `replayed` are forests. For this byte enclosure `original == data`. For a supplied coefficient field, equality concerns the declared field. Any source transform, quantization or file reconstruction has its own inverse obligation. There is no vocabulary, model or optimizer argument to `ccctok.tokenize`.

### Play a field through the same vocabulary

[Measured GIF and mixed-archive run](../reports/2026-12-26-homestuck-media.md) · [Interactive report](../cmux-assets/main/closure-atlas/ccc/homestuck-media/index.html)

The source parser can supply the literal file tree or the display clock and sparse coefficient changes. `tokenize_gif_field` takes the second route. It emits ordinary CCA3 bytes including all support decisions. `read_field` consumes those bytes or an already decoded forest. The display iterator renders BGRA8 one display at a time. The following uses the `book` loaded above and the installed local copy of the run.

```python
from src.data.header import LiveCorpusLoader

root = Path("/Users/mdot/datasets/uhc-v2-works-ccctok-768-20261226")
gif = (root / "pack/advimgs/ps/autoparry.gif").read_bytes()
wire, cuts = ccctok.tokenize_gif_field(gif, cuts=True)
end = dict(cuts)[8]
prefix = clodtok.encode_to_ids_with_scopes(wire[:end], book)
forest = clodtok.detokenize_ids(prefix.ids_u16, book)
view = ccctok.read_field(forest)
first_display = next(view.displays())
held = ccctok.read_field(wire, through=8, key_only=True)
keys = clodtok.engram_extract_keys(*prefix)
```

Here the 4,131-byte prefix takes 3,388 actions. `view` has 2,337 image terms, 144 motion terms and two displays on the same clock as `held`. The full wire contains 6,333 image terms and 399 motion terms. Timing is given by `durations` multiplied by `time_base`. For a trusted tape, `bind_and_audit=False` on `clodtok.detokenize_ids` or `clodtok.id_transducer` skips site arrays and dictionary spelling audits. The ordinary reader keeps both enabled.

```python
loader = LiveCorpusLoader.from_toml(root / "spectral.toml", vocab_dir=root)
doc = loader.draw(0, modality="motion", split="train", is_chat=True)
frame_source = ccctok.read_field(
    clodtok.detokenize_ids(doc.ids_u16, loader.vocab, bind_and_audit=False)
)
batches = loader.iter_windows(0, 0, 1, 8, 2048, modality="motion", is_chat=True)
batch = next(batches)
batches.close()
```

`spectral.toml` draws only coefficient fields. `actions.toml` exposes the entire catalog, including original files, SWF tags, bytecode blocks, player traces, packet streams and markup. A matching action catalog lets `iter_windows` read just the requested positions. `draw` explicitly requests a whole document. To spell the same CCC bytes with the installed alternate book, pass `vocab_name="mingram"` when constructing the loader.

For large byte trees, `ccctok.detokenize_into(wire, target)` and `clodtok.detokenize_ids_into(ids, book, target)` restore the exact file in a writable buffer of the declared source size. Discard the buffer on a false return. General detokenization remains available on partial or malformed inputs. A physical container, a parsed packet record and a displayed field each have their own inverse.

### The same book on standalone bytes

```python
direct = clodtok.encode_content(data, book, text=True)
recovered = clodtok.decode_content(direct, book, text=True)
```

The standalone call spells one field, with the same native interval rule as a value of the same type in the full stream. Use the same text declaration on both calls. For arbitrary binary data use `text=False`. The standalone form has no CCA3 header, metadata or support. The [archive measurement](../reports/2026-12-26-homestuck-markup.md) prices both routes separately and checks each inverse. Its optional reversible tag rewrites are configured before either route. They leave the standard field tokenizer unchanged.

## An actual spelling

The example emits 44 CCA3 bytes. It uses 30 positions in the published 768-entry book. Spaces in the hex column here separate **dictionary expansions**. The text marker rewrite applies only on the last row.

| ccctok question | Wire interval | Expansion bytes in hex | clodtok IDs |
|---|---|---|---|
| Magic | [0,4) | `43 43 41 33` | `67 67 65 51` |
| Header | [4,8) | `3f 1c 0404` | `63 28 296` |
| Metadata | [8,12) | `5445 58 54` | `633 88 84` |
| Support | [12,16) | `ffffff 0f` | `345 15` |
| Values | [16,44) | `f7f563 6c 6f73 7572 65f6 f563 6f6c 6c 6170 73 696e67f6 f574 6f 6b 656e 69 7a 6572f6` | `378 108 746 472 262 290 499 108 598 115 313 264 111 107 319 105 122 314` |

The header gives the extent 28. The placement admits 28 occupied sites. Entry 345 pays for three actual support octets. Entry 378 conveys the case shift, word opening and first letter together. Entry 262 closes a word with its final letter. Opening the next word immediately after that close restores the omitted space. The decoder already knows the value section ends after 28 reconstructed octets and the corresponding final marker, if owed. No external modality token is required.

## What gets collapsed

1. **Inherit or omit.** ccctok uses the enclosing declarations. A void subtree generates no descendant value bytes. A support word is evidence about presence. An explicit zero, an absent child and a pending question have different effects. clodtok sees only actual bytes.
2. **Expose the observable boundaries.** The ccctok reader partitions a complete wire into positive-length header, metadata, support, value and close spans. Parent spans overlap their contents and contribute no second copy. A close is one byte in CCA3. It is an input to the shared dictionary and has no eligible adjacent byte inside its span.
3. **Rewrite inside the question.** With the marked method, unsigned 8-bit TEXT and CHAT values without a prior XOR use reversible content marking. `f5` and `f6` delimit words, `f7` restores a case shift, and `f8` denotes all caps in the caps-enabled reference. `f9` escapes colliding octets. A leading case marker travels with the opening. A piece may include a boundary and its contents. The close of one word and the opening of another stay separable. The same byte patterns in a binary field remain literal.
4. **Fit and spell the same intervals.** [The native fitter](../src/data/clodtok_fit.h) and the encoder call the same `spelling_intervals` function. Each interval starts a new path problem. All roles share one score table, one set of 256 byte atoms and one total vocabulary budget. There are no role-specific reservations.

This is the structural use of [Land's analysis](https://tokencontributions.substack.com/p/on-the-biology-of-claudes-tokenizer). To run his published reconstruction including normalization and framing, use `clodtok.reference_message(text, version="3.0")` or `"4.7"` with [ctok](https://github.com/sanderland/ctok) 1.4.0. `clodtok.reference_dictionary` imports its content pieces into the reversible byte domain. The compact learned book has different entries and IDs. Neither reference exposes a private production encoder.

## One vocabulary, three configurations

`clodtok.fit_joint(groups, weights, config=..., workers=...)` accepts ordered groups of complete training wires by source. Source order and document order are fixed inputs. The document and wire-byte limits are per source. A document that would cross the byte budget ends that source's sample. There is no partial last document. A seed pair must occur at least twice by default.

The seed ranks adjacency by the weighted sum of each source's pair count divided by its initial atom count. It retains no adjacency across a cut. For a scored book, over the complete tilings of each interval, first minimize piece count and then maximize summed log frequency. Each [MinGram](https://arxiv.org/abs/2606.27019) recount estimates piece probabilities by mixing the per-source token histograms with the configured weights. The default seed cap is $\lceil 1.15 V\rceil$. Two hard recounts precede a single score prune with all literal bytes protected. A final measurement uses the frozen book. A small sample may run out of candidates before filling the budget.

| Book name | Rewrite and ties |
|---|---|
| `clodtok` | Mark declared text, minimize count, maximize score, prefer longer leading pieces except on exact digit ties |
| `mingram` | Use the original interval bytes, minimize count, maximize score, prefer longer leading pieces |
| `mingram-last` | Reuse every MinGram piece and score, minimize count and prefer the longest final piece |

The two unmarked configurations have identical minimum counts per interval because their candidate edges and primary costs are identical. The marked configuration changes both the string and its interior boundaries. Its position count is an empirical question.

## Where causality enters

Write $q_i$ for the next completed physical interval, $h_i$ for the inherited reader state and $B$ for the frozen book. For the canonical encoder,

$$
E_B(q_1\cdots q_k)=\mathop{\Vert}_{i=1}^k
  \operatorname{tile}_B(\operatorname{rewrite}(h_i,q_i)).
$$

The tile operation respects the internal word cuts. A change confined to $q_{k+1}$ or later leaves the encoding through $q_k$ unchanged whenever the earlier disclosures and their boundaries are unchanged. No frequency is refitted on the current document. A partial word, a partial support or an unfinished value interval may change spelling as it grows. Commit at the promised cuts.

For a complete canonical wire $w$, expansion and unmarking recover $D_B(E_B(w)).\mathrm{wire}=w$. On the image of $E_B$, encoding the recovered forest gives the same IDs. Arbitrary sampled IDs may spell the same bytes in several ways. The reader keeps the observation and records spelling discrepancies. A policy replay retains the sampled IDs themselves. Neither canonicalization nor the reader can retroactively replace the actions whose probabilities were scored.

The serial Engram cursor can use previous emitted IDs. The enclosure cursor can use the enclosing state already established before the next ID. `scopes_u16[i]` is sampled before consuming ID $i$. An equivalent prefix therefore has the same pre-action scopes. A 16-bit scope is a lookup input, with possible collisions. It cannot certify equality of enclosures. A learned lookup address may identify two contexts with different payloads.

**Source-level qualification remains separate.** The CCA3 integer stage writer can choose a bit width from the peak code, and its bit-plane writer can declare the highest occupied plane. When magnitude is private until the values, these fields disclose it early. The interval rule preserves whatever the wire already disclosed. The stronger [equal-support law](metadata-register-execution.md) requires a public representation convention independent of the private values. Restoring old wires exactly cannot certify this property.

## Which size the output head pays for

An [Engram lookup](https://arxiv.org/abs/2601.07372) can map many token identities to one memory address while leaving the model's output dimension unchanged. A reversible rewrite **before fitting the output vocabulary** lets the same predicted entry participate in several contexts. The reader supplies the context and in-band distinctions restore the original bytes.

For a linear head $W\in\mathbb R^{V\times D}$ let $P=I-\mathbf1\mathbf1^T/V$. The contrast space has dimension $V-1$. The dimension killed by $W^T$ on that space is $V-1-\operatorname{rank}(PW)$, at least $\max(0,V-1-D)$. See the [derivation](metadata-vocabulary-gradients.md) and [Godey and Artzi](https://arxiv.org/abs/2603.10145).

The configured $D=768$ and $V=768$ leave 767 contrasts. At $V=2048$ the same width forces at least 1,279 missing directions. The smaller design removes that dimensional necessity. Actual rank, logit soft-capping, conditioning, usage frequency and alignment with training gradients still matter. Count positions per identical source, including structural positions, alongside the number of output rows.
