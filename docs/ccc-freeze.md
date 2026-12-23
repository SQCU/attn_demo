# CCC · What can be frozen?

[Question 45](metadata-access-SPEC.md#q45--what-can-be-frozen) · 22 December 2026, Pacific time · Byte reader `85b7bfe4`

I would freeze the [canonical mapping](ccc-tokenizer.md#the-part-that-stays-fixed) for declared records with the prior, release cuts, dictionary and tie rule as inputs, alongside the [total byte reader](metadata-total-decoding.md) with its explicit materialization limits. The [qualification results](../reports/2026-12-22-ccc-total.md) separate the byte inverse from rendering a file and from the loader rates.

**Ordinary GPT sampling** needs no tokenizer mask, and [exact support for next IDs and legal stops](metadata-canonical-actions.md#which-prefixes-are-live) follows only if the sampler must both preserve every canonical continuation and exclude every dead end.
The [native reader](../src/data/ccc_codec.h#L95-L98) exposes this optional next-ID set for longest-last value sections after placement, leaving headers, placement itself and scored MinGram outside its scope.

**Generated files** also require `parse(restore(r)) = r` for every admitted record under the same declaration, because two [typed `bytes` records](../src/data/enclosure_declaration.h#L406-L417) can differ in extra metadata that [restoring the file](../src/data/enclosure_restore.h#L44-L46) discards and [reparsing](../src/data/ccc_catalog.h#L133-L137) cannot recover.

Keep the [general recognizer](../src/data/piece_actions.h) for new longest-last vocabularies because the [two-lookup threshold](../CCC.md) fails for a [binary dictionary with all four pairs](metadata-action-factorization.md), where a literal can start exactly when the remaining length is odd.
