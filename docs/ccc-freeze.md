# CCC · What can be frozen?

[Question 45](metadata-access-SPEC.md#q45--what-can-be-frozen) · 22 December 2026, Pacific time · Native revision `e37a1368`

I would freeze the [shared sparse reader and writer](ccc-tokenizer.md#the-part-that-stays-fixed) for declared records now, keeping the prior, declared release cuts, dictionary and tie rule as explicit inputs.

**Rejection-free generation of whole documents** still needs an exact answer at every prefix about which next IDs and stops permit a canonical completion.
The [native reader](../src/data/ccc_codec.h#L95-L98) offers that choice set for longest-last value sections after placement, leaving headers, placement itself and scored MinGram outside its scope.

**Generated files** also require `parse(restore(r)) = r` for every admitted record under the same declaration, because two [typed `bytes` records](../src/data/enclosure_declaration.h#L406-L417) can differ in extra metadata that [restoring the file](../src/data/enclosure_restore.h#L44-L46) discards and [reparsing](../src/data/ccc_catalog.h#L133-L137) cannot recover.

Keep the [general recognizer](../src/data/piece_actions.h) for new longest-last vocabularies because the [two-lookup threshold](../CCC.md) fails for a [binary dictionary with all four pairs](metadata-action-factorization.md), where a literal can start exactly when the remaining length is odd.
