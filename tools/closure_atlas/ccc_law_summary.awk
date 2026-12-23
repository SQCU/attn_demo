# Read one book's numerical observations only. No source acquisition or
# tokenizer code. A missing measurement and a disagreement are separate.
BEGIN { FS = OFS = "\t"; OFMT = "%.0f" }
FNR == 1 {
    file = FILENAME
    sub(/^.*\//, "", file)
    next
}
file == "short.tsv" {
    short_n += $4; short_file += $6; short_choice += $10 + $11; short_site += $12
    aliases += $14; pushed += $15; accepted += $16
}
file == "snapshots.tsv" {
    snapshots++; snapshot_file += $19; snapshot_changes += $7 + $18
}
file == "physical.tsv" {
    physical += $5; physical_file += $14 + $15; whole_file += $16
    intervals += $6 + $7 + $8 + $9 + $10 + $11
    next_site += $12; projection += $13
    if ($3 != 0) { contrasts += $5; staged += $17; whole += $18 }
}
file == "documents.tsv" {
    inputs++; complete += ($7 == "complete")
    octets += $4; tokens += $5; rows += $9 + $10
}
file == "files.tsv" {
    inspected[$4] += $7
    changed[$4] += $8 + $9 + $10
}
file == "omission.tsv" {
    spells++; spell_changes += $18 + $19
}
file == "causality.tsv" {
    decisions += $4; targets += $5; role += $12 + $13 + $14
    windows += $15 + $16; boundaries += $17 + $18 + $19
}
file == "contrasts.tsv" {
    attempts++; finished += ($4 == "complete"); levels += $6
    inherited += $15; repeated += $14
    nibble += $16; kept += $17; recovered += $18
    coefficients += ($3 == "chp")
}
file == "changes.tsv" {
    edits++; early += $12; unchanged += $13
}
file == "views.tsv" {
    cuts++; wrong_cut += $10 + $11 + $12
}
file == "releases.tsv" {
    streamed += $12; stream_bytes += $13 + $14 + $15
    sent += $5; received += $9; schedule += $10 + $11
}
function row(property, observation, offered, measured, errors) {
    print property, observation, offered+0, measured+0, errors+0
}
END {
    print "property", "observation", "opportunities", "observed", "disagreements"
    small = 1 + 256 + 256*256
    files = 3*256*256
    changes = 3*256*255
    row("inverse", "zero through two octets", 2*small, 2*short_n, short_file)
    row("inverse", "CHP1 staged file reads", 2*files, 2*physical, physical_file)
    row("inverse", "CHP1 whole support file reads", files, physical, whole_file)
    row("inverse", "snapshot or ordinary file reads", 2*3*4, snapshots, snapshot_file)
    row("omission", "short support and value intervals", 2*small, 2*short_n, short_choice)
    row("omission", "CHP1 expected intervals", 6*files, 6*physical, intervals)
    row("omission", "snapshot or ordinary declarations", 2*3*4, snapshots, snapshot_changes)
    row("causality", "short files with pre-action observations", small, short_n, short_site)
    row("causality", "CHP1 files with pre-action observations", files, physical, next_site)
    row("causality", "CHP1 paused and resumed views", files, physical, projection)
    row("causality", "staged prefix after low change", changes, contrasts, staged)
    row("negative control", "whole support under staged promise", changes, contrasts, whole)
    row("stronger online filter", "aliases consumed through push", aliases, aliases, pushed)
    row("canonical close", "aliases accepted at close", aliases, pushed, accepted)
    if (inputs || attempts) {
        row("inverse", "panel source bytes by one ID", octets, inspected["one-id"], changed["one-id"])
        row("inverse", "panel source bytes by prefill", octets, inspected["prefill"], changed["prefill"])
        row("inverse", "order and received facts by document", inputs, complete, rows)
        row("inverse", "bytes under both release schedules", 2*octets, streamed, stream_bytes)
        row("inverse", "low nibble physical edits", 2*coefficients, nibble, nibble-recovered)
        row("omission", "panel sparse spellings and boundaries", inputs, spells, spell_changes)
        row("omission", "inherited headers", inputs, repeated, repeated-inherited)
        row("causality", "panel pre-action decisions", tokens, decisions, role)
        row("causality", "shifted predictions and histories", tokens-inputs, targets, windows)
        row("causality", "cursor states, crossings and stops by document", inputs, complete, boundaries)
        row("causality", "completed contrast presentations", inputs, finished, 0)
        row("causality", "layer views", levels, cuts, wrong_cut)
        row("causality", "protected prefixes", 2*levels, edits, early)
        row("causality", "changed intervals", 2*levels, edits, unchanged)
        row("causality", "protected physical prefixes", 2*coefficients, nibble, nibble-kept)
        row("causality", "publication roles and stops", sent, received, schedule)
    }
}
