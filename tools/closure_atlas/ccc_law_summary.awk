# Read one book's numerical observations only. No source acquisition or
# tokenizer code. A missing measurement and a disagreement are separate.
BEGIN { FS = OFS = "\t"; OFMT = "%.0f" }
FNR == 1 {
    file = FILENAME
    sub(/^.*\//, "", file)
    next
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
function row(property, observation, offered, measured, errors) {
    print property, observation, offered+0, measured+0, errors+0
}
END {
    print "property", "observation", "opportunities", "observed", "disagreements"
    if (inputs) {
        row("inverse", "panel source bytes by one ID", octets, inspected["one-id"], changed["one-id"])
        row("inverse", "panel source bytes by prefill", octets, inspected["prefill"], changed["prefill"])
        row("inverse", "panel source bytes by detokenize", octets, inspected["detokenize"], changed["detokenize"])
        row("inverse", "order and received facts by document", inputs, complete, rows)
        row("omission", "panel sparse spellings and boundaries", inputs, spells, spell_changes)
        row("causality", "panel pre-action decisions", tokens, decisions, role)
        row("causality", "shifted predictions and histories", tokens-inputs, targets, windows)
        row("causality", "cursor states, crossings and stops by document", inputs, complete, boundaries)
    }
}
