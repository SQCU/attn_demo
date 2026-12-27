# Offline, single-lane measurement of a Clang AArch64 listing built with
# -mno-red-zone. Count only the original instructions in the map. Never
# use the elapsed time of the binary produced with these counters.
function group(s) {
    if(s~/5Vocab|7clodtok/) return "dictionary"
    if(s~/5tiles4Team|5tiles6Worker|5tiles8Requests|5tiles4Scan|5tiles10Neighbours|5tiles2To|5tiles8adjacent|5tiles7descend/) return "dispatch"
    if(s~/9Projector|6Digits|8contract|10Projection/) return "projection"
    if(s~/8TimeGrid|5Panel|4Cell|5Plane|6Signal|18lift_changed_sites|5Patch|16compose_interval/) return "lift"
    if(s~/5Frame|6Source|5Paint|6Reader/) return "indexed"
    if(s~/5Layer|7Support|10Disclosure|11Publication|5Graph|8Fragment|5tiles3Run|13Neighbourhood|6Scheme|4Role|9Placement|11RankedMasks|8RankPlan/) return "disclosure"
    return "other"
}
function beginblock(    l) {
    l="LtileCount" ++count
    print "\tstp\tx16, x17, [sp, #-16]!"
    print "\tadrp\tx16, " l "@PAGE"
    print "\tldr\tx17, [x16, " l "@PAGEOFF]"
    print "\tadd\tx17, x17, #1"
    print "\tstr\tx17, [x16, " l "@PAGEOFF]"
    print "\tldp\tx16, x17, [sp], #16"
    fresh=0
}
function record(op,reg,    splitop,instr,v,n,bits,kind,k) {
    split(op,splitop,/\./);instr=splitop[1];v=splitop[2]
    n=v+0; if(!n)n=1
    bits=n==1?"scalar":substr(v,length(v))
    k=1
    if(instr~/^(fmla|fmls|fmadd|fmsub|fnmadd|fnmsub|fmul|fneg|fadd|fsub|fdiv|fmax|fmin|fabs|fsqrt)$/) {
        kind=(v~/d$/ || reg~/^d/)?"fp64":"fp32"
        if(instr~/^(fml|fn?m(add|sub))/) k=2
    } else if(instr~/^[us]dot$/) {kind="int.b";k=8}
    else if(instr~/^(add|adds|adc|adcs|addp|sub|subs|sbc|sbcs|neg|negs|ngc|ngcs|mul|madd|msub|umaddl|umsubl|smaddl|smsubl|umull|smull|umulh|smulh|umax|umin|smax|smin|udiv|sdiv|abs|uaddl2?|saddl2?|ushll2?|sshll2?|rshrn2?|shrn2?|ushr|sshr|ushl|sshl|shl|lsr|lsl|asr|and|ands|bic|bics|eor|orr|orn|mvn|bsl|bfi|bfxil|ubfx|sbfx|ubfiz|sbfiz|extr|ror|clz|rbit|cnt|eon|sqsub|uqsub|uqadd|sqadd)$/) {
        kind="int." bits
        if(instr~/[mu]?(madd|msub)/)k=2
    } else if(instr~/^(ld|st|prfm|cas|swp)/) kind="memory"
    else if(instr~/^(b|bl|blr|br|cbz|cbnz|tbz|tbnz|ret)$/) kind="control"
    else if(instr~/^(cmp|cmn|tst|ccmp|cme|cmh|cml|cmt|csel|csinc|csinv|cset|cinc|cneg|fcm|fcsel)/) kind="predicate"
    else if(instr~/cvt/) kind="convert"
    else kind="other"
    print count,owner,op,kind,n*k > data
}
/^__?[a-zA-Z_][^:]*:/ {symbol=$1;owner=group(symbol)}
/\.cfi_startproc/ {active=symbol~/3cca|7observe/;fresh=1}
/\.cfi_endproc/ {active=0}
/^LBB[0-9]+_[0-9]+:/ {fresh=1}
/^[ \t]+\.loh[ \t]/ {next}
active && /^\t[a-z]/ {
    if(fresh)beginblock()
    record($1,$2)
    if($1~/^(b|b\.[a-z]+|br|ret|cbz|cbnz|tbz|tbnz)$/)fresh=1
}
{print}
END {
    print "\t.section __DATA,__data\n\t.p2align 3\n\t.globl _tile_start\n_tile_start:"
    for(i=1;i<=count;i++)print "LtileCount" i ":\n\t.quad 0"
    print "\t.globl _tile_stop\n_tile_stop:\n\t.quad 0"
}
