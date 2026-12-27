// Asset Pack v2, Unofficial Homestuck Collection 2.5.7. Never run a movie,
// evaluate markup, or follow a remote URL. Text and files remain on the worker.
import Foundation

typealias Object = [String: Any]
let args = CommandLine.arguments
let root = URL(fileURLWithPath: args[1], isDirectory: true).resolvingSymlinksInPath()
let output = URL(fileURLWithPath: args[2], isDirectory: true)
let files = FileManager.default
try files.createDirectory(at: output, withIntermediateDirectories: true)
let source = try Data(contentsOf: root.appendingPathComponent("archive/data/mspa.json"))
let mspa = try JSONSerialization.jsonObject(with: source) as! Object
let story = mspa["story"] as! [String: Object]
let secrets = ["darkcage","darkcage2","pony","pony2"]
let numbered = [1901...4298,4300...4937,4939...4987,4989...9801,9805...10030]
    .flatMap { $0.map { String(format:"%06d",$0) } }
let pages = numbered + secrets

// Take the actual JSON property from opening key quote through the matching
// object brace. Foundation supplies the separate unescaped string view.
func rawProperties(_ data: Data) -> [String: Range<Int>] {
    let a = [UInt8](data)
    var depth = 0, begin = 0, key = "", i = 0
    var fields = [String: Range<Int>]()
    while i < a.count {
        let c = a[i]
        if c == 34 {
            let start = i
            i += 1
            while i < a.count && a[i] != 34 {
                if a[i] == 92 { i += 1 }
                i += 1
            }
            if depth == 2 {
                begin = start
                key = String(decoding:a[(start+1)..<i], as:UTF8.self)
            }
        } else if c == 123 {
            depth += 1
        } else if c == 125 {
            if depth == 3 { fields[key] = begin..<(i+1) }
            if depth == 2 { break } // "story" is the first object in pack v2
            depth -= 1
        }
        i += 1
    }
    return fields
}
let properties = rawProperties(source)
let tags = try NSRegularExpression(pattern:#"<(?:br /|/?span(?: [^<>]*)?|/?a(?: [^<>]*)?|img [^<>]*)>"#)
let img = try NSRegularExpression(pattern:#"<img [^<>]*?\bsrc="([^"]+)""#)
let color = try NSRegularExpression(pattern: ##"<span style="color: ([^"]+)">"##)
let label = try NSRegularExpression(pattern: ##"<span style="color: ([^"]+)">([A-Za-z][A-Za-z0-9_ ]{0,31}):"##)
let asciiWords = try NSRegularExpression(pattern:"[A-Za-z0-9]+")
func matches(_ pattern: NSRegularExpression, _ s: String) -> [NSTextCheckingResult] {
    pattern.matches(in:s, range:NSRange(s.startIndex...,in:s))
}
func reading(_ s: String) -> String {
    let t = s.replacingOccurrences(of:"<br />", with:"\n")
    var u = tags.stringByReplacingMatches(in:t,range:NSRange(t.startIndex...,in:t),withTemplate:"")
    for (entity, literal) in [("&lt;","<"),("&gt;",">"),("&quot;","\""),("&amp;","&")] {
        u = u.replacingOccurrences(of:entity,with:literal)
    }
    return u
}
func write(_ name: String, _ text: String) throws {
    try Data(text.utf8).write(to:output.appendingPathComponent(name))
}
struct Outline {
    var docs=0, bytes=0, scalars=0, nonASCII=0, controls=0, nfc=0, clusters=0
    var nfkc=0, nonAsciiBytes=0, scalarGroups=[String:Int](), distribution=[String:Int]()
    var pages=Set<String>(), points=[UInt32:Int](), seen=[UInt32:Set<String>]()
    mutating func count(_ text: String, _ page: String) {
        docs += 1
        bytes += text.utf8.count
        clusters += text.count
        if !text.utf8.elementsEqual(text.precomposedStringWithCanonicalMapping.utf8) { nfc += 1 }
        if !text.utf8.elementsEqual(text.precomposedStringWithCompatibilityMapping.utf8) { nfkc += 1 }
        for u in text.unicodeScalars {
            scalars += 1
            if (32...126).contains(u.value) || u.value==10 || u.value==13 || u.value==9 { continue }
            if u.value>=128 {
                nonASCII += 1
                nonAsciiBytes += u.utf8.count
                pages.insert(page)
                distribution[page,default:0] += 1
                let group:String
                switch u.value {
                case 0x80...0xff: group="Latin-1 Supplement"
                case 0x100...0x17f: group="Latin Extended-A"
                case 0x370...0x3ff: group="Greek and Coptic"
                case 0x2000...0x206f: group="General Punctuation"
                case 0x3000...0x303f: group="CJK Symbols and Punctuation"
                case 0x3040...0x309f: group="Hiragana"
                case 0x30a0...0x30ff: group="Katakana"
                case 0x4e00...0x9fff: group="CJK Unified Ideographs"
                case 0xff00...0xffef: group="Halfwidth and Fullwidth Forms"
                default: group="Other"
                }
                scalarGroups[group,default:0] += 1
            }
            if u.properties.generalCategory == .control { controls += 1 }
            points[u.value,default:0] += 1
            seen[u.value,default:[]].insert(page)
        }
    }
}
var texts=[String:Data](), indexes=[String:String](), summaries=[String:Outline]()
func append(_ view:String,_ page:String,_ slot:String,_ value:String) {
    // One NUL separator per complete field. The source contains no U+0000.
    if value.utf8.contains(0) { fatalError("Embedded NUL in \(page) \(slot)") }
    texts[view,default:Data()].append(contentsOf:value.utf8)
    texts[view]!.append(0)
    indexes[view,default:""] += "\(page)\t\(slot)\t\(value.utf8.count)\n"
    summaries[view,default:Outline()].count(value,page)
}
var paths = [String:[Int]]()
func refer(_ uri:String,_ kind:Int) {
    var path = uri
    for prefix in ["http://www.mspaintadventures.com/", "http://mspaintadventures.com/", "assets://","/"] {
        if path.hasPrefix(prefix) { path.removeFirst(prefix.count); break }
    }
    // resources.js first resolves MSPA URLs and then strips /Sfiles.
    path = path.replacingOccurrences(of:"/Sfiles/",with:"/")
    if path.contains("..") || path.hasPrefix("/") || path.contains("://") { fatalError("Unexpected asset reference") }
    paths[path,default:[0,0,0]][kind] += 1
}
var tagCounts=[String:Int](), templates=Set<String>(), colors=[String:Int]()
// A spelling inventory, with no proposed substitution (a digit is always
// literal). Only count alphanumeric ASCII runs. An internal digit run such
// as the 4 in "w4ve" divides two letter stretches in the marked alphabet.
struct Spellings {
    var all=0, mixed=0, bridges=0, digitOnly=0, allcaps=0, mixedCase=0
    var digits=Array(repeating:0,count:10), edges=0, letters=0, mixedBytes=0
    mutating func count(_ text: String) {
        for match in matches(asciiWords,text) {
            let word=text[Range(match.range,in:text)!].utf8
            all += 1
            var upper=0, lower=0, groups=0, d=0, before=false
            for b in word {
                if b<=57 { d += 1; before=false }
                else {
                    if !before { groups += 1 }
                    before=true
                    if b<=90 { upper += 1 } else { lower += 1 }
                }
            }
            if groups==0 { digitOnly += 1; continue }
            if d==0 {
                if upper>=4 && lower==0 { allcaps += 1 }
                if upper>0 && lower>0 && (upper>1 || word.first!>90) {mixedCase += 1}
                continue
            }
            mixed += 1
            mixedBytes += word.count
            letters += groups
            if groups>1 { bridges += 1 }
            edges += groups-1
            for b in word where b<=57 { digits[Int(b)-48] += 1 }
        }
    }
    mutating func add(_ x:Spellings) {
        all += x.all; digitOnly += x.digitOnly; allcaps += x.allcaps; mixedCase += x.mixedCase
        mixed += x.mixed; mixedBytes += x.mixedBytes; bridges += x.bridges; letters += x.letters; edges += x.edges
        for i in 0...9 { digits[i] += x.digits[i] }
    }
    var row:String {
        ([all,digitOnly,allcaps,mixedCase,mixed,mixedBytes,bridges,letters,edges]+digits)
          .map(String.init).joined(separator:"\t")
    }
}
var totalWords=Spellings(), inDialogue=[String:Spellings]()
var earlyDigits=[String:[Int]](), laterDigits=[String:[Int]]()
var previous="", previousByColor=[String:String]()
var matchPrevious=0, matchPreviousColor=0, switched=0, switchedMatched=0
var lastColor=""
var previousOnChange=0, sameFieldKnown=0, sameFieldMatch=0, sameFieldPrevious=0
var unknownColor=0
var entities=[String:Int]()
let entity=try NSRegularExpression(pattern:#"&(#[0-9]{1,6}|#x[0-9a-fA-F]{1,6}|[a-zA-Z]{2,10});"#)
var cues = [String:[String:Int]](), late = [String:[String:Int]]()
for id in pages {
    guard let page=story[id],let raw=properties[id],page["pageId"] as? String == id else {
        fatalError("Missing page \(id)")
    }
    append("record",id,"property",String(decoding:source[raw],as:UTF8.self))
    for path in page["media"] as! [String] { refer(path,0) }
    if let banner=page["scratchBanner"] as? String { refer("storyfiles/hs2/scratch/"+banner,2) }
    for key in ["title","content","scratchTooltip"] {
        guard let s=page[key] as? String else { continue }
        append("markup",id,key,s)
        for e in matches(entity,s) { entities[String(s[Range(e.range,in:s)!]),default:0] += 1 }
        let visible=reading(s)
        append("reading",id,key,visible)
        totalWords.count(visible)
        for m in matches(img,s) { refer(String(s[Range(m.range(at:1),in:s)!]),1) }
        for m in matches(tags,s) {
            let tag=String(s[Range(m.range,in:s)!])
            templates.insert(tag)
            let name=String(tag.dropFirst().prefix(while:{$0 != " " && $0 != ">"}))
            tagCounts[name,default:0] += 1
        }
        var local=[String:String](), localLast=""
        for m in matches(label,s) {
            let c=String(s[Range(m.range(at:1),in:s)!])
            let l=String(s[Range(m.range(at:2),in:s)!])
            // Restrict to the literal segment right after this label. Stop
            // at the next tag, including a nested span or line break.
            let start=Range(m.range,in:s)!.upperBound
            let segment=String(s[start...].prefix(while:{$0 != "<"}))
            var run=Spellings()
            run.count(reading(segment))
            inDialogue[c,default:Spellings()].add(run)
            let early=(Int(id) ?? 10031) < 8400
            let prior=(early ? earlyDigits[c] : laterDigits[c]) ?? Array(repeating:0,count:10)
            let observed=(0...9).map { prior[$0]+run.digits[$0] }
            if early {
                earlyDigits[c]=observed
                cues[c,default:[:]][l,default:0] += 1
            } else {
                laterDigits[c]=observed
                late[c,default:[:]][l,default:0] += 1
                if l == previous { matchPrevious += 1 }
                if previousByColor[c] == l { matchPreviousColor += 1 }
                if previousByColor[c] == nil { unknownColor += 1 }
                if local[c] != nil {
                    sameFieldKnown += 1
                    if local[c] == l { sameFieldMatch += 1 }
                    if localLast == l { sameFieldPrevious += 1 }
                }
                if c != lastColor {
                    switched += 1
                    if l == previous { previousOnChange += 1 }
                    if previousByColor[c] == l { switchedMatched += 1 }
                }
            }
            local[c]=l
            localLast=l
            previous=l
            previousByColor[c]=l
            lastColor=c
        }
        for m in matches(color,s) { colors[String(s[Range(m.range(at:1),in:s)!]),default:0] += 1 }
    }
}
// The Collection indexes Damara's optional /decode dialogue separately.
for (i,s) in (mspa["damara"] as! [String]).enumerated() { append("damara","decode\(i)","content",s) }
// Enumerate every file in hs2, including the game scripts and the HQ versions.
// Keep assets referenced from outside that tree, e.g. inline images in scraps2.
let tree = root.appendingPathComponent("storyfiles/hs2")
let keys:Set<URLResourceKey>=[.isRegularFileKey,.isSymbolicLinkKey]
for case let file as URL in files.enumerator(at:tree,includingPropertiesForKeys:Array(keys),options:[.skipsHiddenFiles])! {
    let props = try file.resourceValues(forKeys:keys)
    if props.isRegularFile == true && props.isSymbolicLink != true {
        let relative = "storyfiles/hs2/"+file.path.dropFirst(tree.path.count+1)
        if paths[relative] == nil { paths[relative]=[0,0,0] }
    }
}
let scripts=paths.keys.sorted().filter { p in
    let file=URL(fileURLWithPath:p)
    return ["xml","html","js","txt"].contains(file.pathExtension.lowercased()) ||
        ["text","text2"].contains(file.lastPathComponent)
}
for key in scripts {
    let raw = try Data(contentsOf:root.appendingPathComponent(key))
    if let text=String(data:raw,encoding:.utf8) { append("game",key,"file",text) }
    else { print("Non UTF-8, counted as bytes in assets",key) }
}
func mode(_ histogram:[String:Int]) -> String {
    histogram.keys.sorted().max { histogram[$0]! < histogram[$1]! } ?? ""
}
var marginal=[String:Int]()
for histogram in cues.values {
    for (key,n) in histogram { marginal[key,default:0] += n }
}
let mostFrequent=mode(marginal)
var nLate=0, correct=0, unconditional=0, known=0
for (c,histogram) in late {
    let n=histogram.values.reduce(0,+)
    nLate += n
    if cues[c] != nil { known += n }
    let prediction=cues[c].map(mode) ?? mostFrequent
    correct += histogram[prediction] ?? 0
    unconditional += histogram[mostFrequent] ?? 0
}
try write("cue.tsv","before_8400\tlater\tlater_known_color\tcorrect_global\tcorrect_per_color\tprevious_label\tprevious_same_color\tcolor_changed\tcorrect_same_color_after_change\tcorrect_previous_after_change\tseen_in_field\tcorrect_same_color_in_field\tcorrect_previous_in_field\tnew_color\n" +
    "\(marginal.values.reduce(0,+))\t\(nLate)\t\(known)\t\(unconditional)\t\(correct)\t\(matchPrevious)\t\(matchPreviousColor)\t\(switched)\t\(switchedMatched)\t\(previousOnChange)\t\(sameFieldKnown)\t\(sameFieldMatch)\t\(sameFieldPrevious)\t\(unknownColor)\n")
try write("entities.tsv","entity\tcount\n"+entities.keys.sorted().map{"\($0)\t\(entities[$0]!)\n"}.joined())
var groups="view\tblock\tcount\n", locations="view\tpage\tnon_ascii\n"
var points="view\tcodepoint\tname\tcount\tpages\n"
var summary="view\tfields\tbytes\tscalars\tgraphemes\tnon_ascii\tpages_non_ascii\tother_controls\tfields_changed_by_nfc\tfields_changed_by_nfkc\tnon_ascii_bytes\tnon_ascii_types\n"
for k in texts.keys.sorted() {
    let q=summaries[k]!
    try texts[k]!.write(to:output.appendingPathComponent(k+".nul"))
    try write(k+".index",indexes[k]!)
    summary += "\(k)\t\(q.docs)\t\(q.bytes)\t\(q.scalars)\t\(q.clusters)\t\(q.nonASCII)\t\(q.pages.count)\t\(q.controls)\t\(q.nfc)\t\(q.nfkc)\t\(q.nonAsciiBytes)\t\(q.points.keys.filter{$0>=128}.count)\n"
    for p in q.scalarGroups.keys.sorted() { groups += "\(k)\t\(p)\t\(q.scalarGroups[p]!)\n" }
    for p in q.distribution.keys.sorted() { locations += "\(k)\t\(p)\t\(q.distribution[p]!)\n" }
    for code in q.points.keys.sorted() {
        let u=Unicode.Scalar(code)!
        let name=u.properties.name ?? (code==7 ? "BELL" : (code==17 ? "DEVICE CONTROL ONE" : "CONTROL"))
        points += "\(k)\t\(String(format:"U+%04X",code))\t\(name)\t\(q.points[code]!)\t\(q.seen[code]!.sorted().joined(separator:","))\n"
    }
}
try write("unicode.tsv",points)
try write("unicode-blocks.tsv",groups)
try write("unicode-locations.tsv",locations)
try write("views.tsv",summary)
tagCounts["distinct_tag_spellings"]=templates.count
var spell="scope\talnum_runs\tonly_digits\tall_caps_4plus\tmixed_case_ex_title\tletters_and_digits\tmixed_bytes\twith_internal_digits\tletter_groups_in_mixed\textra_groups"
for d in 0...9 { spell += "\tdigit_\(d)" }
spell += "\nreading\t\(totalWords.row)\n"
for c in inDialogue.keys.sorted() { spell += "\(c)\t\(inDialogue[c]!.row)\n" }
try write("spellings.tsv",spell)
// Conditional spelling of a digit, given membership in an alphanumeric
// run. Membership is a retrospective selection, not an online prediction.
// A symmetric Dirichlet half-count gives both frozen tables full support.
var digitRows="color\tdigit\tearlier\tlater\n"
var earlyAll=[Int](repeating:0,count:10), pooledAll=earlyAll
let noObservations=earlyAll
for c in inDialogue.keys.sorted() {
    for d in 0...9 {
        let n=earlyDigits[c]?[d] ?? 0, m=laterDigits[c]?[d] ?? 0
        earlyAll[d] += n
        pooledAll[d] += n+m
        digitRows += "\(c)\t\(d)\t\(n)\t\(m)\n"
    }
}
try write("digits.tsv",digitRows)
func countBits(_ counts:[Int],_ d:Int) -> Double {
    -log2((Double(counts[d])+0.5)/(Double(counts.reduce(0,+))+5.0))
}
let total=Double(pooledAll.reduce(0,+))
var empirical=0.0, globalBits=0.0, localBits=0.0, laterCount=0
for c in inDialogue.keys.sorted() {
    let all=inDialogue[c]!.digits, train=earlyDigits[c] ?? noObservations
    let group=Double(all.reduce(0,+))
    for d in 0...9 {
        let n=Double(all[d]), m=laterDigits[c]?[d] ?? 0
        if n>0 { empirical += (n/total)*log2(n*total/(group*Double(pooledAll[d]))) }
        globalBits += Double(m)*countBits(earlyAll,d)
        localBits += Double(m)*countBits(train,d)
        laterCount += m
    }
}
let divisor=Double(laterCount)
try write("digit-cost.tsv","earlier\tlater\tpooled_plugin_mi\tfrozen_bits_global\tfrozen_bits_per_color\tgain_bits_per_digit\n" +
    "\(earlyAll.reduce(0,+))\t\(laterCount)\t\(empirical)\t\(globalBits/divisor)\t\(localBits/divisor)\t\((globalBits-localBits)/divisor)\n")
tagCounts["reading_ascii_alnum_runs"]=totalWords.all
tagCounts["reading_ascii_letter_and_digit_runs"]=totalWords.mixed
tagCounts["numbered_pages"]=numbered.count
tagCounts["secret_pages"]=secrets.count
try write("markup.tsv","kind\tcount\n"+tagCounts.keys.sorted().map{"\($0)\t\(tagCounts[$0]!)\n"}.joined())
try write("colors.tsv","spelling\tcount\n"+colors.keys.sorted().map{"\($0)\t\(colors[$0]!)\n"}.joined())
try write("assets.tsv",paths.keys.sorted().map { k in
    let a=paths[k]!
    return "\(k)\t\(a[0])\t\(a[1])\t\(a[2])\n"
}.joined())
print(summary)
