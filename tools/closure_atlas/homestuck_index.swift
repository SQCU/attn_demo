// Asset Pack v2, Unofficial Homestuck Collection 2.5.7. Never run a movie,
// evaluate markup, or follow a remote URL. Text and files remain on the worker.
import Foundation

typealias Object = [String: Any]
let args = CommandLine.arguments
let root = URL(fileURLWithPath: args[1], isDirectory: true)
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
    var pages=Set<String>(), points=[UInt32:Int](), seen=[UInt32:Set<String>]()
    mutating func count(_ text: String, _ page: String) {
        docs += 1
        bytes += text.utf8.count
        clusters += text.count
        if !text.utf8.elementsEqual(text.precomposedStringWithCanonicalMapping.utf8) { nfc += 1 }
        for u in text.unicodeScalars {
            scalars += 1
            if (32...126).contains(u.value) || u.value==10 || u.value==13 || u.value==9 { continue }
            if u.value>=128 { nonASCII += 1; pages.insert(page) }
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
var markupWords=0, mixed=0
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
        let visible=reading(s)
        append("reading",id,key,visible)
        for match in matches(asciiWords,visible) {
            let word=visible[Range(match.range,in:visible)!].utf8
            markupWords += 1
            if word.contains(where:{$0<=57}) && word.contains(where:{$0>57}) { mixed += 1 }
        }
        for m in matches(img,s) { refer(String(s[Range(m.range(at:1),in:s)!]),1) }
        for m in matches(tags,s) {
            let tag=String(s[Range(m.range,in:s)!])
            templates.insert(tag)
            let name=String(tag.dropFirst().prefix(while:{$0 != " " && $0 != ">"}))
            tagCounts[name,default:0] += 1
        }
        for m in matches(label,s) {
            let c=String(s[Range(m.range(at:1),in:s)!])
            let l=String(s[Range(m.range(at:2),in:s)!])
            if (Int(id) ?? 10031) < 8400 { cues[c,default:[:]][l,default:0] += 1 }
            else { late[c,default:[:]][l,default:0] += 1 }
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
try write("cue.tsv","before_8400\tlater\tlater_known_color\tcorrect_global\tcorrect_per_color\n" +
    "\(marginal.values.reduce(0,+))\t\(nLate)\t\(known)\t\(unconditional)\t\(correct)\n")
var points="view\tcodepoint\tname\tcount\tpages\n"
var summary="view\tfields\tbytes\tscalars\tgraphemes\tnon_ascii\tpages_non_ascii\tother_controls\tfields_changed_by_nfc\n"
for k in texts.keys.sorted() {
    let q=summaries[k]!
    try texts[k]!.write(to:output.appendingPathComponent(k+".nul"))
    try write(k+".index",indexes[k]!)
    summary += "\(k)\t\(q.docs)\t\(q.bytes)\t\(q.scalars)\t\(q.clusters)\t\(q.nonASCII)\t\(q.pages.count)\t\(q.controls)\t\(q.nfc)\n"
    for code in q.points.keys.sorted() {
        let u=Unicode.Scalar(code)!
        let name=u.properties.name ?? (code==7 ? "BELL" : (code==17 ? "DEVICE CONTROL ONE" : "CONTROL"))
        points += "\(k)\t\(String(format:"U+%04X",code))\t\(name)\t\(q.points[code]!)\t\(q.seen[code]!.sorted().joined(separator:","))\n"
    }
}
try write("unicode.tsv",points)
try write("views.tsv",summary)
tagCounts["distinct_tag_spellings"]=templates.count
tagCounts["reading_ascii_alnum_runs"]=markupWords
tagCounts["reading_ascii_letter_and_digit_runs"]=mixed
tagCounts["numbered_pages"]=numbered.count
tagCounts["secret_pages"]=secrets.count
try write("markup.tsv","kind\tcount\n"+tagCounts.keys.sorted().map{"\($0)\t\(tagCounts[$0]!)\n"}.joined())
try write("colors.tsv","spelling\tcount\n"+colors.keys.sorted().map{"\($0)\t\(colors[$0]!)\n"}.joined())
try write("assets.tsv",paths.keys.sorted().map { k in
    let a=paths[k]!
    return "\(k)\t\(a[0])\t\(a[1])\t\(a[2])\n"
}.joined())
print(summary)
