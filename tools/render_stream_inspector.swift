import Cocoa
import WebKit

// Publish a still from the same offline inspector that is delivered to readers.
// The WebKit view stays off screen and uses an ephemeral data store.
@MainActor
final class Poster: NSObject, WKNavigationDelegate {
    let source: URL
    let target: URL
    let view: WKWebView
    let action: String
    init(_ args: [String]) throws {
        source = URL(fileURLWithPath:args[1])
        target = URL(fileURLWithPath:args[2])
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        let w = Int(args[3])!
        let h = Int(args[4])!
        view = WKWebView(frame:NSRect(x:0,y:0,width:w,height:h),configuration:config)
        if args.count>6, let cut = Int(args[6]) {
            let section = String(decoding:try JSONEncoder().encode(args[5]),as:UTF8.self)
            action = "choose(\(section));setCut(\(cut));"
        } else {
            action = ""
        }
        super.init()
        view.navigationDelegate = self
        view.loadFileURL(source,allowingReadAccessTo:source.deletingLastPathComponent())
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        view.evaluateJavaScript(action+"document.body.innerText") { result, error in
            if let error { print(error); exit(1) }
            print(result ?? "")
            let snapshot = WKSnapshotConfiguration()
            snapshot.afterScreenUpdates = true
            self.view.takeSnapshot(with:snapshot) { result, error in
                if let error { print(error); exit(1) }
                let image = NSBitmapImageRep(data:result!.tiffRepresentation!)!
                do {
                    try image.representation(using:.png,properties:[:])!.write(to:self.target,options:.atomic)
                    exit(0)
                } catch { print(error); exit(1) }
            }
        }
    }
}

try MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.prohibited)
    let poster = try Poster(CommandLine.arguments)
    withExtendedLifetime(poster) { app.run() }
}
