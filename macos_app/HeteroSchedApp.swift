import Cocoa
import WebKit

class WindowDragHandler: NSObject, WKScriptMessageHandler {
    weak var targetWindow: NSWindow?

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        if message.name == "windowDrag", let win = targetWindow, let event = NSApp.currentEvent {
            win.performDrag(with: event)
        }
    }
}

class AppDelegate: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate {
    var window: NSWindow!
    var webView: WKWebView!
    var dragHandler: WindowDragHandler!
    var backendProcess: Process?
    var portFilePath: String = ""

    func resolveProjectRoot() -> URL {
        // HeteroSched.app lives directly inside the project root folder
        let bundleURL = Bundle.main.bundleURL
        return bundleURL.deletingLastPathComponent()
    }

    func resolvePythonExecutable(projectRoot: URL) -> String {
        let envPy = ProcessInfo.processInfo.environment["SCHEDULER_PYTHON"] ?? ""
        let venvPy = projectRoot.appendingPathComponent(".venv/bin/python3").path
        let candidates = [
            envPy,
            venvPy,
            "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3",
            "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3",
            "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
            "/usr/bin/python3"
        ]
        for path in candidates where !path.isEmpty {
            if FileManager.default.isExecutableFile(atPath: path) {
                return path
            }
        }
        return "/usr/bin/python3"
    }

    func setupMainMenu() {
        let mainMenu = NSMenu()

        // App Menu
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "About HeteroSched", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(withTitle: "Quit HeteroSched", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenuItem.submenu = appMenu

        // Edit Menu (enables Cmd+C / Cmd+A inside C++ AST viewer & inputs)
        let editMenuItem = NSMenuItem()
        mainMenu.addItem(editMenuItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        editMenuItem.submenu = editMenu

        // Window Menu
        let winMenuItem = NSMenuItem()
        mainMenu.addItem(winMenuItem)
        let winMenu = NSMenu(title: "Window")
        winMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        winMenuItem.submenu = winMenu

        NSApp.mainMenu = mainMenu
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.appearance = NSAppearance(named: .darkAqua)
        setupMainMenu()

        let rect = NSRect(x: 0, y: 0, width: 1380, height: 850)
        let style: NSWindow.StyleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
        window = NSWindow(contentRect: rect, styleMask: style, backing: .buffered, defer: false)
        window.center()
        window.minSize = NSSize(width: 1040, height: 660)
        window.title = "HeteroSched"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(calibratedRed: 0.035, green: 0.035, blue: 0.043, alpha: 1.0)
        window.isReleasedWhenClosed = false

        let contentController = WKUserContentController()
        dragHandler = WindowDragHandler()
        dragHandler.targetWindow = window
        contentController.add(dragHandler, name: "windowDrag")

        let config = WKWebViewConfiguration()
        config.userContentController = contentController

        webView = WKWebView(frame: window.contentView!.bounds, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.uiDelegate = self
        webView.navigationDelegate = self
        webView.setValue(false, forKey: "drawsBackground")

        // Subtle dark boot screen while C++17 engine initializes (~250ms)
        let bootHTML = """
        <!DOCTYPE html><html><body style="background:#09090b;color:#71717a;font-family:-apple-system,monospace;display:flex;align-items:center;justify-content:center;height:100vh;margin:0;font-size:12px;">
        Initializing C++17 Heterogeneous Runtime Engine...
        </body></html>
        """
        webView.loadHTMLString(bootHTML, baseURL: nil)

        window.contentView?.addSubview(webView)
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        startBackendAndConnect()
    }

    func startBackendAndConnect() {
        let projectRoot = resolveProjectRoot()
        let pyExec = resolvePythonExecutable(projectRoot: projectRoot)
        let appScript = projectRoot.appendingPathComponent("app.py").path
        let pid = ProcessInfo.processInfo.processIdentifier
        portFilePath = "/tmp/heterosched_port_\(pid).txt"
        try? FileManager.default.removeItem(atPath: portFilePath)

        let proc = Process()
        proc.currentDirectoryURL = projectRoot
        proc.executableURL = URL(fileURLWithPath: pyExec)
        proc.arguments = [appScript, "--host", "127.0.0.1", "--port", "0", "--port_file", portFilePath]
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = FileHandle.nullDevice

        do {
            try proc.run()
            self.backendProcess = proc
        } catch {
            let errHTML = "<body style='background:#09090b;color:#ef4444;font-family:monospace;padding:40px'>Failed to launch Python runtime: \(error.localizedDescription)</body>"
            webView.loadHTMLString(errHTML, baseURL: nil)
            return
        }

        // Poll port file + /api/status on background queue
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }
            var boundPort: Int? = nil
            for _ in 0..<80 {
                if let txt = try? String(contentsOfFile: self.portFilePath, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
                   let p = Int(txt), p > 0 {
                    boundPort = p
                    break
                }
                Thread.sleep(forTimeInterval: 0.05)
            }

            guard let port = boundPort, let statusURL = URL(string: "http://127.0.0.1:\(port)/api/status") else {
                return
            }

            for _ in 0..<40 {
                if let (_, resp) = try? URLSession.shared.syncFetch(url: statusURL),
                   let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                    break
                }
                Thread.sleep(forTimeInterval: 0.05)
            }

            if let uiURL = URL(string: "http://127.0.0.1:\(port)/?native_macos=1") {
                DispatchQueue.main.async {
                    self.webView.load(URLRequest(url: uiURL))
                }
            }
        }
    }

    // Native macOS Finder file-open sheet for <input type="file">
    func webView(_ webView: WKWebView,
                 runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.beginSheetModal(for: window) { response in
            if response == .OK {
                completionHandler(panel.urls)
            } else {
                completionHandler(nil)
            }
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let proc = backendProcess, proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
        if !portFilePath.isEmpty {
            try? FileManager.default.removeItem(atPath: portFilePath)
        }
    }
}

extension URLSession {
    func syncFetch(url: URL) throws -> (Data, URLResponse) {
        var outData: Data?
        var outResp: URLResponse?
        var outErr: Error?
        let sem = DispatchSemaphore(value: 0)
        let task = self.dataTask(with: url) { d, r, e in
            outData = d
            outResp = r
            outErr = e
            sem.signal()
        }
        task.resume()
        sem.wait()
        if let err = outErr { throw err }
        return (outData ?? Data(), outResp!)
    }
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
