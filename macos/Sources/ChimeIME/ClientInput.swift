import AppKit
import Carbon
import InputMethodKit

/// Snapshot before crossing the IMK/main-actor boundary. AppKit raises an ObjC
/// exception (not a Swift error) when a property is read on the wrong event type.
struct ChimeKeyInput {
    let type: NSEvent.EventType
    let keyCode: UInt16
    let flags: NSEvent.ModifierFlags
    let timestamp: TimeInterval
    let ascii: UInt8
    let charactersIgnoringModifiers: String?
    let isControlPeriod: Bool

    /// `Command`-modified keydowns (e.g., `Cmd+W`, `Cmd+Q`, `Cmd+C`) always belong to the host
    /// app and must bypass surrounding-text IPC and IME key decoding.
    var isCommandShortcut: Bool {
        type == .keyDown && flags.contains(.command)
    }

    /// Only plain typing (no Command/Control/Option shortcut modifiers) needs surrounding-text IPC.
    var shouldReadSurroundingContext: Bool {
        type == .keyDown && flags.isDisjoint(with: [.command, .control, .option])
    }

    /// Resolves a printable/control ASCII byte for a key-down event, falling back to
    /// `charactersIgnoringModifiers` and finally US-QWERTY virtual key codes for A–Z when a
    /// sandboxed host (e.g. Apple Notes on macOS 15 or legacy apps) fails `overrideKeyboard`
    /// and delivers empty or non-ASCII `characters`.
    static func resolveAsciiByte(
        characters: String?,
        charactersIgnoringModifiers: String?,
        keyCode: UInt16,
        flags: NSEvent.ModifierFlags
    ) -> UInt8 {
        if let scalar = characters?.unicodeScalars.first, scalar.isASCII {
            return UInt8(scalar.value)
        }
        let noShortcutMods = flags.isDisjoint(with: [.command, .control, .option])
        guard noShortcutMods else {
            return 0
        }
        let uppercase = flags.contains(.shift) || flags.contains(.capsLock)
        if let scalar = charactersIgnoringModifiers?.unicodeScalars.first, scalar.isASCII {
            let byte = UInt8(scalar.value)
            if byte >= 0x61 && byte <= 0x7A && uppercase {
                return byte - 32
            }
            if byte >= 0x41 && byte <= 0x5A && !uppercase {
                return byte + 32
            }
            return byte
        }
        if let baseLower = Self.qwertyLetterAscii(for: keyCode) {
            return uppercase ? (baseLower - 32) : baseLower
        }
        return 0
    }

    private static func qwertyLetterAscii(for keyCode: UInt16) -> UInt8? {
        switch keyCode {
        case 0x00: return UInt8(ascii: "a")
        case 0x0B: return UInt8(ascii: "b")
        case 0x08: return UInt8(ascii: "c")
        case 0x02: return UInt8(ascii: "d")
        case 0x0E: return UInt8(ascii: "e")
        case 0x03: return UInt8(ascii: "f")
        case 0x05: return UInt8(ascii: "g")
        case 0x04: return UInt8(ascii: "h")
        case 0x22: return UInt8(ascii: "i")
        case 0x26: return UInt8(ascii: "j")
        case 0x28: return UInt8(ascii: "k")
        case 0x25: return UInt8(ascii: "l")
        case 0x2E: return UInt8(ascii: "m")
        case 0x2D: return UInt8(ascii: "n")
        case 0x1F: return UInt8(ascii: "o")
        case 0x23: return UInt8(ascii: "p")
        case 0x0C: return UInt8(ascii: "q")
        case 0x0F: return UInt8(ascii: "r")
        case 0x01: return UInt8(ascii: "s")
        case 0x11: return UInt8(ascii: "t")
        case 0x20: return UInt8(ascii: "u")
        case 0x09: return UInt8(ascii: "v")
        case 0x0D: return UInt8(ascii: "w")
        case 0x07: return UInt8(ascii: "x")
        case 0x10: return UInt8(ascii: "y")
        case 0x06: return UInt8(ascii: "z")
        default: return nil
        }
    }

    init?(_ event: NSEvent) {
        let type = event.type
        guard type == .keyDown || type == .flagsChanged else { return nil }
        self.type = type
        keyCode = event.keyCode
        flags = event.modifierFlags
        timestamp = event.timestamp
        if type == .keyDown {
            let charsIgnoring = event.charactersIgnoringModifiers
            charactersIgnoringModifiers = charsIgnoring
            ascii = Self.resolveAsciiByte(
                characters: event.characters,
                charactersIgnoringModifiers: charsIgnoring,
                keyCode: keyCode,
                flags: flags
            )
            isControlPeriod = flags.contains(.control) && flags.isDisjoint(with: [.command, .option])
                && (keyCode == 0x2F || charsIgnoring == ".")
        } else {
            ascii = 0
            charactersIgnoringModifiers = nil
            isControlPeriod = false
        }
    }
}

/// `insertText` ends the old composition. Sending an additional empty mark is
/// a cancellation in Chromium, not an acknowledgement of the commit.
enum ClientMarkUpdate: Equatable {
    case none, clear, set(String)

    /// Builds a standard TSM-attributed marked string for non-empty preedit so TextKit 2
    /// (Apple Notes on macOS 15+) and legacy AppKit/WebView editors (e.g. Doit) render inline
    /// composition cleanly without selection or rendering desyncs.
    static func buildMarkedPayload(
        for preedit: String,
        styleAttributes: [AnyHashable: Any]? = nil
    ) -> Any {
        guard !preedit.isEmpty else {
            return ""
        }
        var attrs: [NSAttributedString.Key: Any] = [:]
        if let styleAttributes {
            for (k, v) in styleAttributes {
                if let key = k as? NSAttributedString.Key {
                    attrs[key] = v
                } else if let strKey = k as? String {
                    attrs[NSAttributedString.Key(strKey)] = v
                }
            }
        }
        if attrs[.underlineStyle] == nil {
            attrs[.underlineStyle] = NSUnderlineStyle.single.rawValue
        }
        if attrs[.markedClauseSegment] == nil {
            attrs[.markedClauseSegment] = 0
        }
        return NSAttributedString(string: preedit, attributes: attrs)
    }

    func apply(to client: IMKTextInput, controller: IMKInputController? = nil) {
        let text: String
        switch self {
        case .none: return
        case .clear: text = ""
        case .set(let preedit): text = preedit
        }
        let utf16Len = text.utf16.count
        let payload: Any
        if utf16Len > 0 {
            let styleAttrs = controller?.mark(
                forStyle: Int(kTSMHiliteSelectedRawText),
                at: NSRange(location: 0, length: utf16Len)
            )
            payload = Self.buildMarkedPayload(for: text, styleAttributes: styleAttrs)
        } else {
            payload = ""
        }
        ChimeSafeIMK.safeSetMarkedText(
            payload,
            selectionRange: NSRange(location: utf16Len, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0),
            into: client
        )
    }

    init(previouslyMarked: Bool, committed: String, preedit: String) {
        if !preedit.isEmpty { self = .set(preedit) }
        else if previouslyMarked && committed.isEmpty { self = .clear }
        else { self = .none }
    }
}
