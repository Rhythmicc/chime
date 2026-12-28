import AppKit
import Carbon
import CChimeFFI
import InputMethodKit
import XCTest
@testable import ChimeIME

final class InputControllerTests: XCTestCase {
    @MainActor
    func testShiftFlagsChangedDoesNotReadCharacters() throws {
        let client = StubTextInput()
        // A real IMK proxy is only required when the framework creates the controller.
        let controller = try XCTUnwrap(ChimeInputController(server: nil, delegate: nil, client: nil))
        let event = try XCTUnwrap(NSEvent.keyEvent(
            with: .flagsChanged,
            location: .zero,
            modifierFlags: .shift,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "",
            charactersIgnoringModifiers: "",
            isARepeat: false,
            keyCode: 56
        ))

        var handled = false
        var exception: NSError?
        let completed = chime_objc_try({
            handled = controller.handle(event, client: client)
        }, &exception)

        XCTAssertTrue(completed, exception?.localizedDescription ?? "Input controller threw an exception")
        XCTAssertFalse(handled)
        if completed {
            ChimeEngineBridge.shared.deactivate(controllerKey: ObjectIdentifier(controller))
        }
    }

    @MainActor
    func testChromeVoiceHotkeyFlagsChangedPerformsZeroSynchronousReentrantClientIPC() throws {
        let client = StubTextInput(bundleId: "com.google.Chrome")
        let controller = try XCTUnwrap(ChimeInputController(server: nil, delegate: nil, client: nil))
        let key = ObjectIdentifier(controller)
        ChimeEngineBridge.shared.activate(
            controllerKey: key,
            appBundleId: "com.google.Chrome",
            client: client
        )
        defer {
            ChimeEngineBridge.shared.deactivate(controllerKey: key)
        }

        let fnEvent = try XCTUnwrap(NSEvent.keyEvent(
            with: .flagsChanged,
            location: .zero,
            modifierFlags: .function,
            timestamp: 0,
            windowNumber: 0,
            context: nil,
            characters: "",
            charactersIgnoringModifiers: "",
            isARepeat: false,
            keyCode: 0x3F
        ))

        let handled = controller.handle(fnEvent, client: client)
        XCTAssertFalse(handled)
        // Synchronous IMK `handle(_:client:)` MUST NEVER call back into Chrome's `selectedRange`,
        // `markedRange`, `length`, `setMarkedText`, or `insertText` on `.flagsChanged`.
        XCTAssertEqual(client.selectedRangeCalls, 0)
        XCTAssertEqual(client.markedRangeCalls, 0)
        XCTAssertEqual(client.lengthCalls, 0)
        XCTAssertEqual(client.setMarkedTextCalls, 0)
        XCTAssertEqual(client.insertTextCalls, 0)
    }

    @MainActor
    func testDeactivateServerNeverMutatesClientSynchronously() throws {
        let client = StubTextInput(bundleId: "com.google.Chrome")
        let controller = try XCTUnwrap(ChimeInputController(server: nil, delegate: nil, client: nil))
        let key = ObjectIdentifier(controller)
        ChimeEngineBridge.shared.activate(
            controllerKey: key,
            appBundleId: "com.google.Chrome",
            client: client
        )

        ChimeEngineBridge.shared.deactivate(controllerKey: key)
        XCTAssertEqual(client.insertTextCalls, 0)
        XCTAssertEqual(client.setMarkedTextCalls, 0)
        XCTAssertEqual(client.selectedRangeCalls, 0)
    }
}

private final class StubTextInput: NSObject, IMKTextInput {
    let customBundleId: String
    var insertTextCalls = 0
    var setMarkedTextCalls = 0
    var selectedRangeCalls = 0
    var markedRangeCalls = 0
    var lengthCalls = 0

    init(bundleId: String = "app.tyrchen.chime.tests") {
        self.customBundleId = bundleId
    }

    func insertText(_ string: Any?, replacementRange: NSRange) {
        insertTextCalls += 1
    }
    func setMarkedText(_ string: Any?, selectionRange: NSRange, replacementRange: NSRange) {
        setMarkedTextCalls += 1
    }
    func selectedRange() -> NSRange {
        selectedRangeCalls += 1
        return NSRange(location: 0, length: 0)
    }
    func markedRange() -> NSRange {
        markedRangeCalls += 1
        return NSRange(location: NSNotFound, length: 0)
    }
    func attributedSubstring(from range: NSRange) -> NSAttributedString? { nil }
    func length() -> Int {
        lengthCalls += 1
        return 0
    }
    func characterIndex(
        for point: NSPoint,
        tracking mappingMode: IMKLocationToOffsetMappingMode,
        inMarkedRange: UnsafeMutablePointer<ObjCBool>?
    ) -> Int { 0 }
    func attributes(
        forCharacterIndex index: Int,
        lineHeightRectangle lineRect: UnsafeMutablePointer<NSRect>?
    ) -> [AnyHashable: Any]? { nil }
    func validAttributesForMarkedText() -> [Any]? { [] }
    func overrideKeyboard(withKeyboardNamed keyboardUniqueName: String?) {}
    func selectMode(_ modeIdentifier: String?) {}
    func supportsUnicode() -> Bool { true }
    func bundleIdentifier() -> String? { customBundleId }
    func windowLevel() -> CGWindowLevel { 0 }
    func supportsProperty(_ property: TSMDocumentPropertyTag) -> Bool { false }
    func uniqueClientIdentifierString() -> String? { "ChimeTests" }
    func string(from range: NSRange, actualRange: NSRangePointer?) -> String? { nil }
    func firstRect(forCharacterRange range: NSRange, actualRange: NSRangePointer?) -> NSRect { .zero }
}
