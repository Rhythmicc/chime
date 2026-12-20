import AppKit
import Carbon
import CChimeFFI
import Darwin
import InputMethodKit

enum ChimeInputSourceRegistrar {
    static let bundleId = "app.tyrchen.inputmethod.Chime"
    static let canonicalModeId = "app.tyrchen.inputmethod.Chime.Pinyin"

    private static func isSourceEnabled(_ source: TISInputSource) -> Bool {
        guard let ptr = TISGetInputSourceProperty(source, kTISPropertyInputSourceIsEnabled) else {
            return false
        }
        let flag = Unmanaged<CFBoolean>.fromOpaque(ptr).takeUnretainedValue()
        return CFBooleanGetValue(flag)
    }

    /// Registers `bundleURL` with TextInputSources and synchronizes parent/mode state cleanly.
    ///
    /// On macOS 15+, system anti-keylogger policy keeps a newly installed third-party IME's parent
    /// `TISTypeKeyboardInputMethodModeEnabled` disabled (`IsEnabled = false`) until the user clicks
    /// `Add` once in `System Settings -> Keyboard -> Input Sources -> +`. Crucially, if we enabled
    /// the child mode while the parent stayed disabled, macOS would leave the IME in a half-enabled
    /// zombie state (`parent=false, mode=true`). We explicitly heal/avoid that state so `Chime 拼音`
    /// always appears cleanly and immediately in `+ -> Chinese, Simplified` without logout.
    @discardableResult
    static func registerStep(bundleURL: URL, tryAutoEnable: Bool) -> Bool {
        let regStatus = TISRegisterInputSource(bundleURL as CFURL)
        if regStatus != noErr {
            NSLog("Chime: TISRegisterInputSource returned %d for %@", regStatus, bundleURL.path)
        }

        let parentFilter = [kTISPropertyInputSourceID as String: bundleId] as CFDictionary
        let modeFilter = [kTISPropertyInputSourceID as String: canonicalModeId] as CFDictionary

        guard let parents = TISCreateInputSourceList(parentFilter, true)?.takeRetainedValue() as? [TISInputSource],
              let parent = parents.first,
              let modes = TISCreateInputSourceList(modeFilter, true)?.takeRetainedValue() as? [TISInputSource],
              let mode = modes.first
        else {
            return false
        }

        var parentEnabled = isSourceEnabled(parent)
        let modeEnabled = isSourceEnabled(mode)
        if parentEnabled && modeEnabled {
            // Already enabled by the user: never re-call `TISEnableInputSource` (on macOS 15+,
            // even redundant calls trigger an intrusive "Allow Chime to enable Chime?" sheet!).
            return true
        }

        if !parentEnabled && tryAutoEnable {
            _ = TISEnableInputSource(parent)
            parentEnabled = isSourceEnabled(parent)
        }

        if parentEnabled {
            if !modeEnabled {
                _ = TISEnableInputSource(mode)
            }
            if tryAutoEnable {
                _ = TISSelectInputSource(mode)
            }
        } else if modeEnabled {
            // Heal half-enabled zombie state from any prior failed programmatic enablement so
            // System Settings -> Keyboard -> Input Sources -> + -> Simplified Chinese shows
            // Chime 拼音 cleanly (`enabled=0, grayOut=0, allow=1`) without requiring logout.
            _ = TISDisableInputSource(mode)
            NSLog("Chime: reset child mode while parent awaits user approval in System Settings")
        }

        DistributedNotificationCenter.default().postNotificationName(
            NSNotification.Name(kTISNotifyEnabledKeyboardInputSourcesChanged as String),
            object: nil,
            deliverImmediately: true
        )
        return true
    }

    static func isAlreadyRegisteredAndEnabled() -> Bool {
        let parentFilter = [kTISPropertyInputSourceID as String: bundleId] as CFDictionary
        let modeFilter = [kTISPropertyInputSourceID as String: canonicalModeId] as CFDictionary
        guard let parents = TISCreateInputSourceList(parentFilter, true)?.takeRetainedValue() as? [TISInputSource],
              let parent = parents.first,
              let modes = TISCreateInputSourceList(modeFilter, true)?.takeRetainedValue() as? [TISInputSource],
              let mode = modes.first
        else {
            return false
        }
        return isSourceEnabled(parent) && isSourceEnabled(mode)
    }

    /// Returns `true` only when BOTH parent and mode are enabled in TIS, the mode has a non-empty
    /// localized display name (not a blank blue "Installed Input Source" row), and its registered
    /// bundle icon resolves inside `bundleURL`.
    static func isHealthyRegisteredAndEnabled(bundleURL: URL) -> Bool {
        let parentFilter = [kTISPropertyInputSourceID as String: bundleId] as CFDictionary
        let modeFilter = [kTISPropertyInputSourceID as String: canonicalModeId] as CFDictionary
        guard let parents = TISCreateInputSourceList(parentFilter, true)?.takeRetainedValue() as? [TISInputSource],
              let parent = parents.first,
              let modes = TISCreateInputSourceList(modeFilter, true)?.takeRetainedValue() as? [TISInputSource],
              modes.count == 1,
              let mode = modes.first,
              isSourceEnabled(parent),
              isSourceEnabled(mode)
        else {
            return false
        }
        guard let namePtr = TISGetInputSourceProperty(mode, kTISPropertyLocalizedName) else {
            return false
        }
        let name = Unmanaged<CFString>.fromOpaque(namePtr).takeUnretainedValue() as String
        if name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return false
        }
        if let iconPtr = TISGetInputSourceProperty(mode, kTISPropertyIconImageURL) {
            let iconURL = Unmanaged<CFURL>.fromOpaque(iconPtr).takeUnretainedValue() as URL
            let expectedPrefix = bundleURL.standardizedFileURL.path + "/"
            if !iconURL.standardizedFileURL.path.hasPrefix(expectedPrefix) {
                return false
            }
        }
        return true
    }

    /// Pure policy helper: never kill `imklaunchagent` during a healthy upgrade (killing
    /// `imklaunchagent` severs every already-open app's `IMKClient_Modern` broker until that app
    /// restarts). Reserve destructive cache clearing + agent restart strictly for broken/blank
    /// legacy installations.
    static func shouldRunDestructiveSelfHeal(
        previousBuild: String?,
        currentBuild: String,
        isExistingInstall: Bool,
        isHealthy: Bool
    ) -> Bool {
        guard !currentBuild.isEmpty, previousBuild != currentBuild, isExistingInstall else {
            return false
        }
        return !isHealthy
    }

    /// Pure policy helper (`GitHub #111`): never invoke `TISRegisterInputSource` on routine daemon
    /// boots when TIS registration is already healthy — redundant registrations on macOS 15+ can
    /// desynchronize `com.apple.inputsources.plist` and `com.apple.HIToolbox.plist`.
    static func shouldReregisterOnDaemonLaunch(
        isAlreadyRegisteredAndEnabled: Bool,
        isHealthy: Bool
    ) -> Bool {
        isAlreadyRegisteredAndEnabled && !isHealthy
    }

    /// Pure ledger deduplication helper (`GitHub #111`): when macOS 15+'s canonical SIP-protected
    /// `com.apple.inputsources.plist` already owns `bundleId`, removes stale duplicate `bundleId`
    /// entries from legacy `com.apple.HIToolbox.plist` (`AppleEnabledInputSources`) so
    /// `TextInputMenuAgent` renders exactly one `Chime 拼音` entry.
    ///
    /// Returns `nil` when no cleanup is needed (e.g. macOS 14 where `com.apple.inputsources.plist`
    /// does not own Chime, or legacy ledger already has zero Chime entries).
    static func sanitizeLegacyHIToolboxEnabledSources(
        canonicalPlist: [String: Any]?,
        legacyEnabledSources: [[String: Any]]?,
        bundleId: String = ChimeInputSourceRegistrar.bundleId
    ) -> [[String: Any]]? {
        guard let canonical = canonicalPlist,
              let thirdParty = canonical["AppleEnabledThirdPartyInputSources"] as? [[String: Any]],
              thirdParty.contains(where: { ($0["Bundle ID"] as? String) == bundleId }),
              let legacy = legacyEnabledSources
        else {
            return nil
        }
        let filtered = legacy.filter { ($0["Bundle ID"] as? String) != bundleId }
        return filtered.count == legacy.count ? nil : filtered
    }

    /// Cleans stale duplicate Chime entries from legacy `com.apple.HIToolbox.plist` when macOS 15+
    /// `com.apple.inputsources.plist` already owns Chime. Never writes to SIP-protected
    /// `com.apple.inputsources.plist`. Returns `true` if a duplicate was removed.
    @discardableResult
    static func deduplicateLegacyHIToolboxLedgerIfCanonicalExists(
        preferencesDir: URL? = nil
    ) -> Bool {
        let prefsDir = preferencesDir ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Preferences", isDirectory: true)
        let canonicalURL = prefsDir.appendingPathComponent("com.apple.inputsources.plist")
        guard let canonicalData = try? Data(contentsOf: canonicalURL),
              let canonicalPlist = try? PropertyListSerialization.propertyList(
                  from: canonicalData,
                  options: [],
                  format: nil
              ) as? [String: Any]
        else {
            return false
        }

        let legacySources: [[String: Any]]? = if preferencesDir == nil {
            CFPreferencesCopyAppValue("AppleEnabledInputSources" as CFString, "com.apple.HIToolbox" as CFString) as? [[String: Any]]
        } else if let legacyData = try? Data(contentsOf: prefsDir.appendingPathComponent("com.apple.HIToolbox.plist")),
                  let legacyPlist = try? PropertyListSerialization.propertyList(
                      from: legacyData,
                      options: [],
                      format: nil
                  ) as? [String: Any]
        {
            legacyPlist["AppleEnabledInputSources"] as? [[String: Any]]
        } else {
            nil
        }

        guard let cleaned = sanitizeLegacyHIToolboxEnabledSources(
            canonicalPlist: canonicalPlist,
            legacyEnabledSources: legacySources
        ) else {
            return false
        }

        if preferencesDir == nil {
            CFPreferencesSetAppValue(
                "AppleEnabledInputSources" as CFString,
                cleaned as CFArray,
                "com.apple.HIToolbox" as CFString
            )
            CFPreferencesAppSynchronize("com.apple.HIToolbox" as CFString)
            NSLog("Chime: deduplicated stale com.apple.HIToolbox.plist entry (macOS 15 canonical ledger owns Chime)")
        } else {
            let legacyURL = prefsDir.appendingPathComponent("com.apple.HIToolbox.plist")
            if let data = try? Data(contentsOf: legacyURL),
               var plist = try? PropertyListSerialization.propertyList(
                   from: data,
                   options: .mutableContainersAndLeaves,
                   format: nil
               ) as? [String: Any]
            {
                plist["AppleEnabledInputSources"] = cleaned
                if let out = try? PropertyListSerialization.data(fromPropertyList: plist, format: .binary, options: 0) {
                    try? out.write(to: legacyURL, options: .atomic)
                }
            }
        }
        return true
    }

    static let restoreActiveSourceDefaultsKey = "chime.updater.restoreActiveSourceUntilEpoch"

    static func isChimeCurrentlySelectedInputSource() -> Bool {
        guard let current = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
              let idPtr = TISGetInputSourceProperty(current, kTISPropertyInputSourceID)
        else {
            return false
        }
        let currentId = Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String
        return currentId == canonicalModeId || currentId == bundleId
    }

    static func markRestoreActiveSourceIfCurrentlySelected(
        now: TimeInterval = Date().timeIntervalSince1970,
        ttlSeconds: TimeInterval = 30.0
    ) {
        guard isChimeCurrentlySelectedInputSource() else { return }
        UserDefaults.standard.set(now + ttlSeconds, forKey: restoreActiveSourceDefaultsKey)
        UserDefaults.standard.synchronize()
    }

    static func shouldRestoreActiveSource(
        requestedUntilEpoch: TimeInterval,
        now: TimeInterval,
        isModeEnabled: Bool,
        isAlreadySelected: Bool
    ) -> Bool {
        requestedUntilEpoch >= now && isModeEnabled && !isAlreadySelected
    }

    static func restoreActiveInputSourceIfRequested(now: TimeInterval = Date().timeIntervalSince1970) {
        let defaults = UserDefaults.standard
        let until = defaults.double(forKey: restoreActiveSourceDefaultsKey)
        guard until > 0 else { return }
        defaults.removeObject(forKey: restoreActiveSourceDefaultsKey)
        defaults.synchronize()

        let modeFilter = [kTISPropertyInputSourceID as String: canonicalModeId] as CFDictionary
        guard let modes = TISCreateInputSourceList(modeFilter, true)?.takeRetainedValue() as? [TISInputSource],
              let mode = modes.first
        else {
            return
        }
        guard shouldRestoreActiveSource(
            requestedUntilEpoch: until,
            now: now,
            isModeEnabled: isSourceEnabled(mode),
            isAlreadySelected: isChimeCurrentlySelectedInputSource()
        ) else {
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            if isSourceEnabled(mode) && !isChimeCurrentlySelectedInputSource() {
                _ = TISSelectInputSource(mode)
            }
        }
    }

    @discardableResult
    static func registerBlockingCLI(bundleURL: URL, selectMode: Bool) -> Bool {
        for _ in 0..<15 {
            if registerStep(bundleURL: bundleURL, tryAutoEnable: selectMode) {
                return true
            }
            Thread.sleep(forTimeInterval: 0.2)
        }
        return false
    }

    /// Refreshes the bundle's TIS registration (`Info.plist`, `.lproj` names, icon, path/inode)
    /// without calling `TISEnableInputSource` so macOS 15+ never displays an intrusive re-enable
    /// prompt during upgrades.
    static func reregisterMetadataOnly(bundleURL: URL) {
        let deduped = deduplicateLegacyHIToolboxLedgerIfCanonicalExists()
        let regStatus = TISRegisterInputSource(bundleURL as CFURL)
        if regStatus != noErr {
            NSLog("Chime: TISRegisterInputSource (reregister) returned %d for %@", regStatus, bundleURL.path)
        }
        DistributedNotificationCenter.default().postNotificationName(
            NSNotification.Name(kTISNotifyEnabledKeyboardInputSourcesChanged as String),
            object: nil,
            deliverImmediately: true
        )
        if deduped {
            let reload = Process()
            reload.executableURL = URL(fileURLWithPath: "/usr/bin/killall")
            reload.arguments = ["TextInputMenuAgent"]
            try? reload.run()
        }
    }

    private static func isPresentInHIToolboxPreferences() -> Bool {
        let canonicalURL = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Preferences/com.apple.inputsources.plist")
        if let data = try? Data(contentsOf: canonicalURL),
           let plist = try? PropertyListSerialization.propertyList(from: data, options: [], format: nil) as? [String: Any],
           let thirdParty = plist["AppleEnabledThirdPartyInputSources"] as? [[String: Any]],
           thirdParty.contains(where: { ($0["Bundle ID"] as? String) == bundleId })
        {
            return true
        }
        guard let domain = UserDefaults(suiteName: "com.apple.HIToolbox")?.dictionaryRepresentation() else {
            return false
        }
        return domain.description.contains(bundleId)
    }

    /// One-shot boot-time self-healing migration for broken upgrades (e.g., blank blue Input
    /// Sources row after upgrading from legacy v0.14–v0.17.0 updaters).
    ///
    /// Crucially, when TIS registration is already healthy and points to the current bundle, we
    /// NEVER kill `imklaunchagent`—killing `imklaunchagent` disconnects every already-open app's
    /// `IMKClient_Modern` XPC broker and blocks typing in existing windows.
    @MainActor
    static func performOneShotUpgradeSelfHealIfNeeded() {
        let currentBuild = (Bundle.main.infoDictionary?["CFBundleVersion"] as? String) ?? ""
        guard !currentBuild.isEmpty else { return }

        let defaultsKey = "chime.migration.lastHealedBundleVersion"
        let defaults = UserDefaults.standard
        let previousBuild = defaults.string(forKey: defaultsKey)
        if previousBuild == currentBuild {
            return
        }

        let bundleURL = Bundle.main.bundleURL
        let userStorePath = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Chime/user_store.db").path
        let isHealthy = isHealthyRegisteredAndEnabled(bundleURL: bundleURL)
        let isExistingInstall = (previousBuild != nil)
            || FileManager.default.fileExists(atPath: userStorePath)
            || isHealthy
            || isAlreadyRegisteredAndEnabled()
            || isPresentInHIToolboxPreferences()

        // Persist BEFORE any optional restart so self-heal is strictly one-shot and can never loop.
        defaults.set(currentBuild, forKey: defaultsKey)
        defaults.synchronize()

        guard shouldRunDestructiveSelfHeal(
            previousBuild: previousBuild,
            currentBuild: currentBuild,
            isExistingInstall: isExistingInstall,
            isHealthy: isHealthy
        ) else {
            return
        }

        let escaped = bundleURL.path.replacingOccurrences(of: "'", with: "'\\''")
        let lsregister = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

        let prep = Process()
        prep.executableURL = URL(fileURLWithPath: "/bin/sh")
        prep.arguments = [
            "-c",
            "CDIR=$(/usr/bin/getconf DARWIN_USER_CACHE_DIR 2>/dev/null || true); " +
            "[ -n \"$CDIR\" ] && rm -f \"$CDIR\"/com.apple.IntlDataCache.le* \"$CDIR\"/com.apple.Keyboard-Settings.extension/com.apple.IntlDataCache.le* 2>/dev/null; " +
            "rm -f \"$HOME\"/Library/Caches/com.apple.IntlDataCache.le* 2>/dev/null; " +
            "'\(lsregister)' -f -R -trusted '\(escaped)' 2>/dev/null || true"
        ]
        try? prep.run()
        prep.waitUntilExit()

        reregisterMetadataOnly(bundleURL: bundleURL)
        markRestoreActiveSourceIfCurrentlySelected()

        let relaunch = Process()
        relaunch.executableURL = URL(fileURLWithPath: "/bin/sh")
        relaunch.arguments = [
            "-c",
            "sleep 0.25; " +
            "killall imklaunchagent TextInputMenuAgent TextInputSwitcher Keyboard-Settings.extension 2>/dev/null || true; " +
            "sleep 0.5; " +
            "/usr/bin/open -g -a '\(escaped)' 2>/dev/null || true"
        ]
        try? relaunch.run()
        exit(0)
    }

    @MainActor
    static func scheduleDaemonRegistration(tryAutoEnable: Bool) {
        let bundleURL = Bundle.main.bundleURL
        let deduped = deduplicateLegacyHIToolboxLedgerIfCanonicalExists()
        if deduped {
            let reload = Process()
            reload.executableURL = URL(fileURLWithPath: "/usr/bin/killall")
            reload.arguments = ["TextInputMenuAgent"]
            try? reload.run()
        }
        let registeredAndEnabled = isAlreadyRegisteredAndEnabled()
        let healthy = isHealthyRegisteredAndEnabled(bundleURL: bundleURL)
        if registeredAndEnabled {
            // Only refresh TIS metadata when unhealthy (stale path/icon/name or duplicate mode);
            // skipping redundant `TISRegisterInputSource` calls on healthy boots prevents macOS 15
            // dual-ledger desync (`GitHub #111`).
            if shouldReregisterOnDaemonLaunch(
                isAlreadyRegisteredAndEnabled: true,
                isHealthy: healthy
            ) {
                reregisterMetadataOnly(bundleURL: bundleURL)
            }
            restoreActiveInputSourceIfRequested()
            return
        }
        _ = registerStep(bundleURL: bundleURL, tryAutoEnable: tryAutoEnable)

        let delays: [TimeInterval] = [0.3, 1.0, 2.2]
        for delay in delays {
            DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                if !isAlreadyRegisteredAndEnabled() {
                    _ = registerStep(bundleURL: bundleURL, tryAutoEnable: tryAutoEnable)
                }
            }
        }
    }
}

@MainActor
enum ChimeBootstrap {
    static var server: IMKServer?
    private static var latencyActivity: NSObjectProtocol?
    private static var sleepObserver: NSObjectProtocol?
    private static var wakeObserver: NSObjectProtocol?

    private static func parseIdleTimeoutArg(_ args: [String]) -> UInt64 {
        guard let idx = args.firstIndex(of: "--idle-timeout"),
              idx + 1 < args.count,
              let secs = UInt64(args[idx + 1])
        else {
            return 0
        }
        return secs
    }

    static func run() {
        // Swift binaries do not inherit Rust's default `SIGPIPE -> SIG_IGN`. Without this,
        // writing to a freshly exited `--voice-worker` stdin pipe kills the entire IME daemon
        // silently with `exitStatus(13)` (`SIGPIPE`) and zero `.ips` crash report!
        signal(SIGPIPE, SIG_IGN)

        let args = CommandLine.arguments
        // Isolated offline MLX voice worker subprocess: never initialize NSApplication or IMKServer.
        if args.contains("--voice-worker") {
            let status = chime_voice_worker_main(parseIdleTimeoutArg(args))
            exit(status)
        }
        // Isolated offline MLX selection-rewrite worker subprocess (`DES-370 §2.1`).
        if args.contains("--rewrite-worker") {
            let status = chime_rewrite_worker_main_with_timeout(parseIdleTimeoutArg(args))
            exit(status)
        }
        if let regIdx = args.firstIndex(of: "--reregister") {
            let targetPath = (regIdx + 1 < args.count) ? args[regIdx + 1] : Bundle.main.bundleURL.path
            let url = URL(fileURLWithPath: targetPath, isDirectory: true)
            ChimeInputSourceRegistrar.reregisterMetadataOnly(bundleURL: url)
            exit(0)
        }
        if let regIdx = args.firstIndex(of: "--register") {
            let targetPath = (regIdx + 1 < args.count) ? args[regIdx + 1] : Bundle.main.bundleURL.path
            let url = URL(fileURLWithPath: targetPath, isDirectory: true)
            _ = ChimeInputSourceRegistrar.registerBlockingCLI(bundleURL: url, selectMode: true)
            exit(0)
        }
        if args.contains("--voice-start") {
            DistributedNotificationCenter.default().postNotificationName(
                ChimeVoiceController.ipcStartNotification,
                object: nil,
                userInfo: nil,
                deliverImmediately: true
            )
            exit(0)
        }
        if args.contains("--voice-stop") {
            DistributedNotificationCenter.default().postNotificationName(
                ChimeVoiceController.ipcStopNotification,
                object: nil,
                userInfo: nil,
                deliverImmediately: true
            )
            exit(0)
        }
        if args.contains("--voice-cancel") {
            DistributedNotificationCenter.default().postNotificationName(
                ChimeVoiceController.ipcCancelNotification,
                object: nil,
                userInfo: nil,
                deliverImmediately: true
            )
            exit(0)
        }
        // Refuse unrecognized `--*` CLI flags so ad-hoc CLI invocations (e.g. `Chime --help`)
        // never spawn a duplicate IMKServer and clobber the live XPC endpoint (`clade:PM-14`).
        let knownFlags: Set<String> = ["--activate-on-install"]
        if args.dropFirst().contains(where: { $0.hasPrefix("--") && !knownFlags.contains($0) }) {
            fputs("Chime is a macOS InputMethodKit daemon. Supported flags: --register, --reregister, --activate-on-install, --voice-worker, --rewrite-worker, --voice-start, --voice-stop, --voice-cancel\n", stderr)
            exit(2)
        }

        let tryAutoEnable = args.contains("--activate-on-install")
        if !tryAutoEnable {
            ChimeInputSourceRegistrar.performOneShotUpgradeSelfHealIfNeeded()
        }

        let procInfo = ProcessInfo.processInfo
        procInfo.disableAutomaticTermination("Active macOS Input Method")
        procInfo.disableSuddenTermination()
        latencyActivity = procInfo.beginActivity(
            options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical],
            reason: "Real-time macOS Input Method (prevent App Nap throttling and IMK XPC timeouts)"
        )

        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        // imklaunchagent discovers the endpoint from the bundle before a sandboxed
        // client can send us any events. Advertise and listen on the same name.
        guard let bundleId = Bundle.main.bundleIdentifier,
              let connectionName = Bundle.main.object(forInfoDictionaryKey: "InputMethodConnectionName") as? String,
              !connectionName.isEmpty else {
            NSLog("Chime requires a bundled input method identifier and connection name")
            exit(EXIT_FAILURE)
        }
        server = IMKServer(name: connectionName, bundleIdentifier: bundleId)
        ChimeInputSourceRegistrar.scheduleDaemonRegistration(tryAutoEnable: tryAutoEnable)
        ChimeUpdateManager.shared.startBackgroundScheduler()
        CloudSyncManager.shared.startPeriodicSyncIfEnabled()
        // Eagerly initialize RewriteManager on daemon startup so newly published Rewrite LoRA
        // overlays (`LoRA v5/v6+`) sync automatically in the background after app upgrades without
        // requiring the user to open Settings first.
        _ = RewriteManager.shared
        // Eagerly initialize ChimeVoiceController so local IPC triggers (`--voice-start` /
        // `--voice-stop` / `--voice-cancel`, #36) are live immediately after daemon login.
        _ = ChimeVoiceController.shared
        // Synchronize initial voice/rewrite idle residency timeout (`clade:DES-409`).
        let initialIdleSecs = ChimeEngineBridge.shared.currentConfig.voice.effectiveIdleTimeoutSecs
        ChimeVoiceController.shared.syncIdleTimeout(initialIdleSecs)
        RewriteManager.shared.syncIdleTimeout(initialIdleSecs)

        let wsCenter = NSWorkspace.shared.notificationCenter
        sleepObserver = wsCenter.addObserver(
            forName: NSWorkspace.willSleepNotification,
            object: nil,
            queue: .main
        ) { _ in
            MainActor.assumeIsolated {
                ChimeVoiceController.shared.shutdownWorker()
                RewriteManager.shared.shutdownWorker()
                RewritePreviewPanel.shared.dismiss()
                CandidatePanel.shared.hide()
                StatusToastPanel.shared.hide()
            }
        }
        wakeObserver = wsCenter.addObserver(
            forName: NSWorkspace.didWakeNotification,
            object: nil,
            queue: .main
        ) { _ in
            MainActor.assumeIsolated {
                ChimeEngineBridge.shared.syncMenuBarEnBadge()
            }
        }

        app.run()
    }
}

ChimeBootstrap.run()
