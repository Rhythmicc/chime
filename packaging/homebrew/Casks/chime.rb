cask "chime" do
  arch arm: "arm64"

  version "0.45.5"
  sha256 "ef0fd6a27ac60597c7c43b012c2c538f7dbc094ac916f484401630a72da34c12"

  url "https://github.com/tyrchen/chime/releases/download/v#{version}/Chime-v#{version}-macos-#{arch}.pkg",
      verified: "github.com/tyrchen/chime/"
  name "Chime"
  desc "100% offline Apple Silicon neural Chinese Pinyin IME & bilingual voice dictation"
  homepage "https://tyrchen.github.io/chime/"

  livecheck do
    url :url
    strategy :github_latest
  end

  auto_updates true
  depends_on macos: ">= :sonoma"
  depends_on arch: :arm64

  pkg "Chime-v#{version}-macos-#{arch}.pkg"

  uninstall pkgutil: "app.tyrchen.inputmethod.Chime.pkg",
            quit:    "app.tyrchen.inputmethod.Chime"

  zap trash: [
    "~/Library/Application Support/Chime",
    "~/Library/Input Methods/Chime.app",
    "~/Library/Preferences/app.tyrchen.inputmethod.Chime.plist",
  ]

  caveats <<~EOS
    On first install, enable "Chime 拼音" in:
      System Settings -> Keyboard -> Text Input -> Input Sources -> Edit -> + -> Chinese, Simplified
    Subsequent updates are handled automatically in-app or via:
      brew upgrade --cask tyrchen/tap/chime
  EOS
end
