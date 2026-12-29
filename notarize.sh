#!/bin/zsh
# Submit a signed standalone build only when explicitly invoked by the release owner.
set -euo pipefail
if (( $# != 2 )); then
  echo "Usage: ./notarize.sh path/to/LiveSubtitle.app keychain-profile" >&2
  exit 2
fi
APP="${1:A}"
PROFILE="$2"
[[ -d "$APP/Contents/Resources/runtime" && -f "$APP/Contents/MacOS/LiveSubtitle" ]] || {
  echo "Expected a standalone LiveSubtitle build." >&2
  exit 2
}
ARCHIVE="${APP:r}-notarized.zip"
[[ ! -e "$ARCHIVE" ]] || { echo "Output already exists: $ARCHIVE" >&2; exit 2; }
codesign --verify --deep --strict "$APP"
codesign -dv --verbose=4 "$APP" 2>&1 | grep '^Authority=Developer ID Application:' >/dev/null || {
  echo "Build with scripts/build_app.py --identity before submitting." >&2
  exit 2
}
STAGING="$(mktemp -d -t livesubtitle-notary)"
ditto -c -k --norsrc --keepParent "$APP" "$STAGING/LiveSubtitle.zip"
xcrun notarytool submit "$STAGING/LiveSubtitle.zip" --keychain-profile "$PROFILE" --wait
xcrun stapler staple "$APP"
xcrun stapler validate "$APP"
ditto -c -k --norsrc --keepParent "$APP" "$ARCHIVE"
echo "Notarized archive: $ARCHIVE"
