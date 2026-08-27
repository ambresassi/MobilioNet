#!/usr/bin/env bash
# Fetch the DINOv3 ConvNeXt-Tiny weights the whole repo is built on.
#
# Meta gates these weights: there is no public direct URL. Fill in the form at
#
#     https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
#
# and you receive an e-mail listing one URL per model. Take the one whose name
# contains `dinov3_convnext_tiny_pretrain_lvd1689m` and pass it here:
#
#     scripts/fetch_backbone.sh '<the URL from the e-mail>'
#
# Already have the file somewhere on disk? Pass the path instead and it is
# copied and verified:
#
#     scripts/fetch_backbone.sh /path/to/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth
#
# Meta's own README warns: use wget, not a browser. The URLs are signed and a
# browser mangles them.
set -euo pipefail

FILENAME="dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"
SHA256="21b726bb286e037f00a23fb4699fa9bda9c75b6a615bd57ce3013cec1b528d54"
DEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/checkpoints/backbone"
DEST="$DEST_DIR/$FILENAME"

if [[ $# -ne 1 ]]; then
    sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 1
fi
SRC="$1"

if [[ -f "$DEST" ]]; then
    echo "→ Already present: $DEST"
else
    mkdir -p "$DEST_DIR"
    if [[ -f "$SRC" ]]; then
        echo "→ Copying from $SRC"
        cp "$SRC" "$DEST"
    else
        echo "→ Downloading (this is ~112 MB)"
        wget -O "$DEST" "$SRC" || { rm -f "$DEST"; echo "✗ Download failed."; exit 1; }
    fi
fi

echo "→ Verifying SHA-256"
ACTUAL=$(sha256sum "$DEST" | cut -d' ' -f1)
if [[ "$ACTUAL" != "$SHA256" ]]; then
    echo "✗ Checksum mismatch — this is NOT the file the models were trained with."
    echo "    expected $SHA256"
    echo "    got      $ACTUAL"
    echo "  Refusing to keep it; re-download and check you picked convnext_tiny."
    mv "$DEST" "$DEST.bad"
    exit 1
fi
echo "✓ $DEST"
echo
echo "Note: the '-21b726bb' in the filename is the first 8 hex digits of that"
echo "checksum, so a correctly named file and a correct hash agree by design."
