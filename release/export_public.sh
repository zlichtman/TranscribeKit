#!/bin/bash
# Builds the tree for the public repository from the last commit.
#
#   release/export_public.sh DEST            # export into a new folder and check it
#   release/export_public.sh DEST --test     # also build the exported Swift package and run its tests
#   release/export_public.sh DEST --update   # bring the public checkout up to date (see below)
#
# It copies what git tracks at HEAD and leaves out what is not part of the release: the demo
# app (Apps/, its report and screenshots) and the internal status log. Uncommitted changes
# are not exported. Nothing is uploaded and no network is used by the export itself;
# committing and pushing the folder is a separate step (docs/release.md).
#
# --update is for every release after the first. DEST is then the git checkout that was made
# from an earlier export, with nothing uncommitted. The files git tracks there are replaced
# by the new export, so `git -C DEST status` afterwards shows exactly what the release
# changes. Its history, and anything git ignores there, is not touched.
#
# The checks fail the export if a local path or user folder is found in it, and list the
# placeholders that still have to be replaced before publishing. The Python tests are not
# run on the export: they need the models and the parity dumps, which are not in it. The
# exported conversion/ folder is what `pytest conversion/tests` checks in the full checkout.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
USAGE="usage: release/export_public.sh DEST [--test] [--update]"
DEST="${1:?$USAGE}"
shift
TEST=0
UPDATE=0
for option in "$@"; do
  case "$option" in
    --test) TEST=1 ;;
    --update) UPDATE=1 ;;
    *) echo "unknown option: $option" >&2; echo "$USAGE" >&2; exit 2 ;;
  esac
done

# Paths, relative to the repository, that stay private.
LEFT_OUT=(
  Apps
  docs/demo-app.md
  docs/images/demo-app-icon.png
  docs/images/demo-app-macos.png
  docs/images/demo-app-macos-live.png
  docs/STATUS.md
)

if [ -n "$(git -C "$REPO" status --porcelain)" ]; then
  echo "note: uncommitted changes are not in the export; it takes the last commit"
fi

if [ $UPDATE -eq 1 ]; then
  if [ ! -d "$DEST/.git" ] || ! grep -q 'name: "TranscribeKit"' "$DEST/Package.swift" 2>/dev/null; then
    echo "refusing: $DEST is not a git checkout made from an earlier export" >&2
    exit 1
  fi
  DEST="$(cd "$DEST" && pwd)"
  if [ "$(git -C "$DEST" rev-parse --show-toplevel)" = "$(git -C "$REPO" rev-parse --show-toplevel)" ] ||
     [ -n "$(git -C "$DEST" ls-files -- "${LEFT_OUT[@]}" | head -1)" ]; then
    echo "refusing: $DEST is the full repository, not the public checkout" >&2
    exit 1
  fi
  if [ -n "$(git -C "$DEST" status --porcelain)" ]; then
    echo "refusing: $DEST has uncommitted changes; commit or discard them first" >&2
    exit 1
  fi
  # Every file removed here is in that checkout's own history: nothing was uncommitted.
  git -C "$DEST" ls-files -z | (cd "$DEST" && xargs -0 /bin/rm -f --)
else
  if [ -e "$DEST" ]; then
    echo "refusing: $DEST already exists (without --update the export writes into a new folder)" >&2
    exit 1
  fi
  mkdir -p "$DEST"
  DEST="$(cd "$DEST" && pwd)"
fi

git -C "$REPO" archive HEAD | tar -x -C "$DEST"
for path in "${LEFT_OUT[@]}"; do
  # Only ever inside the export: files this script has just written there.
  /bin/rm -rf "${DEST:?}/$path"
done
rmdir "$DEST/docs/images" 2>/dev/null || true
files="$(find "$DEST" -type f -not -path "$DEST/.git/*" | wc -l | tr -d ' ')"
size="$(find "$DEST" -type f -not -path "$DEST/.git/*" -exec stat -f %z {} + | awk '{s += $1} END {printf "%.1f MB", s / 1000000}')"
echo "exported $(git -C "$REPO" rev-parse --short HEAD) to $DEST: $files files, $size"

failed=0

echo "== local paths and user folders (must be none)"
if grep -R -I -n --exclude-dir=.git --exclude=export_public.sh -E '/Users/[A-Za-z0-9._-]+/|com~apple~CloudDocs|Mobile Documents' "$DEST" | sed "s|$DEST/||" | cut -c1-160; then
  failed=1
else
  echo "none"
fi

echo "== left-out paths that are still present (must be none)"
present=0
for path in "${LEFT_OUT[@]}"; do
  if [ -e "$DEST/$path" ]; then echo "$path"; present=1; fi
done
if [ $present -eq 1 ]; then failed=1; else echo "none"; fi

echo "== copyright line of the code license"
grep -m1 -i '^copyright' "$DEST/LICENSE" || { echo "LICENSE has no copyright line"; failed=1; }

echo "== placeholders to replace before publishing"
# (The packaging tool and the release guide name the placeholders on purpose.)
grep -R -I -c --exclude-dir=.git --exclude=export_public.sh --exclude=package.py --exclude=release.md \
     -E 'HF-OWNER|HF-REPOSITORY|GITHUB-OWNER|OWNER/REPOSITORY-NAME' "$DEST" | grep -v ':0$' | sed "s|$DEST/||" || echo "none"

echo "== mentions of files that are not published (informational)"
grep -R -I -o -h --exclude-dir=.git -E 'docs/demo-app\.md|docs/STATUS\.md|Apps/TranscribeDemo' "$DEST" | sort | uniq -c || echo "none"

if [ $UPDATE -eq 1 ]; then
  echo "== what this changes in the public checkout: $(git -C "$DEST" status --porcelain | wc -l | tr -d ' ') paths"
  git -C "$DEST" status --short | head -30 || true
fi

if [ $TEST -eq 1 ]; then
  SCRATCH="${SCRATCH:-$HOME/Library/Caches/TranscribeKit/spm-export}"
  echo "== swift build and test of the exported package (no models: model tests skip)"
  if (cd "$DEST" && env -u CTK_SNAPSHOT_DIR -u CTK_MODEL_DIR -u CTK_PARITY_DIR -u CTK_RELEASE_DIR \
        swift test --scratch-path "$SCRATCH" 2>&1 | grep -E 'error:|failed|Test run with' | tail -5); then :; else failed=1; fi
fi

if [ $failed -ne 0 ]; then
  echo "EXPORT HAS PROBLEMS: see above" >&2
  exit 1
fi
if [ $UPDATE -eq 1 ]; then
  echo "public checkout updated, nothing committed: $DEST"
else
  echo "export ready: $DEST"
fi
