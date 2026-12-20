#!/usr/bin/env bash
set -euo pipefail

FORCE=0
for arg in "$@"; do
    case "$arg" in
        -f|--force)
            FORCE=1
            ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--force]"
            echo "  --force, -f   Reset existing vendor directories to exact upstream commits and re-apply patches."
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            echo "Usage: $(basename "$0") [--force]" >&2
            exit 1
            ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if ! command -v git >/dev/null 2>&1; then
    echo "Error: git is required on PATH to bootstrap third-party dependencies." >&2
    exit 1
fi

setup_dep() {
    local name="$1"
    local url="$2"
    local ref="$3"
    local commit="$4"
    local patch_rel="${5:-}"

    local target_dir="${REPO_ROOT}/${name}"
    local short_sha="${commit:0:12}"

    local has_files=0
    if [ -d "$target_dir" ] && [ -n "$(ls -A "$target_dir" 2>/dev/null)" ]; then
        has_files=1
    fi

    if [ "$has_files" -eq 1 ] && [ "$FORCE" -eq 0 ]; then
        echo "[OK] ${name} already exists (skipping clone; pass --force to reset to ${short_sha})"
    else
        if [ "$has_files" -eq 1 ] && [ "$FORCE" -eq 1 ] && [ ! -d "${target_dir}/.git" ]; then
            echo "[RESET] Removing non-git directory ${name} for clean checkout..."
            rm -rf "$target_dir"
        fi

        mkdir -p "$target_dir"
        if [ ! -d "${target_dir}/.git" ]; then
            git -C "$target_dir" init -q
            git -C "$target_dir" remote add origin "$url"
        else
            git -C "$target_dir" remote set-url origin "$url"
        fi

        git -C "$target_dir" config core.autocrlf false

        echo "[FETCH] ${name} <- ${url} @ ${short_sha} (${ref})"
        if ! git -C "$target_dir" cat-file -e "${commit}^{commit}" 2>/dev/null; then
            if ! git -C "$target_dir" fetch --depth 1 origin "$commit" >/dev/null 2>&1; then
                git -C "$target_dir" fetch --tags origin "$ref"
            fi
        fi

        git -C "$target_dir" checkout -f -q "$commit"
        git -C "$target_dir" clean -fd -q

        local head_sha
        head_sha="$(git -C "$target_dir" rev-parse HEAD)"
        if [ "$head_sha" != "$commit" ]; then
            echo "Error: commit mismatch for ${name}: expected ${commit}, got ${head_sha}" >&2
            exit 1
        fi
        echo "[OK] Checked out ${name} at ${short_sha}"
    fi

    if [ -n "$patch_rel" ]; then
        local patch_path="${REPO_ROOT}/${patch_rel}"
        if [ ! -f "$patch_path" ]; then
            echo "Error: required patch file not found: ${patch_path}" >&2
            exit 1
        fi

        if [ -d "${target_dir}/.git" ]; then
            if git -C "$target_dir" apply --reverse --check --ignore-whitespace --whitespace=nowarn "$patch_path" >/dev/null 2>&1; then
                echo "[OK] Patch already applied: ${patch_rel} -> ${name}"
                return 0
            fi
            git -C "$target_dir" apply --check --ignore-whitespace --whitespace=nowarn "$patch_path"
            git -C "$target_dir" apply --ignore-whitespace --whitespace=nowarn "$patch_path"
        elif [ -d "${REPO_ROOT}/.git" ]; then
            if git -C "$REPO_ROOT" apply --directory="$name" --reverse --check --ignore-whitespace --whitespace=nowarn "$patch_path" >/dev/null 2>&1; then
                echo "[OK] Patch already applied: ${patch_rel} -> ${name}"
                return 0
            fi
            git -C "$REPO_ROOT" apply --directory="$name" --check --ignore-whitespace --whitespace=nowarn "$patch_path"
            git -C "$REPO_ROOT" apply --directory="$name" --ignore-whitespace --whitespace=nowarn "$patch_path"
        else
            (
                cd "$target_dir"
                if git apply --reverse --check --ignore-whitespace --whitespace=nowarn "$patch_path" >/dev/null 2>&1; then
                    echo "[OK] Patch already applied: ${patch_rel} -> ${name}"
                    exit 0
                fi
                git apply --check --ignore-whitespace --whitespace=nowarn "$patch_path"
                git apply --ignore-whitespace --whitespace=nowarn "$patch_path"
            )
        fi
        echo "[OK] Applied patch: ${patch_rel} -> ${name}"
    fi
}

echo "=== HCDT-VP9 Third-Party Dependency Bootstrap ==="
echo "Repository root: ${REPO_ROOT}"
echo ""

setup_dep "libvpx-src"   "https://github.com/webmproject/libvpx.git"    "v1.17.0"   "6df3ec34557879fff673706f4a1d9fbd0f3a6f0e" "patches/libvpx-hcdt.patch"
setup_dep "dav1d-src"    "https://code.videolan.org/videolan/dav1d.git" "master"    "39834d7f71c85a9c555f2ddd7a7add6d671750de" "patches/dav1d-hcdt.patch"
setup_dep "openh264-src" "https://github.com/cisco/openh264.git"        "v2.7.0"    "1bca62311e447fd9c39fc93de2c4b96cd5ce971c" ""
setup_dep "openhevc-src" "https://github.com/OpenHEVC/openHEVC.git"     "hevc_rext" "7c37bd65837403fac2d909dde99ec4299fc5547c" "patches/openhevc-hcdt.patch"
setup_dep "kvazaar-src"  "https://github.com/ultravideo/kvazaar.git"    "v2.3.2"    "6040962bed5cc68c5ad01234c38c08b8b2822068" ""
setup_dep "SVT-AV1-src"  "https://github.com/AOMediaCodec/SVT-AV1.git"  "v4.3.1"    "462771f87694e959cc1d3f9addde23d7015662e3" ""

echo ""
echo "=== Summary ==="
echo "  - libvpx-src     6df3ec345578 (v1.17.0) + patches/libvpx-hcdt.patch"
echo "  - dav1d-src      39834d7f71c8 (master) + patches/dav1d-hcdt.patch"
echo "  - openh264-src   1bca62311e44 (v2.7.0) (unmodified upstream)"
echo "  - openhevc-src   7c37bd658374 (hevc_rext) + patches/openhevc-hcdt.patch"
echo "  - kvazaar-src    6040962bed5c (v2.3.2) (unmodified upstream)"
echo "  - SVT-AV1-src    462771f87694 (v4.3.1) (unmodified upstream)"
echo ""
echo "All dependencies are ready. Next build step:"
echo "  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
