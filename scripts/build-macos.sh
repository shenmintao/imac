#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Native macOS Apple Silicon (ARM64) build script for iDroid:
#   - build/macos/ikernel                 (native Darwin kernel layer)
#   - build/macos/idroid-netcfg           (iOS guest network config daemon)
#   - build/macos/fwprep                  (IPSW firmware unpacker)
#   - build/macos/gpu/lib/libreims_vgpu.dylib
#   - build/macos/gpu/bin/gpu-host        (native AppKit + Metal or KosmicKrisp Vulkan GPU host)
#
# Usage:
#   scripts/build-macos.sh                       # build with native Metal backend (default)
#   scripts/build-macos.sh --backend metal       # native Apple Silicon Metal backend
#   scripts/build-macos.sh --backend vulkan      # fallback Mesa KosmicKrisp Vulkan backend
#   scripts/build-macos.sh --rebuild-vgpu        # force rebuild of Rust reims-vgpu
#   scripts/build-macos.sh --ikernel-only        # build ikernel only
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="/opt/homebrew/opt/rustup/bin:/opt/homebrew/opt/lld/bin:/opt/homebrew/opt/llvm/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"

REBUILD_VGPU=0
IKERNEL_ONLY=0
BACKEND="${IDROID_GPU_BACKEND:-metal}"
while [ $# -gt 0 ]; do
  case "$1" in
    --rebuild-vgpu) REBUILD_VGPU=1 ;;
    --ikernel-only) IKERNEL_ONLY=1 ;;
    --backend)
      shift
      BACKEND="${1:-}"
      ;;
    --backend=*)
      BACKEND="${1#--backend=}"
      ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$BACKEND" in
  metal|vulkan) ;;
  *) echo "unknown --backend '$BACKEND' (expected 'metal' or 'vulkan')" >&2; exit 2 ;;
esac

mkdir -p "$REPO/build/macos/gpu/bin" "$REPO/build/macos/gpu/lib" "$REPO/build/macos/gpu/include"

echo "==> Building ikernel (macOS ARM64)..."
cmake -S "$REPO" -B "$REPO/build/macos" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$REPO/build/macos" -j
codesign --force --sign - "$REPO/build/macos/ikernel"

NETCFG_SRC="$REPO/guest/netcfg/idroid_netcfg.m"
NETCFG_BIN="$REPO/build/macos/idroid-netcfg"
if [ -f "$NETCFG_SRC" ]; then
  echo "==> Building idroid-netcfg (iOS ARM64 guest network daemon)..."
  /usr/bin/clang -arch arm64 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -framework CoreFoundation -framework Foundation -framework SystemConfiguration \
    "$NETCFG_SRC" -o "$NETCFG_BIN"
  while IFS= read -r fwpath; do
    case "$fwpath" in
      /System/Library/Frameworks/*.framework/Versions/*/*)
        fwname="$(basename "$fwpath")"
        iospath="/System/Library/Frameworks/${fwname}.framework/${fwname}"
        install_name_tool -change "$fwpath" "$iospath" "$NETCFG_BIN"
        ;;
    esac
  done < <(otool -L "$NETCFG_BIN" | awk 'NR>1 {print $1}')
  vtool -set-build-version ios 27.0 27.0 -replace -output "$NETCFG_BIN" "$NETCFG_BIN"
  codesign --force --sign - "$NETCFG_BIN"
fi

if command -v go >/dev/null 2>&1; then
  echo "==> Building fwprep..."
  (cd "$REPO/tools/fwprep" && go build -o "$REPO/build/macos/fwprep" .)
fi

if [ "$IKERNEL_ONLY" = 1 ]; then
  echo "Done (ikernel only): $REPO/build/macos/ikernel"
  exit 0
fi

VGPU_SRC="$REPO/work/src/reims-vgpu"
VGPU_LIB="$REPO/build/macos/gpu/lib/libreims_vgpu.dylib"
VGPU_COMPILE="$REPO/build/macos/gpu/bin/reims-vgpu-compile"
BACKEND_STAMP="$REPO/build/macos/gpu/.backend"
BUILT_BACKEND="$(cat "$BACKEND_STAMP" 2>/dev/null || true)"

if [ ! -d "$VGPU_SRC/.git" ]; then
  echo "==> Fetching reims-vgpu and metal2vulkan sources..."
  "$REPO/scripts/gpu-sources.sh" reims-vgpu metal2vulkan
fi

if [ "$REBUILD_VGPU" = 1 ] || [ ! -f "$VGPU_LIB" ] || [ "$BUILT_BACKEND" != "$BACKEND" ] || { [ "$BACKEND" = vulkan ] && [ ! -f "$VGPU_COMPILE" ]; }; then
  if [ "$BACKEND" = metal ]; then
    echo "==> Building reims-vgpu (Rust release, native Apple Silicon Metal)..."
    (
      cd "$VGPU_SRC"
      RVG_COMMITTED_METALLIBS=1 cargo build --release -p reims-vgpu-c \
        --no-default-features --features reims-vgpu-c/metal
    )
    cp "$VGPU_SRC/target/release/libreims_vgpu_c.dylib" "$VGPU_LIB"
    install_name_tool -id @rpath/libreims_vgpu.dylib "$VGPU_LIB"
    codesign --force --sign - "$VGPU_LIB"
    rm -f "$VGPU_COMPILE" \
      "$REPO/build/macos/gpu/lib/libvulkan_kosmickrisp.dylib" \
      "$REPO/build/macos/gpu/lib/libvulkan.1.dylib"
  else
    echo "==> Building reims-vgpu + metal2vulkan (Rust release, KosmicKrisp Vulkan)..."
    (
      cd "$VGPU_SRC"
      RVG_COMMITTED_METALLIBS=1 cargo build --release -p reims-vgpu-c -p reims-vgpu-vulkan \
        --no-default-features --features reims-vgpu-c/vulkan --bin reims-vgpu-compile
      RVG_COMMITTED_METALLIBS=1 cargo build --release -p reims-vgpu-c \
        --no-default-features --features reims-vgpu-c/vulkan
    )
    cp "$VGPU_SRC/target/release/libreims_vgpu_c.dylib" "$VGPU_LIB"
    cp "$VGPU_SRC/target/release/reims-vgpu-compile" "$VGPU_COMPILE"
    install_name_tool -id @rpath/libreims_vgpu.dylib "$VGPU_LIB"
    codesign --force --sign - "$VGPU_LIB"
    codesign --force --sign - "$VGPU_COMPILE"
  fi
  printf '%s\n' "$BACKEND" > "$BACKEND_STAMP"
fi

cp "$VGPU_SRC/crates/reims-vgpu-c/include/reims_vgpu.h" "$REPO/build/macos/gpu/include/"
cp "$VGPU_SRC/crates/reims-vgpu-graphics/include/reims_graphics_wire.h" "$REPO/build/macos/gpu/include/"

if [ "$BACKEND" = vulkan ]; then
  # Symlink Homebrew Mesa KosmicKrisp & Vulkan Loader beside libreims_vgpu.dylib
  MESA_LIB="/opt/homebrew/opt/mesa/lib/libvulkan_kosmickrisp.dylib"
  VK_LIB="/opt/homebrew/opt/vulkan-loader/lib/libvulkan.1.dylib"
  [ -f "$MESA_LIB" ] && ln -sf "$MESA_LIB" "$REPO/build/macos/gpu/lib/libvulkan_kosmickrisp.dylib"
  [ -f "$VK_LIB" ] && ln -sf "$VK_LIB" "$REPO/build/macos/gpu/lib/libvulkan.1.dylib"
fi

echo "==> Building gpu-host (macOS AppKit + $BACKEND)..."
/usr/bin/clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -I"$REPO/kernel" -I"$REPO/gpu/host" \
  -I"$REPO/build/macos/gpu/include" -I"$VGPU_SRC/guest/kext/src" \
  "$REPO/gpu/host/gpu-host.cpp" \
  -L"$REPO/build/macos/gpu/lib" -lreims_vgpu \
  -Wl,-rpath,@executable_path/../lib \
  -framework CoreFoundation -framework Foundation -framework AppKit \
  -o "$REPO/build/macos/gpu/bin/gpu-host"
codesign --force --sign - "$REPO/build/macos/gpu/bin/gpu-host"

echo "==> macOS build complete:"
echo "    ikernel:       $REPO/build/macos/ikernel"
[ -x "$NETCFG_BIN" ] && echo "    idroid-netcfg: $NETCFG_BIN"
echo "    gpu-host:      $REPO/build/macos/gpu/bin/gpu-host"
