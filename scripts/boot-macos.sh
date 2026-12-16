#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Native macOS Apple Silicon boot script for iDroid with GPU hardware rendering
# (AppKit CAMetalLayer window + native Metal.framework or fallback KosmicKrisp Vulkan).
#
# Usage:
#   scripts/boot-macos.sh [ikernel options]        # boot iOS with Apple Silicon GPU
#   scripts/boot-macos.sh --sw [ikernel options]   # boot iOS with software rendering
#   scripts/boot-macos.sh stop                     # stop running iOS and gpu-host
#
# Environment:
#   IDROID_ROOT   guest root directory (default: work/root)
#   GPU_SOCKET    unix socket path (default: /tmp/idroid-gpu.sock)
#   HOST_FLAGS    extra flags for gpu-host (default: -v)
#   REFRESH       panel refresh rate in Hz (e.g. 60 or 120)
#   IDROID_NO_NET set to 1 to skip syncing host network config into the guest
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${IDROID_ROOT:-$REPO/work/root}"
SOCKET="${GPU_SOCKET:-/tmp/idroid-gpu.sock}"
LOG_DIR="$REPO/work"
BOOT_LOG="$LOG_DIR/boot.log"
HOST_LOG="$LOG_DIR/gpu-host.log"
IKERNEL="$REPO/build/macos/ikernel"
NETCFG_BIN="$REPO/build/macos/idroid-netcfg"
GPU_DIR="$REPO/build/macos/gpu"
GPU_HOST="$GPU_DIR/bin/gpu-host"
GPU_BACKEND="$(cat "$GPU_DIR/.backend" 2>/dev/null || echo vulkan)"
ICD="${VK_ICD_FILENAMES:-/opt/homebrew/opt/mesa/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json}"

stop_all() {
  pkill -9 -f "build/macos/ikernel" 2>/dev/null || true
  pkill -9 -f "gpu/bin/gpu-host" 2>/dev/null || true
  sleep 0.3
  rm -f "$SOCKET"
}

if [ "${1:-}" = stop ]; then
  stop_all
  echo "Stopped iDroid and gpu-host."
  exit 0
fi

USE_GPU=1
if [ "${1:-}" = --sw ]; then
  USE_GPU=0
  shift
fi

if [ ! -x "$IKERNEL" ]; then
  echo "Missing $IKERNEL; run scripts/build-macos.sh first." >&2
  exit 1
fi
if [ ! -d "$ROOT/sbin" ]; then
  echo "Missing iOS root at $ROOT; unpack firmware with fwprep first." >&2
  exit 1
fi

configure_network() {
  [ "${IDROID_NO_NET:-0}" = 1 ] && return 0

  if [ -x "$NETCFG_BIN" ]; then
    mkdir -p "$ROOT/usr/local/bin"
    if ! cmp -s "$NETCFG_BIN" "$ROOT/usr/local/bin/idroid-netcfg" 2>/dev/null; then
      cp "$NETCFG_BIN" "$ROOT/usr/local/bin/idroid-netcfg"
      chmod 0755 "$ROOT/usr/local/bin/idroid-netcfg"
    fi
  fi

  python3 - "$ROOT" <<'PYEOF'
import ipaddress, os, plistlib, re, shutil, socket, subprocess, sys

root = sys.argv[1]
svc_id = "11111111-2222-3333-4444-555555555555"

def run(cmd, inp=None):
    try:
        r = subprocess.run(cmd, input=inp, text=True, capture_output=True, timeout=3)
        return r.stdout if r.returncode == 0 else ""
    except Exception:
        return ""

g_ipv4 = run(["scutil"], "show State:/Network/Global/IPv4\n")
m_if = re.search(r"PrimaryInterface\s*:\s*(\S+)", g_ipv4)
m_rt = re.search(r"Router\s*:\s*(\S+)", g_ipv4)
iface = m_if.group(1) if m_if else "en0"
router = m_rt.group(1) if m_rt else ""

addr, mask = "", "255.255.255.0"
ifc = run(["ifconfig", iface])
m_in = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\s+netmask\s+(0x[0-9a-fA-F]+)", ifc)
if m_in:
    addr = m_in.group(1)
    mask_int = int(m_in.group(2), 16)
    mask = socket.inet_ntoa(mask_int.to_bytes(4, "big"))

g_dns = run(["scutil"], "show State:/Network/Global/DNS\n")
dns = []
for m in re.finditer(r"^\s*\d+\s*:\s*(\S+)\s*$", g_dns, re.M):
    cand = m.group(1)
    try:
        ip = ipaddress.ip_address(cand)
        if not ip.is_loopback and cand not in dns:
            dns.append(cand)
    except ValueError:
        pass

if not dns:
    sc_dns = run(["scutil", "--dns"])
    for m in re.finditer(r"nameserver\[\d+\]\s*:\s*(\S+)", sc_dns):
        cand = m.group(1)
        try:
            ip = ipaddress.ip_address(cand)
            if not ip.is_loopback and cand not in dns:
                dns.append(cand)
        except ValueError:
            pass

# Prefer IPv4 DNS servers first for widest guest compatibility.
dns_v4 = [d for d in dns if ":" not in d]
dns_v6 = [d for d in dns if ":" in d]
dns = dns_v4 + dns_v6
if not dns:
    dns = ([router] if router else []) + ["223.5.5.5", "1.1.1.1"]

net_cfg = {
    "Interface": iface,
    "ServiceID": svc_id,
    "Addresses": [addr] if addr else [],
    "SubnetMasks": [mask] if addr else [],
    "Router": router,
    "DNS": dns,
}

etc_dir = os.path.join(root, "private", "etc")
os.makedirs(etc_dir, exist_ok=True)
with open(os.path.join(etc_dir, "idroid-net.plist"), "wb") as f:
    plistlib.dump(net_cfg, f, fmt=plistlib.FMT_XML)

prefs_dir = os.path.join(root, "private", "var", "preferences", "SystemConfiguration")
os.makedirs(prefs_dir, exist_ok=True)
set_id = "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE"
ipv4_pref = {"ConfigMethod": "Manual" if addr else "DHCP"}
if addr:
    ipv4_pref["Addresses"] = [addr]
    ipv4_pref["SubnetMasks"] = [mask]
if router:
    ipv4_pref["Router"] = router

prefs = {
    "CurrentSet": f"/Sets/{set_id}",
    "NetworkServices": {
        svc_id: {
            "DNS": {"ServerAddresses": dns},
            "IPv4": ipv4_pref,
            "IPv6": {"ConfigMethod": "Automatic"},
            "Interface": {
                "DeviceName": iface,
                "Hardware": "AirPort",
                "Type": "Ethernet",
                "UserDefinedName": "Wi-Fi",
            },
            "Proxies": {
                "ExceptionsList": ["*.local", "169.254/16"],
                "FTPPassive": 1,
            },
            "UserDefinedName": "Wi-Fi",
        }
    },
    "Sets": {
        set_id: {
            "Network": {
                "Global": {"IPv4": {"ServiceOrder": [svc_id]}},
                "Interface": {iface: {}},
                "Service": {
                    svc_id: {"__LINK__": f"/NetworkServices/{svc_id}"}
                },
            },
            "UserDefinedName": "Automatic",
        }
    },
    "System": {
        "Network": {"HostNames": {"LocalHostName": "iPhone"}},
        "System": {"ComputerName": "iPhone", "HostName": "iPhone"},
    },
}
with open(os.path.join(prefs_dir, "preferences.plist"), "wb") as f:
    plistlib.dump(prefs, f, fmt=plistlib.FMT_XML)

netcfg_guest = os.path.join(root, "usr", "local", "bin", "idroid-netcfg")
launchd_plist = os.path.join(root, "System", "Library", "xpc", "launchd.plist")
if os.path.isfile(netcfg_guest) and os.path.isfile(launchd_plist):
    orig = launchd_plist + ".orig"
    if not os.path.exists(orig):
        shutil.copy2(launchd_plist, orig)
    with open(launchd_plist, "rb") as f:
        ld = plistlib.load(f)
    daemons = ld.setdefault("LaunchDaemons", {})
    key = "/System/Library/LaunchDaemons/dev.idroid.netcfg.plist"
    entry = {
        "Label": "dev.idroid.netcfg",
        "ProgramArguments": ["/usr/local/bin/idroid-netcfg"],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": "/private/var/tmp/idroid-netcfg.log",
        "StandardErrorPath": "/private/var/tmp/idroid-netcfg.log",
    }
    if daemons.get(key) != entry:
        daemons[key] = entry
        tmp = launchd_plist + ".tmp"
        with open(tmp, "wb") as f:
            plistlib.dump(ld, f, fmt=plistlib.FMT_BINARY)
        os.replace(tmp, launchd_plist)
PYEOF
}

stop_all
mkdir -p "$LOG_DIR"
rm -f "$BOOT_LOG" "$HOST_LOG"
configure_network || echo "Warning: network config sync failed; continuing boot." >&2

GPU_ARGS=()
if [ "$USE_GPU" = 1 ]; then
  if [ ! -x "$GPU_HOST" ]; then
    echo "Missing $GPU_HOST; run scripts/build-macos.sh first." >&2
    exit 1
  fi
  if [ "$GPU_BACKEND" = metal ]; then
    # Native Apple Silicon Metal backend: no Vulkan ICD or Mesa KosmicKrisp needed.
    # shellcheck disable=SC2086
    DYLD_LIBRARY_PATH="$GPU_DIR/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
      "$GPU_HOST" ${HOST_FLAGS--v} --window "$SOCKET" > "$HOST_LOG" 2>&1 < /dev/null &
    HOST_PID=$!
  else
    if [ ! -f "$ICD" ]; then
      echo "Missing KosmicKrisp Vulkan ICD at $ICD; install Homebrew mesa + vulkan-loader." >&2
      exit 1
    fi
    # shellcheck disable=SC2086
    VK_ICD_FILENAMES="$ICD" \
      DYLD_LIBRARY_PATH="$GPU_DIR/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
      "$GPU_HOST" ${HOST_FLAGS--v} --window "$SOCKET" > "$HOST_LOG" 2>&1 < /dev/null &
    HOST_PID=$!
  fi

  for _ in $(seq 1 60); do
    [ -S "$SOCKET" ] && break
    if ! kill -0 "$HOST_PID" 2>/dev/null; then
      echo "gpu-host exited early; see $HOST_LOG:" >&2
      tail -n 30 "$HOST_LOG" >&2
      exit 1
    fi
    sleep 0.1
  done
  if [ ! -S "$SOCKET" ]; then
    echo "Timed out waiting for $SOCKET; see $HOST_LOG" >&2
    exit 1
  fi

  if [ "$GPU_BACKEND" = metal ]; then
    GPU_ARGS=(
      --gpu "$SOCKET"
      --gpu-not cameracaptured
      --guest-env CA_DISABLE_PRECOMPILED_PIPELINES=1
      --guest-env RB_DISABLE_GPU=1
    )
  else
    GPU_ARGS=(
      --gpu "$SOCKET"
      --gpu-not cameracaptured
      --guest-env CA_DISABLE_PRECOMPILED_PIPELINES=1
      --guest-env CA_DISABLE_COMPRESSED_CG_IMAGES=1
      --guest-env RB_DISABLE_GPU=1
      --guest-env CA_DISABLE_COMPUTE_BLUR=1
    )
  fi
  if [ -n "${REFRESH:-}" ]; then
    GPU_ARGS+=(--refresh "$REFRESH")
  fi
fi

"$IKERNEL" --root "$ROOT" ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} "$@" /sbin/launchd > "$BOOT_LOG" 2>&1 < /dev/null &
IK_PID=$!

echo "Booting iOS 27.2.1 on macOS (ikernel pid $IK_PID${USE_GPU:+, gpu-host pid ${HOST_PID:-none}})..."
echo "  Boot log:     $BOOT_LOG"
[ "$USE_GPU" = 1 ] && echo "  GPU host log: $HOST_LOG"
echo "  Panel link:   127.0.0.1:27042 (tools/panel.py)"
echo "  Stop:         scripts/boot-macos.sh stop"
