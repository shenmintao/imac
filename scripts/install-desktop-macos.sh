#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Creates native macOS Desktop .app launchers for iDroid:
#   - ~/Desktop/iDroid.app        (launch iOS with Apple Silicon GPU, or focus existing window)
#   - ~/Desktop/停止 iDroid.app    (stop iOS and gpu-host cleanly)
#
# Usage:
#   scripts/install-desktop-macos.sh [dest_dir]   # default: ~/Desktop
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HOME/Desktop}"
BOOT_SCRIPT="$REPO/scripts/boot-macos.sh"
GPU_HOST="$REPO/build/macos/gpu/bin/gpu-host"
IKERNEL="$REPO/build/macos/ikernel"
LOGO_SVG="$REPO/assets/idroid-logo.svg"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "This script only runs on macOS." >&2
  exit 1
fi
if [ ! -f "$BOOT_SCRIPT" ]; then
  echo "Missing $BOOT_SCRIPT" >&2
  exit 1
fi
if [ ! -f "$LOGO_SVG" ]; then
  echo "Missing $LOGO_SVG" >&2
  exit 1
fi

mkdir -p "$DEST"
TMP="$(mktemp -d /tmp/idroid-desktop.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

# Extract the inner robot+apple <g ...>...</g> drawing from assets/idroid-logo.svg
# and compose macOS squircle-proportioned 1024x1024 SVGs for Start and Stop icons.
python3 - "$LOGO_SVG" "$TMP/icon-start.svg" "$TMP/icon-stop.svg" <<'PYEOF'
import re, sys

src, out_start, out_stop = sys.argv[1], sys.argv[2], sys.argv[3]
svg = open(src, "r", encoding="utf-8").read()
m = re.search(r"(<g transform=\"translate\(0 38\)\">.*</g>)", svg, re.S)
if not m:
    raise SystemExit("Failed to extract logo artwork from " + src)
artwork = m.group(1)

# macOS Big Sur+ icon grid: ~824x824 rounded square centered in 1024x1024 canvas
base_head = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1C1C1E"/>
      <stop offset="100%" stop-color="#050507"/>
    </linearGradient>
    <filter id="shadow" x="-10%" y="-10%" width="120%" height="125%">
      <feDropShadow dx="0" dy="18" stdDeviation="20" flood-color="#000000" flood-opacity="0.38"/>
    </filter>
  </defs>
  <rect x="100" y="100" width="824" height="824" rx="185" fill="url(#bg)" filter="url(#shadow)"/>
  <rect x="103" y="103" width="818" height="818" rx="182" fill="none" stroke="#FFFFFF" stroke-opacity="0.10" stroke-width="6"/>
  <g transform="translate(512 512) scale(2.02)">
"""

base_tail = """
  </g>
</svg>
"""

stop_badge = """
  </g>
  <g filter="url(#shadow)">
    <circle cx="776" cy="776" r="146" fill="#FF3B30" stroke="#FFFFFF" stroke-width="20"/>
    <rect x="720" y="720" width="112" height="112" rx="22" fill="#FFFFFF"/>
  </g>
</svg>
"""

open(out_start, "w", encoding="utf-8").write(base_head + artwork + base_tail)
open(out_stop, "w", encoding="utf-8").write(base_head + artwork + stop_badge)
PYEOF

make_icns() {
  local svg_path="$1"
  local out_icns="$2"
  local render_dir="$TMP/render_$(basename "$svg_path" .svg)"
  local iconset="$TMP/$(basename "$svg_path" .svg).iconset"
  mkdir -p "$render_dir" "$iconset"

  local png1024="$render_dir/master.png"
  if command -v rsvg-convert >/dev/null 2>&1; then
    rsvg-convert -w 1024 -h 1024 "$svg_path" -o "$png1024"
  else
    qlmanage -t -s 1024 -o "$render_dir" "$svg_path" >/dev/null 2>&1
    mv "$render_dir/$(basename "$svg_path").png" "$png1024"
  fi

  for sz in 16 32 128 256 512; do
    sips -z "$sz" "$sz" "$png1024" --out "$iconset/icon_${sz}x${sz}.png" >/dev/null
    local sz2=$((sz * 2))
    sips -z "$sz2" "$sz2" "$png1024" --out "$iconset/icon_${sz}x${sz}@2x.png" >/dev/null
  done
  iconutil -c icns "$iconset" -o "$out_icns"
}

echo "==> Generating macOS app icons from assets/idroid-logo.svg..."
make_icns "$TMP/icon-start.svg" "$TMP/StartIcon.icns"
make_icns "$TMP/icon-stop.svg" "$TMP/StopIcon.icns"

# Objective-C supervisor launcher for iDroid.app.
# Stays alive as an invisible LSUIElement AppKit process while gpu-host runs so macOS
# launchd keeps gpu-host and ikernel alive, double-clicking iDroid.app again focuses the
# existing window, and closing the display window cleanly shuts down ikernel.
cat > "$TMP/idroid_launcher.m" <<'EOF'
#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <libproc.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static pid_t find_running_pid(const char *target_path) {
  int count = proc_listallpids(NULL, 0);
  if (count <= 0) return -1;
  int cap = count + 64;
  pid_t *pids = (pid_t *)malloc((size_t)cap * sizeof(pid_t));
  if (!pids) return -1;
  int actual = proc_listallpids(pids, (int)((size_t)cap * sizeof(pid_t)));
  if (actual > cap) actual = cap;
  pid_t found = -1;
  char pathbuf[PROC_PIDPATHINFO_MAXSIZE];
  for (int i = 0; i < actual; ++i) {
    if (pids[i] <= 1) continue;
    int len = proc_pidpath(pids[i], pathbuf, sizeof(pathbuf));
    if (len > 0 && strcmp(pathbuf, target_path) == 0) {
      found = pids[i];
      break;
    }
  }
  free(pids);
  return found;
}

static void post_notification(const char *title, const char *body) {
  @autoreleasepool {
    NSString *script = [NSString
        stringWithFormat:@"display notification \"%@\" with title \"%@\"",
                         [[NSString stringWithUTF8String:body]
                             stringByReplacingOccurrencesOfString:@"\""
                                                       withString:@"\\\""],
                         [[NSString stringWithUTF8String:title]
                             stringByReplacingOccurrencesOfString:@"\""
                                                       withString:@"\\\""]];
    NSTask *t = [[NSTask alloc] init];
    t.executableURL = [NSURL fileURLWithPath:@"/usr/bin/osascript"];
    t.arguments = @[ @"-e", script ];
    t.standardOutput = [NSFileHandle fileHandleWithNullDevice];
    t.standardError = [NSFileHandle fileHandleWithNullDevice];
    @try {
      [t launchAndReturnError:nil];
    } @catch (NSException *ignored) {
    }
  }
}

static bool activate_pid(pid_t pid) {
  if (pid <= 1) return false;
  NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
  if (!app) return false;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  return [app activateWithOptions:(NSApplicationActivateAllWindows |
                                   NSApplicationActivateIgnoringOtherApps)];
#pragma clang diagnostic pop
}

static void run_stop_script(void) {
  @autoreleasepool {
    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/bin/bash"];
    task.arguments = @[ @IDROID_BOOT_SCRIPT, @"stop" ];
    NSMutableDictionary *env =
        [NSMutableDictionary dictionaryWithDictionary:NSProcessInfo.processInfo.environment];
    env[@"PATH"] = @"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    task.environment = env;
    task.standardOutput = [NSFileHandle fileHandleWithNullDevice];
    task.standardError = [NSFileHandle fileHandleWithNullDevice];
    task.standardInput = [NSFileHandle fileHandleWithNullDevice];
    if ([task launchAndReturnError:nil]) {
      [task waitUntilExit];
    }
  }
}

@interface IDroidAppDelegate : NSObject <NSApplicationDelegate>
@property(nonatomic) pid_t hostPid;
@property(nonatomic) pid_t ikPid;
@property(nonatomic) BOOL ownsSession;
@property(nonatomic, strong) dispatch_source_t hostExitSource;
@end

@implementation IDroidAppDelegate

- (void)showErrorAndTerminate:(NSString *)detail {
  [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  [NSApp activateIgnoringOtherApps:YES];
#pragma clang diagnostic pop
  NSAlert *alert = [[NSAlert alloc] init];
  alert.alertStyle = NSAlertStyleCritical;
  alert.messageText = @"iDroid 启动失败";
  alert.informativeText =
      detail.length > 0 ? detail : @"请查看 ~/iDroid/work/gpu-host.log 与 boot.log";
  [alert addButtonWithTitle:@"好"];
  [alert runModal];
  [NSApp terminate:nil];
}

- (void)watchHostExit:(pid_t)pid {
  if (pid <= 1) {
    [NSApp terminate:nil];
    return;
  }
  dispatch_source_t src =
      dispatch_source_create(DISPATCH_SOURCE_TYPE_PROC, (uintptr_t)pid, DISPATCH_PROC_EXIT,
                             dispatch_get_main_queue());
  self.hostExitSource = src;
  __weak typeof(self) weakSelf = self;
  dispatch_source_set_event_handler(src, ^{
    dispatch_source_cancel(src);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(200 * NSEC_PER_MSEC)),
                   dispatch_get_main_queue(), ^{
                     __strong typeof(weakSelf) strongSelf = weakSelf;
                     if (!strongSelf) return;
                     if (strongSelf.ownsSession && strongSelf.ikPid > 1 &&
                         kill(strongSelf.ikPid, 0) == 0 &&
                         find_running_pid(IDROID_GPU_HOST_PATH) <= 0) {
                       run_stop_script();
                     }
                     strongSelf.ownsSession = NO;
                     [NSApp terminate:nil];
                   });
  });
  dispatch_resume(src);

  // Guard against race where host_pid already exited before dispatch_source_create.
  if (kill(pid, 0) != 0) {
    dispatch_source_cancel(src);
    self.ownsSession = NO;
    [NSApp terminate:nil];
  }
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
  (void)notification;
  pid_t existing_gpu = find_running_pid(IDROID_GPU_HOST_PATH);
  pid_t existing_ik = find_running_pid(IDROID_IKERNEL_PATH);
  if (existing_gpu > 0 && existing_ik > 0) {
    activate_pid(existing_gpu);
    [NSApp terminate:nil];
    return;
  }

  dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/bin/bash"];
    task.arguments = @[ @IDROID_BOOT_SCRIPT ];

    NSMutableDictionary *env =
        [NSMutableDictionary dictionaryWithDictionary:NSProcessInfo.processInfo.environment];
    env[@"PATH"] = @"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    task.environment = env;

    NSPipe *pipe = [NSPipe pipe];
    task.standardOutput = pipe;
    task.standardError = pipe;
    task.standardInput = [NSFileHandle fileHandleWithNullDevice];

    NSError *err = nil;
    if (![task launchAndReturnError:&err]) {
      NSString *msg = err.localizedDescription ?: @"无法执行 boot-macos.sh";
      dispatch_async(dispatch_get_main_queue(), ^{
        [self showErrorAndTerminate:msg];
      });
      return;
    }

    NSData *outData = [[pipe fileHandleForReading] readDataToEndOfFile];
    [task waitUntilExit];
    NSString *outStr = [[NSString alloc] initWithData:outData encoding:NSUTF8StringEncoding] ?: @"";

    if (task.terminationStatus != 0) {
      dispatch_async(dispatch_get_main_queue(), ^{
        [self showErrorAndTerminate:outStr];
      });
      return;
    }

    int ik_pid = -1, host_pid = -1;
    const char *cstr = outStr.UTF8String;
    if (cstr) {
      const char *p = strstr(cstr, "ikernel pid ");
      if (p) sscanf(p, "ikernel pid %d, gpu-host pid %d", &ik_pid, &host_pid);
    }
    if (host_pid <= 1) host_pid = (int)find_running_pid(IDROID_GPU_HOST_PATH);
    if (ik_pid <= 1) ik_pid = (int)find_running_pid(IDROID_IKERNEL_PATH);

    post_notification("iDroid",
                      "iOS 27.2.1 正在通过 Apple Silicon GPU 启动（约 30 秒进入主屏幕）");

    for (int i = 0; i < 30; ++i) {
      if (activate_pid((pid_t)host_pid)) break;
      usleep(100000);
    }

    dispatch_async(dispatch_get_main_queue(), ^{
      self.hostPid = (pid_t)host_pid;
      self.ikPid = (pid_t)ik_pid;
      self.ownsSession = YES;
      [self watchHostExit:self.hostPid];
    });
  });
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)flag {
  (void)sender;
  (void)flag;
  pid_t pid = self.hostPid > 1 ? self.hostPid : find_running_pid(IDROID_GPU_HOST_PATH);
  if (pid > 1) activate_pid(pid);
  return YES;
}

- (void)applicationWillTerminate:(NSNotification *)notification {
  (void)notification;
  if (self.ownsSession && self.ikPid > 1 && kill(self.ikPid, 0) == 0) {
    run_stop_script();
  }
}

@end

int main(int argc, const char *argv[]) {
  (void)argc;
  (void)argv;
  @autoreleasepool {
    NSApplication *app = [NSApplication sharedApplication];
    IDroidAppDelegate *delegate = [[IDroidAppDelegate alloc] init];
    app.delegate = delegate;
    [app run];
  }
  return 0;
}
EOF

# Objective-C launcher for 停止 iDroid.app
cat > "$TMP/idroid_stop.m" <<'EOF'
#import <Foundation/Foundation.h>
#include <libproc.h>
#include <stdlib.h>
#include <string.h>

static bool is_running(const char *target_path) {
  int count = proc_listallpids(NULL, 0);
  if (count <= 0) return false;
  int cap = count + 64;
  pid_t *pids = (pid_t *)malloc((size_t)cap * sizeof(pid_t));
  if (!pids) return false;
  int actual = proc_listallpids(pids, (int)((size_t)cap * sizeof(pid_t)));
  if (actual > cap) actual = cap;
  bool found = false;
  char pathbuf[PROC_PIDPATHINFO_MAXSIZE];
  for (int i = 0; i < actual; ++i) {
    if (pids[i] <= 1) continue;
    int len = proc_pidpath(pids[i], pathbuf, sizeof(pathbuf));
    if (len > 0 && strcmp(pathbuf, target_path) == 0) {
      found = true;
      break;
    }
  }
  free(pids);
  return found;
}

static void post_notification(const char *title, const char *body) {
  NSString *script =
      [NSString stringWithFormat:@"display notification \"%s\" with title \"%s\"", body, title];
  NSTask *t = [[NSTask alloc] init];
  t.executableURL = [NSURL fileURLWithPath:@"/usr/bin/osascript"];
  t.arguments = @[ @"-e", script ];
  t.standardOutput = [NSFileHandle fileHandleWithNullDevice];
  t.standardError = [NSFileHandle fileHandleWithNullDevice];
  @try {
    if ([t launchAndReturnError:nil]) {
      [t waitUntilExit];
    }
  } @catch (NSException *ignored) {
  }
}

int main(void) {
  @autoreleasepool {
    bool running = is_running(IDROID_GPU_HOST_PATH) || is_running(IDROID_IKERNEL_PATH);

    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:@"/bin/bash"];
    task.arguments = @[ @IDROID_BOOT_SCRIPT, @"stop" ];
    NSMutableDictionary *env =
        [NSMutableDictionary dictionaryWithDictionary:NSProcessInfo.processInfo.environment];
    env[@"PATH"] = @"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";
    task.environment = env;
    task.standardOutput = [NSFileHandle fileHandleWithNullDevice];
    task.standardError = [NSFileHandle fileHandleWithNullDevice];
    task.standardInput = [NSFileHandle fileHandleWithNullDevice];
    if ([task launchAndReturnError:nil]) {
      [task waitUntilExit];
    }

    if (running) {
      post_notification("iDroid", "iOS 与 GPU 进程已全部停止");
    } else {
      post_notification("iDroid", "iDroid 当前未在运行");
    }
  }
  return 0;
}
EOF

START_APP="$DEST/iDroid.app"
STOP_APP="$DEST/停止 iDroid.app"

rm -rf "$START_APP" "$STOP_APP"
mkdir -p "$START_APP/Contents/MacOS" "$START_APP/Contents/Resources"
mkdir -p "$STOP_APP/Contents/MacOS" "$STOP_APP/Contents/Resources"

cp "$TMP/StartIcon.icns" "$START_APP/Contents/Resources/AppIcon.icns"
cp "$TMP/StopIcon.icns" "$STOP_APP/Contents/Resources/AppIcon.icns"

echo "==> Compiling native macOS launcher bundles..."
/usr/bin/clang -O2 -fobjc-arc -Wall -Wextra \
  -DIDROID_BOOT_SCRIPT="\"$BOOT_SCRIPT\"" \
  -DIDROID_GPU_HOST_PATH="\"$GPU_HOST\"" \
  -DIDROID_IKERNEL_PATH="\"$IKERNEL\"" \
  -framework Foundation -framework AppKit \
  "$TMP/idroid_launcher.m" -o "$START_APP/Contents/MacOS/iDroid"

/usr/bin/clang -O2 -fobjc-arc -Wall -Wextra \
  -DIDROID_BOOT_SCRIPT="\"$BOOT_SCRIPT\"" \
  -DIDROID_GPU_HOST_PATH="\"$GPU_HOST\"" \
  -DIDROID_IKERNEL_PATH="\"$IKERNEL\"" \
  -framework Foundation \
  "$TMP/idroid_stop.m" -o "$STOP_APP/Contents/MacOS/StopiDroid"

cat > "$START_APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>iDroid</string>
  <key>CFBundleDisplayName</key>
  <string>iDroid</string>
  <key>CFBundleIdentifier</key>
  <string>io.idroid.macos.launcher</string>
  <key>CFBundleExecutable</key>
  <string>iDroid</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

cat > "$STOP_APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>停止 iDroid</string>
  <key>CFBundleDisplayName</key>
  <string>停止 iDroid</string>
  <key>CFBundleIdentifier</key>
  <string>io.idroid.macos.stop</string>
  <key>CFBundleExecutable</key>
  <string>StopiDroid</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

xattr -cr "$START_APP" "$STOP_APP" 2>/dev/null || true
codesign --force --deep --sign - "$START_APP"
codesign --force --deep --sign - "$STOP_APP"
touch "$START_APP" "$STOP_APP"

LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
if [ -x "$LSREGISTER" ]; then
  "$LSREGISTER" -f "$START_APP" "$STOP_APP" >/dev/null 2>&1 || true
fi

echo "==> Installed Desktop launchers:"
echo "    $START_APP"
echo "    $STOP_APP"
