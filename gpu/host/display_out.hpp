// SPDX-License-Identifier: GPL-3.0-or-later

// The host's end of the display link (kernel/display_link.h): the window the library presents
// the panel's pictures into, and each picture's way to the app as the buffer it was drawn in.
//
// The window is an AImageReader's: a buffer queue this process consumes. The library's swapchain
// on it gives each presented frame as an image whose AHardwareBuffer goes to the app, which
// sets it on its panel layer and says when it is off the screen; then the image goes back to
// the queue. Nothing reads or copies a pixel here.
//
// The app listens on a socket this process (adb's shell user) may not connect to, so a relay
// run as the app's user carries the packets: `relay` is its command line, to which the number
// of the inherited socket is appended.
#pragma once
#ifdef __APPLE__

#include <CoreFoundation/CoreFoundation.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "reims_vgpu.h"

// Native macOS display output: reims-vgpu presents directly into an AppKit/CAMetalLayer window
// via KosmicKrisp Vulkan, and this class bridges pointer/key events to ikernel's panel link
// (127.0.0.1:panel_port) while tracking present completions so gpu-host avoids CPU frame copies.
class DisplayOut {
 public:
  explicit DisplayOut(void (*say)(const char* fmt, ...)) : say_(say) {}

  bool start(uint32_t width, uint32_t height, int panel_port) {
    width_ = width;
    height_ = height;
    panel_port_ = panel_port;

    // RvgWindowConfig sizes are in host screen points; halve Retina phone pixel dimensions so
    // the window opens at 1:1 on Retina displays and auto-fits smaller desktop monitors cleanly.
    uint32_t pt_w = width;
    uint32_t pt_h = height;
    if (pt_h > 1200) {
      pt_w = std::max<uint32_t>(160, pt_w / 2);
      pt_h = std::max<uint32_t>(160, pt_h / 2);
    }

    win_cb_ = {};
    win_cb_.struct_size = sizeof(win_cb_);
    win_cb_.ctx = this;
    win_cb_.pointer = &DisplayOut::on_pointer;
    win_cb_.key = &DisplayOut::on_key;
    win_cb_.close = &DisplayOut::on_close;
    win_cb_.scroll = &DisplayOut::on_scroll;

    win_cfg_ = {};
    win_cfg_.struct_size = sizeof(win_cfg_);
    win_cfg_.callbacks = &win_cb_;
    win_cfg_.mode_width = static_cast<uint16_t>(pt_w);
    win_cfg_.mode_height = static_cast<uint16_t>(pt_h);

    if (pipe(wake_pipe_) == 0) {
      for (int i = 0; i < 2; ++i) {
        fcntl(wake_pipe_[i], F_SETFD, FD_CLOEXEC);
        int fl = fcntl(wake_pipe_[i], F_GETFL, 0);
        if (fl >= 0) fcntl(wake_pipe_[i], F_SETFL, fl | O_NONBLOCK);
      }
    }
    if (panel_port_ > 0) std::thread([this] { input_loop(); }).detach();
    return true;
  }

  const RvgWindowConfig* window_config() const { return &win_cfg_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }

  bool showing() { return !closed_.load(std::memory_order_relaxed); }

  uint64_t drawn() {
    std::lock_guard<std::mutex> hold(lock_);
    return drawn_;
  }

  bool wait_drawn(uint64_t before, int ms) {
    std::unique_lock<std::mutex> hold(lock_);
    return drawn_changed_.wait_for(hold, std::chrono::milliseconds(ms), [&] { return drawn_ > before; });
  }

  void note_presented() {
    std::lock_guard<std::mutex> hold(lock_);
    ++presented_;
  }

  // Called by Host::present_answered when RGFX_CMD_PRESENT_SURFACE succeeds on macOS.
  void note_drawn() {
    std::lock_guard<std::mutex> hold(lock_);
    ++drawn_;
    ++frames_;
    drawn_changed_.notify_all();
    const double t = now();
    if (!since_) since_ = t;
    if (t - since_ >= 1.0) {
      say_("the display: %u frames shown in %.2f s (%u presents asked)", frames_, t - since_, presented_);
      since_ = t;
      frames_ = presented_ = 0;
    }
  }

 private:
  using Packet = std::array<uint8_t, 20>;
  static constexpr uint32_t kTouchMagic = 0x43544449;       // 'IDTC'
  static constexpr uint32_t kKeyMagic = 0x594b4449;         // 'IDKY'
  static constexpr uint32_t kTimeMagic = 0x4d544449;        // 'IDTM'
  static constexpr uint32_t kNoPicturesMagic = 0x504e4449;  // 'IDNP'

  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  static uint64_t mono_ns() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
  }

  void wake_input() {
    if (wake_pipe_[1] >= 0) {
      char b = 1;
      (void)!write(wake_pipe_[1], &b, 1);
    }
  }

  void enqueue_locked(const Packet& p) {
    if (queue_.size() >= 512) queue_.pop_front();
    queue_.push_back(p);
  }

  void enqueue(const Packet& p) {
    {
      std::lock_guard<std::mutex> hold(input_lock_);
      enqueue_locked(p);
    }
    wake_input();
  }

  void enqueue_touch_locked(uint32_t finger, uint32_t phase, float fx, float fy) {
    Packet tm{};
    const uint32_t tmagic = kTimeMagic;
    const uint64_t ns = mono_ns();
    memcpy(tm.data(), &tmagic, 4);
    memcpy(tm.data() + 4, &ns, 8);
    enqueue_locked(tm);

    Packet tc{};
    const uint32_t hdr[3] = {kTouchMagic, finger, phase};
    memcpy(tc.data(), hdr, sizeof(hdr));
    memcpy(tc.data() + 12, &fx, 4);
    memcpy(tc.data() + 16, &fy, 4);
    enqueue_locked(tc);
  }

  void pinch_points(float cx, float cy, float r, float& x0, float& y0, float& x1, float& y1) const {
    const float aspect = width_ > 0 ? static_cast<float>(height_) / static_cast<float>(width_) : 2.164f;
    constexpr float kDiag = 0.70710678f;
    const float dx = r * kDiag;
    const float dy = r * kDiag / aspect;
    x0 = std::clamp(cx - dx, 0.04f, 0.96f);
    y0 = std::clamp(cy - dy, 0.04f, 0.96f);
    x1 = std::clamp(cx + dx, 0.04f, 0.96f);
    y1 = std::clamp(cy + dy, 0.04f, 0.96f);
  }

  void cancel_pinch_locked() {
    if (pinch_.fingers_down) {
      float x0, y0, x1, y1;
      pinch_points(pinch_.cx, pinch_.cy, pinch_.r_cur, x0, y0, x1, y1);
      enqueue_touch_locked(1u, 2u, x1, y1);
      enqueue_touch_locked(0u, 2u, x0, y0);
    }
    pinch_ = {};
  }

  // Advances any active scroll-wheel pinch gesture at ~60 Hz. Returns true while active.
  bool step_pinch_locked() {
    if (!pinch_.active) return false;
    const uint64_t now = mono_ns();
    constexpr uint64_t kFrameNs = 14000000ull;   // ~60 Hz cadence
    constexpr uint64_t kIdleLiftNs = 200000000ull;
    if (now - pinch_.last_step_ns < kFrameNs) return true;
    pinch_.last_step_ns = now;

    if (pinch_.reclutch_wait) {
      const bool zoom_in = pinch_.r_target > pinch_.r_cur;
      const float r_start = zoom_in ? std::min(0.14f, pinch_.max_r * 0.45f)
                                    : std::clamp(0.36f, pinch_.min_r * 2.0f, pinch_.max_r * 0.92f);
      const float ratio = pinch_.r_target / std::max(pinch_.r_cur, 0.01f);
      pinch_.r_cur = r_start;
      pinch_.r_target = std::clamp(r_start * ratio, pinch_.min_r * 0.25f, pinch_.max_r * 4.0f);
      pinch_.reclutch_wait = false;
      pinch_.fingers_down = true;
      float x0, y0, x1, y1;
      pinch_points(pinch_.cx, pinch_.cy, r_start, x0, y0, x1, y1);
      enqueue_touch_locked(0u, 0u, x0, y0);
      enqueue_touch_locked(1u, 0u, x1, y1);
      return true;
    }

    const float clamped = std::clamp(pinch_.r_target, pinch_.min_r, pinch_.max_r);
    const float diff = clamped - pinch_.r_cur;
    if (std::fabs(diff) >= 0.002f) {
      float step = diff * 0.35f;
      if (std::fabs(step) < 0.008f) {
        step = (diff > 0.f ? 1.f : -1.f) * std::min(std::fabs(diff), 0.008f);
      }
      pinch_.r_cur += step;
      float x0, y0, x1, y1;
      pinch_points(pinch_.cx, pinch_.cy, pinch_.r_cur, x0, y0, x1, y1);
      enqueue_touch_locked(0u, 1u, x0, y0);
      enqueue_touch_locked(1u, 1u, x1, y1);
      return true;
    }

    // Re-clutch smoothly when the user keeps scrolling beyond max/min finger span.
    if (pinch_.r_target > pinch_.max_r * 1.03f || pinch_.r_target < pinch_.min_r * 0.97f) {
      float x0, y0, x1, y1;
      pinch_points(pinch_.cx, pinch_.cy, pinch_.r_cur, x0, y0, x1, y1);
      enqueue_touch_locked(1u, 2u, x1, y1);
      enqueue_touch_locked(0u, 2u, x0, y0);
      pinch_.fingers_down = false;
      pinch_.reclutch_wait = true;
      return true;
    }

    if (pinch_.end_requested || now - pinch_.last_scroll_ns >= kIdleLiftNs) {
      cancel_pinch_locked();
      return false;
    }
    return true;
  }

  // Runs on the macOS AppKit main thread: must never block.
  static void on_pointer(void* ctx, uint16_t x, uint16_t y, uint16_t width, uint16_t height, uint32_t buttons) {
    auto* self = static_cast<DisplayOut*>(ctx);
    float fx = width > 1 ? static_cast<float>(x) / static_cast<float>(width - 1) : 0.5f;
    float fy = height > 1 ? static_cast<float>(y) / static_cast<float>(height - 1) : 0.5f;
    fx = std::clamp(fx, 0.f, 1.f);
    fy = std::clamp(fy, 0.f, 1.f);
    self->last_fx_ = fx;
    self->last_fy_ = fy;

    const bool now_down = (buttons & RVG_WINDOW_BUTTON_LEFT) != 0;
    if (!self->down_ && !now_down) return;
    const uint32_t phase = !self->down_ ? 0u : (now_down ? 1u : 2u);
    const bool starting = !self->down_ && now_down;
    self->down_ = now_down;

    {
      std::lock_guard<std::mutex> hold(self->input_lock_);
      if (starting && self->pinch_.active) self->cancel_pinch_locked();
      self->enqueue_touch_locked(0u, phase, fx, fy);
    }
    self->wake_input();
  }

  // Runs on the macOS AppKit main thread: translates wheel/trackpad scroll into a smooth
  // two-finger pinch-to-zoom gesture centered around the cursor.
  static void on_scroll(void* ctx, const RvgWindowScroll* scroll) {
    if (!scroll) return;
    auto* self = static_cast<DisplayOut*>(ctx);
    if (self->down_) return;
    if (scroll->momentum != RVG_WINDOW_SCROLL_MOMENTUM_NONE) return;

    if (scroll->phase == RVG_WINDOW_SCROLL_PHASE_ENDED ||
        scroll->phase == RVG_WINDOW_SCROLL_PHASE_CANCELLED) {
      {
        std::lock_guard<std::mutex> hold(self->input_lock_);
        if (self->pinch_.active) self->pinch_.end_requested = true;
      }
      self->wake_input();
      return;
    }

    float unit = 0.f;
    if (scroll->phase == RVG_WINDOW_SCROLL_PHASE_NONE && scroll->notches_dy != 0) {
      unit = std::clamp(static_cast<float>(scroll->notches_dy), -4.f, 4.f);
    } else if (scroll->dy != 0) {
      unit = std::clamp(static_cast<float>(scroll->dy) / (256.f * 30.f), -3.f, 3.f);
    } else if (scroll->notches_dy != 0) {
      unit = std::clamp(static_cast<float>(scroll->notches_dy), -4.f, 4.f);
    }
    if (std::fabs(unit) < 1e-4f) return;

    const float scale_mul = std::exp(0.32f * unit);
    const uint64_t now = mono_ns();
    {
      std::lock_guard<std::mutex> hold(self->input_lock_);
      if (!self->pinch_.active) {
        const float cx = std::clamp(self->last_fx_, 0.18f, 0.82f);
        const float cy = std::clamp(self->last_fy_, 0.18f, 0.82f);
        const float aspect =
            self->width_ > 0 ? static_cast<float>(self->height_) / static_cast<float>(self->width_) : 2.164f;
        constexpr float kDiag = 0.70710678f;
        const float max_rx = std::min(cx - 0.06f, 0.94f - cx) / kDiag;
        const float max_ry = std::min(cy - 0.06f, 0.94f - cy) * aspect / kDiag;
        const float max_r = std::clamp(std::min(max_rx, max_ry), 0.18f, 0.46f);
        const float min_r = 0.07f;
        const float r_start = unit > 0.f ? std::min(0.14f, max_r * 0.45f)
                                         : std::clamp(0.36f, min_r * 2.0f, max_r * 0.92f);
        self->pinch_.active = true;
        self->pinch_.fingers_down = true;
        self->pinch_.reclutch_wait = false;
        self->pinch_.end_requested = false;
        self->pinch_.cx = cx;
        self->pinch_.cy = cy;
        self->pinch_.min_r = min_r;
        self->pinch_.max_r = max_r;
        self->pinch_.r_cur = r_start;
        self->pinch_.r_target = std::clamp(r_start * scale_mul, min_r * 0.25f, max_r * 4.0f);
        self->pinch_.last_scroll_ns = now;
        self->pinch_.last_step_ns = now;
        float x0, y0, x1, y1;
        self->pinch_points(cx, cy, r_start, x0, y0, x1, y1);
        self->enqueue_touch_locked(0u, 0u, x0, y0);
        self->enqueue_touch_locked(1u, 0u, x1, y1);
      } else {
        self->pinch_.end_requested = false;
        self->pinch_.last_scroll_ns = now;
        self->pinch_.r_target =
            std::clamp(self->pinch_.r_target * scale_mul, self->pinch_.min_r * 0.25f, self->pinch_.max_r * 4.0f);
      }
    }
    self->wake_input();
  }

  // Runs on the macOS AppKit main thread: must never block.
  static void on_key(void* ctx, uint16_t usage, bool down) {
    auto* self = static_cast<DisplayOut*>(ctx);
    uint32_t page = 0x07u;
    uint32_t mapped = usage;
    // Function keys F1-F4 map to iOS hardware buttons (Home, Side/Power, Vol-, Vol+).
    if (usage == 0x3Au) {
      page = 0x0Cu;
      mapped = 0x40u;  // Home / Menu
    } else if (usage == 0x3Bu) {
      page = 0x0Cu;
      mapped = 0x30u;  // Power / Side button
    } else if (usage == 0x3Cu) {
      page = 0x0Cu;
      mapped = 0xEAu;  // Volume Down
    } else if (usage == 0x3Du) {
      page = 0x0Cu;
      mapped = 0xE9u;  // Volume Up
    }
    Packet ky{};
    const uint32_t words[5] = {kKeyMagic, page, mapped, down ? 1u : 0u, 0u};
    memcpy(ky.data(), words, sizeof(words));
    self->enqueue(ky);
  }

  static void on_close(void* ctx) {
    auto* self = static_cast<DisplayOut*>(ctx);
    self->closed_.store(true, std::memory_order_relaxed);
    self->say_("the display: window closed");
    _exit(0);
  }

  static bool write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    while (n) {
      ssize_t w = send(fd, p, n, 0);
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) return false;
      p += w;
      n -= static_cast<size_t>(w);
    }
    return true;
  }

  void input_loop() {
    uint8_t drain[65536];
    for (;;) {
      int fd = socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        continue;
      }
      fcntl(fd, F_SETFD, FD_CLOEXEC);
      int one = 1;
      setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      sockaddr_in sa{};
      sa.sin_family = AF_INET;
      sa.sin_port = htons(static_cast<uint16_t>(panel_port_));
      sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      if (connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0) {
        close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        continue;
      }
      // Tell ikernel we render GPU frames directly so it skips CPU frame scans for us.
      const uint32_t np[5] = {kNoPicturesMagic, 1u, 0u, 0u, 0u};
      if (!write_all(fd, np, sizeof(np))) {
        close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        continue;
      }
      say_("the display: input connected to 127.0.0.1:%d", panel_port_);
      for (;;) {
        std::deque<Packet> batch;
        bool pinch_busy = false;
        {
          std::lock_guard<std::mutex> hold(input_lock_);
          pinch_busy = step_pinch_locked();
          batch.swap(queue_);
        }
        bool ok = true;
        for (const Packet& p : batch) {
          if (!write_all(fd, p.data(), p.size())) {
            ok = false;
            break;
          }
        }
        if (!ok) break;
        pollfd pfds[2] = {
            {fd, POLLIN, 0},
            {wake_pipe_[0], POLLIN, 0},
        };
        int nfds = wake_pipe_[0] >= 0 ? 2 : 1;
        int r = poll(pfds, nfds, pinch_busy ? 16 : 250);
        if (r < 0 && errno != EINTR) break;
        if (nfds == 2 && (pfds[1].revents & POLLIN)) {
          char b[64];
          while (read(wake_pipe_[0], b, sizeof(b)) > 0) {}
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
          ssize_t got = recv(fd, drain, sizeof(drain), MSG_DONTWAIT);
          if (got == 0 || (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) break;
        }
      }
      close(fd);
      {
        std::lock_guard<std::mutex> hold(input_lock_);
        pinch_ = {};
        queue_.clear();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
  }

  void (*say_)(const char* fmt, ...);
  uint32_t width_ = 0, height_ = 0;
  int panel_port_ = 27042;
  RvgWindowCallbacks win_cb_ = {};
  RvgWindowConfig win_cfg_ = {};
  int wake_pipe_[2] = {-1, -1};
  std::atomic<bool> closed_{false};

  bool down_ = false;  // main thread only
  float last_fx_ = 0.5f, last_fy_ = 0.5f;  // main thread only
  struct PinchState {
    bool active = false;
    bool fingers_down = false;
    bool reclutch_wait = false;
    bool end_requested = false;
    float cx = 0.5f, cy = 0.5f;
    float min_r = 0.07f, max_r = 0.42f;
    float r_cur = 0.14f, r_target = 0.14f;
    uint64_t last_scroll_ns = 0;
    uint64_t last_step_ns = 0;
  };
  std::mutex input_lock_;
  PinchState pinch_;
  std::deque<Packet> queue_;

  std::mutex lock_;
  std::condition_variable drawn_changed_;
  uint64_t drawn_ = 0;
  double since_ = 0;
  uint32_t frames_ = 0, presented_ = 0;
};

#else  // Android

#include <android/data_space.h>
#include <android/hardware_buffer.h>
#include <android/native_window.h>
#include <media/NdkImageReader.h>
#include <reims_vgpu.h>

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "display_link.h"

class DisplayOut {
 public:
  // `say` writes a line of the host's log.
  explicit DisplayOut(void (*say)(const char* fmt, ...)) : say_(say) {}

  bool start(uint32_t width, uint32_t height, const std::string& relay) {
    width_ = width, height_ = height, relay_ = relay;
    const char* drv = getenv("IDROID_VULKAN_DRIVER_NAME");
    panvk_ = drv && strcmp(drv, "libvulkan_panfrost.so") == 0;
    reader_ = make_reader(&window_);
    if (!reader_) return false;
    std::thread([this] { link_loop(); }).detach();
    return true;
  }

  ANativeWindow* window() const { return window_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }

  // Whether the app shows what is presented now.
  bool showing() {
    std::lock_guard<std::mutex> hold(lock_);
    return link_ >= 0 && showing_ && !retired_;
  }

  // A second's count, for the log: frames sent, and since the start.
  void note_presented() {
    std::lock_guard<std::mutex> hold(lock_);
    ++presented_;
  }

 private:
  // 120 Hz presentation with async release-fence feedback can legitimately keep 5-6 images
  // in flight at once (app/jni/display.c caches up to kBuffers = 16).
  static constexpr int32_t kImages = 8;
  // One ID scheme per link. Android 11 has no AHardwareBuffer_getId.
  using GetId = int (*)(const AHardwareBuffer*, uint64_t*);
  const GetId get_id_ = reinterpret_cast<GetId>(dlsym(RTLD_DEFAULT, "AHardwareBuffer_getId"));

  AImageReader* make_reader(ANativeWindow** window) {
    // On ARM Mali with PanVK over mali_kbase, COMPOSER_OVERLAY selects vendor AFBC/tiled
    // layouts that SurfaceFlinger shows black; linear uncompressed buffers stay zero-copy.
    const uint64_t usage = panvk_
        ? (AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER | AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
           AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN)
        : (AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE | AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY);
    AImageReader* reader = nullptr;
    media_status_t result = AImageReader_newWithUsage(static_cast<int32_t>(width_), static_cast<int32_t>(height_),
                                                      AIMAGE_FORMAT_RGBA_8888, usage, kImages, &reader);
    if (result != AMEDIA_OK || !reader) {
      say_("the display: no image reader (%d)", result);
      return nullptr;
    }
    AImageReader_ImageListener listener = {this, [](void* ctx, AImageReader* source) {
                                             static_cast<DisplayOut*>(ctx)->image_available(source);
                                           }};
    AImageReader_BufferRemovedListener removed = {
        this, [](void* ctx, AImageReader* source, AHardwareBuffer* buffer) {
          static_cast<DisplayOut*>(ctx)->buffer_removed(source, buffer);
        }};
    if (AImageReader_getWindow(reader, window) != AMEDIA_OK || !*window ||
        AImageReader_setImageListener(reader, &listener) != AMEDIA_OK ||
        (!get_id_ && AImageReader_setBufferRemovedListener(reader, &removed) != AMEDIA_OK)) {
      say_("the display: cannot set up the image reader");
      AImageReader_delete(reader);
      return nullptr;
    }
    ANativeWindow_setBuffersDataSpace(*window, ADATASPACE_SRGB);
    return reader;
  }

  // The old images are still acquired. Once the window thread has destroyed its
  // producer, deleting that reader cannot return them to a live swapchain.
  bool replace_reader() {
    ANativeWindow* next_window = nullptr;
    AImageReader* next = make_reader(&next_window);
    if (!next) return false;
    {
      std::lock_guard<std::mutex> hold(lock_);
      next_reader_ = next;
    }
    const bool replaced = rvg_android_replace_native_window(next_window);
    AImageReader* discard = next;
    std::vector<AHardwareBuffer*> drop;
    {
      std::lock_guard<std::mutex> hold(lock_);
      next_reader_ = nullptr;
      if (replaced) {
        discard = reader_;
        reader_ = next;
        held_.clear();  // AImageReader_delete also deletes each acquired image.
        retired_ = false;
      }
      drop = take_fallback_buffers_locked(discard);
    }
    if (!get_id_) AImageReader_setBufferRemovedListener(discard, nullptr);
    release_buffers(drop);
    AImageReader_delete(discard);
    return replaced;
  }

  static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  void reset_counts_locked(double since) {
    since_ = since;
    frames_ = presented_ = released_ = dropped_ = waited_ = 0;
  }

  static void release_buffers(const std::vector<AHardwareBuffer*>& buffers) {
    for (AHardwareBuffer* b : buffers) AHardwareBuffer_release(b);
  }

  std::vector<AHardwareBuffer*> take_fallback_buffers_locked(AImageReader* source) {
    std::vector<AHardwareBuffer*> drop;
    for (auto it = fallback_ids_.begin(); it != fallback_ids_.end();) {
      if (!source || it->first.first == source) {
        sent_.erase(it->second);
        drop.push_back(it->first.second);
        it = fallback_ids_.erase(it);
      } else {
        ++it;
      }
    }
    return drop;
  }

  void buffer_removed(AImageReader* source, AHardwareBuffer* buffer) {
    AHardwareBuffer* release = nullptr;
    {
      std::lock_guard<std::mutex> hold(lock_);
      auto it = fallback_ids_.find({source, buffer});
      if (it != fallback_ids_.end()) {
        sent_.erase(it->second);
        release = it->first.second;
        fallback_ids_.erase(it);
      }
    }
    if (release) AHardwareBuffer_release(release);
  }

  // Without platform IDs, retain each live buffer until its reader removes it or
  // the link ends. A recycled address must never reuse an ID the app may have cached.
  uint64_t buffer_id_locked(AImageReader* source, AHardwareBuffer* buffer) {
    uint64_t id = 0;
    if (get_id_) return get_id_(buffer, &id) == 0 ? id : 0;
    const auto key = std::make_pair(source, buffer);
    auto it = fallback_ids_.find(key);
    if (it != fallback_ids_.end()) return it->second;
    AHardwareBuffer_acquire(buffer);
    id = next_fallback_id_++;
    if (next_fallback_id_ == 0) next_fallback_id_ = 1;
    fallback_ids_.emplace(key, id);
    return id;
  }

  // The reader's thread: a frame the library presented.
  void image_available(AImageReader* source) {
    std::unique_lock<std::mutex> hold(lock_);
    if (source == reader_ && held_.size() == kImages) {
      // SurfaceFlinger may still be scanning out the oldest image.
      ++waited_;
      image_released_.wait(hold, [&] { return held_.size() < kImages || retired_ || source != reader_; });
    }
    // The new producer may draw before the replacement call returns. Drain its
    // frames while there is no link. Never acquire from the retired reader.
    if (source != next_reader_ && (source != reader_ || retired_)) return;
    AImage* image = nullptr;
    int fence = -1;
    media_status_t r = AImageReader_acquireNextImageAsync(source, &image, &fence);
    if (r != AMEDIA_OK || !image) {
      if (++failures_ <= 5) say_("the display: no image of a presented frame (%d)", r);
      return;
    }
    // PanVK's acquire fence is not always signalled cleanly across MediaTek SurfaceFlinger;
    // wait here and publish without a fence only once the fence has signalled.
    if (panvk_ && fence >= 0) {
      pollfd p = {fence, POLLIN, 0};
      int waited;
      do {
        p.revents = 0;
        waited = poll(&p, 1, 200);
      } while (waited < 0 && errno == EINTR);
      if (waited <= 0 || !(p.revents & POLLIN)) {
        if (++failures_ <= 5) say_("the display: PanVK acquire fence did not signal (%d)", waited);
        AImage_deleteAsync(image, fence);
        ++dropped_;
        return;
      }
      close(fence);
      fence = -1;
    }
    AHardwareBuffer* buffer = nullptr;
    if (link_ < 0 || !showing_ || AImage_getHardwareBuffer(image, &buffer) != AMEDIA_OK || !buffer) {
      AImage_deleteAsync(image, fence);
      ++dropped_;
      return;
    }
    const uint64_t id = buffer_id_locked(source, buffer);
    if (!id) {
      // A transient platform error must not mix native and generated IDs.
      if (++failures_ <= 5) say_("the display: cannot get a buffer ID");
      AImage_deleteAsync(image, fence);
      ++dropped_;
      return;
    }
    bool ok = true;
    if (!sent_.count(id)) {
      AHardwareBuffer_Desc d = {};
      AHardwareBuffer_describe(buffer, &d);
      DisplayPacket p = {kDisplayBuffer, static_cast<uint32_t>(id), static_cast<uint32_t>(id >> 32), d.width,
                         d.height};
      ok = send(link_, &p, sizeof p, MSG_NOSIGNAL) == static_cast<ssize_t>(sizeof p) &&
           AHardwareBuffer_sendHandleToUnixSocket(buffer, link_) == 0;
      if (ok) sent_.insert(id);
    }
    const uint32_t seq = ++seq_;
    if (ok) {
      DisplayPacket p = {kDisplayFrame, static_cast<uint32_t>(id), static_cast<uint32_t>(id >> 32), seq,
                         (fence >= 0 ? kDisplayAcquireFence : 0u) |
                             (release_fences_ ? kDisplayReleaseFences : 0u)};
      iovec iov = {&p, sizeof p};
      msghdr msg = {};
      msg.msg_iov = &iov;
      msg.msg_iovlen = 1;
      alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
      if (fence >= 0) {
        msg.msg_control = control;
        msg.msg_controllen = sizeof control;
        cmsghdr* cm = CMSG_FIRSTHDR(&msg);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type = SCM_RIGHTS;
        cm->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cm), &fence, sizeof(int));
      }
      ok = sendmsg(link_, &msg, MSG_NOSIGNAL) == static_cast<ssize_t>(sizeof p);
    }
    if (!ok) {
      // An IDBF header may have arrived without its handle. Restart the packet stream.
      shutdown(link_, SHUT_RDWR);
      AImage_deleteAsync(image, fence);
      ++dropped_;
      return;
    }
    if (fence >= 0) close(fence);
    held_[seq] = image;
    ++frames_;
    const double t = now();
    if (!since_) since_ = t;
    if (t - since_ >= 1.0) {
      say_("the display: %u frames to the app in %.2f s (%u presents asked, %u released, %u dropped, %u waits "
          "for release, %zu held)",
          frames_, t - since_, presented_, released_, dropped_, waited_, held_.size());
      reset_counts_locked(t);
    }
  }

  // The relay, for as long as it lives, again and again: the app may come and go.
  void link_loop() {
    pthread_setname_np(pthread_self(), "display-link");
    for (;;) {
      int sv[2];
      if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv) != 0) {
        say_("the display: no socket pair (%s)", strerror(errno));
        return;
      }
      const std::string command = "exec " + relay_ + " " + std::to_string(sv[1]);
      const pid_t pid = fork();
      if (pid == 0) {
        fcntl(sv[1], F_SETFD, 0);
        for (int fd = 3; fd < 1024; ++fd)
          if (fd != sv[1]) close(fd);
        execl("/system/bin/sh", "sh", "-c", command.c_str(), static_cast<char*>(nullptr));
        _exit(127);
      }
      close(sv[1]);
      if (pid < 0) {
        close(sv[0]);
        say_("the display: no relay (%s)", strerror(errno));
        return;
      }
      {
        std::lock_guard<std::mutex> hold(lock_);
        link_ = sv[0];
      }
      for (;;) {
        DisplayPacket p;
        iovec iov = {&p, sizeof p};
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
        msghdr msg = {};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control;
        msg.msg_controllen = sizeof control;
        ssize_t n;
        do n = recvmsg(sv[0], &msg, MSG_CMSG_CLOEXEC);
        while (n < 0 && errno == EINTR);
        int fence = -1;
        size_t descriptors = 0;
        for (cmsghdr* c = n > 0 ? CMSG_FIRSTHDR(&msg) : nullptr; c; c = CMSG_NXTHDR(&msg, c)) {
          if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) continue;
          const size_t count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
          descriptors += count;
          for (size_t i = 0; i < count; ++i) {
            int fd;
            memcpy(&fd, CMSG_DATA(c) + i * sizeof(int), sizeof fd);
            if (fence < 0) fence = fd;
            else close(fd);
          }
        }
        const bool received = n == static_cast<ssize_t>(sizeof p) && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC));
        const bool released = received && p.magic == kDisplayReleased;
        const bool with_fence = released && p.b == kDisplayReleaseFence;
        if (!received || (released && p.b && !with_fence) || descriptors != static_cast<size_t>(with_fence)) {
          if (fence >= 0) close(fence);
          if (n > 0) say_("the display: incomplete release packet");
          break;
        }
        std::lock_guard<std::mutex> hold(lock_);
        if (released) {
          auto it = held_.find(p.a);
          if (it != held_.end()) {
            AImage_deleteAsync(it->second, fence);
            fence = -1;
            held_.erase(it);
            image_released_.notify_one();
            ++released_;
          }
        } else if (p.magic == kDisplayShowing) {
          // Older APKs can acknowledge a buffer while SurfaceFlinger still uses it.
          const bool compatible = p.c == kDisplayVersion;
          const bool showing = compatible && p.a != 0;
          if (showing != showing_) say_("the display: the app %s", showing ? "shows it" : "has no surface");
          // Losing the layer does not release submitted images. The app can still acknowledge them.
          release_fences_ = compatible && p.b != 0;
          // 重新取得显示层后从首帧开始计时，同一层的重复通知保留当前统计。
          if (showing && !showing_) reset_counts_locked(0);
          showing_ = showing;
        }
        if (fence >= 0) close(fence);
      }
      // Wake any producer send before taking its lock and closing the link.
      shutdown(sv[0], SHUT_RDWR);
      std::vector<AHardwareBuffer*> drop;
      bool retired;
      {
        std::lock_guard<std::mutex> hold(lock_);
        if (showing_) say_("the display: the app is gone");
        link_ = -1;
        showing_ = false;
        release_fences_ = false;
        sent_.clear();
        drop = take_fallback_buffers_locked(nullptr);
        // Keep unresolved images acquired while this producer still owns the queue.
        retired = retired_ = !held_.empty();
        image_released_.notify_one();
      }
      release_buffers(drop);
      close(sv[0]);
      int status = 0;
      pid_t ended;
      do ended = waitpid(pid, &status, 0);
      while (ended < 0 && errno == EINTR);
      // The relay ends with 0 (this end closed) or 3 (the app went); anything else is a relay
      // that cannot run, or run-as refusing the package.
      if (ended < 0) {
        say_("the display: waiting for the relay failed (%s)", strerror(errno));
        return;
      }
      if (!WIFEXITED(status) || (WEXITSTATUS(status) != 0 && WEXITSTATUS(status) != 3)) {
        say_("the display: the relay cannot run (%s: status %#x); frames go the panel link's way", relay_.c_str(),
            status);
        return;
      }
      if (retired && !replace_reader()) {
        say_("the display: cannot replace the retired queue; frames go the panel link's way");
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
  }

  void (*say_)(const char* fmt, ...);
  uint32_t width_ = 0, height_ = 0;
  std::string relay_;
  bool panvk_ = false;
  ANativeWindow* window_ = nullptr;  // initial window, for graphics device creation only

  std::mutex lock_;  // all below
  AImageReader* reader_ = nullptr;
  AImageReader* next_reader_ = nullptr;
  std::condition_variable image_released_;
  int link_ = -1;
  bool showing_ = false;
  bool release_fences_ = false;
  bool retired_ = false;
  std::set<uint64_t> sent_;          // the buffers this link's app knows
  std::map<std::pair<AImageReader*, AHardwareBuffer*>, uint64_t> fallback_ids_;
  uint64_t next_fallback_id_ = 1;
  std::map<uint32_t, AImage*> held_;  // the frames the app has, by sequence
  uint32_t seq_ = 0;
  double since_ = 0;
  uint32_t frames_ = 0, presented_ = 0, released_ = 0, dropped_ = 0, waited_ = 0, failures_ = 0;
};

#endif  // __APPLE__
