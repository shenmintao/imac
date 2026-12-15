// SPDX-License-Identifier: GPL-3.0-or-later

// Host OS portability layer (Linux/Android vs macOS Apple Silicon).
#pragma once

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/xattr.h>
#include <unistd.h>

#ifdef __APPLE__
#include <libkern/OSCacheControl.h>
#include <stdlib.h>
#include <sys/ucontext.h>

extern "C" {
int __ulock_wait(uint32_t operation, void* addr, uint64_t value, uint32_t timeout_us);
int __ulock_wake(uint32_t operation, void* addr, uint64_t wake_value);
ssize_t __getdirentries64(int fd, void* buf, size_t bufsize, off_t* position);
}

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef MSG_CMSG_CLOEXEC
#define MSG_CMSG_CLOEXEC 0
#endif
#ifndef SOCK_CLOEXEC
#define SOCK_CLOEXEC 0
#endif
#ifndef SOCK_NONBLOCK
#define SOCK_NONBLOCK 0
#endif

// Linux futex constants emulated on macOS ulock.
#ifndef FUTEX_WAIT
#define FUTEX_WAIT 0
#define FUTEX_WAKE 1
#define FUTEX_PRIVATE_FLAG 128
#define FUTEX_WAIT_PRIVATE (FUTEX_WAIT | FUTEX_PRIVATE_FLAG)
#define FUTEX_WAKE_PRIVATE (FUTEX_WAKE | FUTEX_PRIVATE_FLAG)
#define FUTEX_WAITERS 0x80000000u
#define FUTEX_TID_MASK 0x3fffffffu
#endif

#else  // Linux / Android
#include <linux/futex.h>
#include <sys/auxv.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <ucontext.h>
#endif

namespace idroid::os {

#ifdef __APPLE__

inline constexpr uint32_t kUlCompareAndWait = 1;
inline constexpr uint32_t kUlCompareAndWaitShared = 3;
inline constexpr uint32_t kUlfWakeAll = 0x00000100u;
inline constexpr uint32_t kUlfNoErrno = 0x01000000u;

// Unique 30-bit thread identifier encoding host PID (high bits) + per-process thread slot (low 10 bits).
// Fits in FUTEX_TID_MASK (30 bits) and lets shm::Lock detect dead owner processes via kill(pid, 0).
inline uint32_t compact_tid() {
  static std::atomic<uint32_t> next_slot{1};
  static thread_local uint32_t cached_pid = 0;
  static thread_local uint32_t cached_slot = 0;
  uint32_t pid = static_cast<uint32_t>(getpid());
  if (cached_pid != pid) {
    cached_pid = pid;
    uint32_t s = next_slot.fetch_add(1, std::memory_order_relaxed) & 0x3ffu;
    if (s == 0) s = 1;
    cached_slot = s;
  }
  return ((pid & 0xfffffu) << 10) | cached_slot;
}

inline int32_t gettid() {
  return static_cast<int32_t>(compact_tid());
}

inline pid_t pid_from_compact_tid(uint32_t tid) {
  return static_cast<pid_t>((tid >> 10) & 0xfffffu);
}

inline long futex(void* addr, int op, int val, const struct timespec* ts = nullptr) {
  const bool is_priv = (op & FUTEX_PRIVATE_FLAG) != 0;
  const int cmd = op & ~FUTEX_PRIVATE_FLAG;
  const uint32_t ul_op = is_priv ? kUlCompareAndWait : kUlCompareAndWaitShared;
  if (cmd == FUTEX_WAIT) {
    uint32_t us = 0;
    if (ts) {
      int64_t total_us = static_cast<int64_t>(ts->tv_sec) * 1000000ll + (ts->tv_nsec + 999) / 1000;
      if (total_us <= 0) total_us = 1;
      if (total_us > static_cast<int64_t>(UINT32_MAX)) total_us = UINT32_MAX;
      us = static_cast<uint32_t>(total_us);
    }
    int r = __ulock_wait(ul_op | kUlfNoErrno, addr, static_cast<uint32_t>(val), us);
    if (r < 0) {
      errno = -r;
      return -1;
    }
    return 0;
  }
  if (cmd == FUTEX_WAKE) {
    uint32_t flags = ul_op | kUlfNoErrno | (val > 1 ? kUlfWakeAll : 0u);
    int r = __ulock_wake(flags, addr, 0);
    if (r == -ENOENT) return 0;
    if (r < 0) {
      errno = -r;
      return -1;
    }
    return 1;
  }
  errno = ENOSYS;
  return -1;
}

inline void get_random(void* buf, size_t len) { arc4random_buf(buf, len); }

// Implemented in os_compat_macos.cpp to avoid pulling <mach/message.h> and <sys/proc.h>
// macros/types into translation units that define guest Darwin constants.
struct VmRegion {
  uint64_t start;
  uint64_t size;
  uint64_t offset;
  int prot;
  bool is_shared;
  bool is_file;
};
uint64_t total_ram();
bool read_self_mem(uint64_t addr, void* out, size_t n);
size_t read_self_mem_partial(uint64_t addr, void* out, size_t n);
bool write_self_mem(uint64_t dst, const void* src, size_t n);
bool vm_remap_self(uint64_t src, uint64_t len, uint64_t dst, bool inherit_share);
bool vm_query_region(uint64_t addr, uint64_t limit, VmRegion* out);
bool process_is_zombie(pid_t pid);
bool process_alive(pid_t pid);
struct Gap { uint64_t lo, hi; };
int vm_reserve_free_gaps(uint64_t lo, uint64_t hi, uint64_t align, uint64_t min_size,
                         Gap* out, int max_out);
uint64_t mach_abs_time();
void timebase_info(uint64_t* numer, uint64_t* denom);
uint64_t timebase_freq();

inline bool fd_path(int fd, char* out, size_t cap) {
  char tmp[PATH_MAX];
  if (fcntl(fd, F_GETPATH, tmp) != 0) return false;
  snprintf(out, cap, "%s", tmp);
  return true;
}

inline void clear_icache(void* lo, size_t len) { sys_icache_invalidate(lo, len); }

inline ssize_t xattr_get(const char* path, const char* name, void* val, size_t sz, bool follow) {
  return ::getxattr(path, name, val, sz, 0, follow ? 0 : XATTR_NOFOLLOW);
}
inline ssize_t xattr_fget(int fd, const char* name, void* val, size_t sz) {
  return ::fgetxattr(fd, name, val, sz, 0, 0);
}
inline int xattr_set(const char* path, const char* name, const void* val, size_t sz, int flags, bool follow) {
  return ::setxattr(path, name, val, sz, 0, flags | (follow ? 0 : XATTR_NOFOLLOW));
}
inline int xattr_fset(int fd, const char* name, const void* val, size_t sz, int flags) {
  return ::fsetxattr(fd, name, val, sz, 0, flags);
}
inline int xattr_remove(const char* path, const char* name, bool follow) {
  return ::removexattr(path, name, follow ? 0 : XATTR_NOFOLLOW);
}
inline int xattr_fremove(int fd, const char* name) {
  return ::fremovexattr(fd, name, 0);
}
inline ssize_t xattr_list(const char* path, char* list, size_t sz, bool follow) {
  return ::listxattr(path, list, sz, follow ? 0 : XATTR_NOFOLLOW);
}
inline ssize_t xattr_flist(int fd, char* list, size_t sz) {
  return ::flistxattr(fd, list, sz, 0);
}

inline void set_cloexec(int fd) {
  if (fd >= 0) fcntl(fd, F_SETFD, FD_CLOEXEC);
}
inline void set_nonblock(int fd) {
  if (fd >= 0) {
    int f = fcntl(fd, F_GETFL, 0);
    if (f >= 0) fcntl(fd, F_SETFL, f | O_NONBLOCK);
  }
}
inline void set_nosigpipe(int fd) {
  int one = 1;
  if (fd >= 0) setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
}

// Framed packet send/recv over AF_UNIX SOCK_STREAM (with optional SCM_RIGHTS fd) to emulate
// Linux SOCK_SEQPACKET cleanly on macOS.
inline bool send_packet(int fd, const iovec* iovs, int niov, int pass_fd = -1) {
  uint32_t total = 0;
  for (int i = 0; i < niov; ++i) total += static_cast<uint32_t>(iovs[i].iov_len);
  iovec all[8];
  if (niov + 1 > 8) return false;
  all[0] = {&total, sizeof(total)};
  for (int i = 0; i < niov; ++i) all[i + 1] = iovs[i];
  msghdr msg{};
  msg.msg_iov = all;
  msg.msg_iovlen = niov + 1;
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
  if (pass_fd >= 0) {
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    cmsghdr* cm = CMSG_FIRSTHDR(&msg);
    cm->cmsg_level = SOL_SOCKET;
    cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));
  }
  size_t need = sizeof(total) + total;
  size_t sent = 0;
  bool sent_cmsg = (pass_fd < 0);
  while (sent < need) {
    // Advance iovs past `sent`
    iovec cur[8];
    int ncur = 0;
    size_t skip = sent;
    for (int i = 0; i < niov + 1; ++i) {
      if (skip >= all[i].iov_len) {
        skip -= all[i].iov_len;
        continue;
      }
      cur[ncur].iov_base = static_cast<uint8_t*>(all[i].iov_base) + skip;
      cur[ncur].iov_len = all[i].iov_len - skip;
      skip = 0;
      ncur++;
    }
    msghdr m{};
    m.msg_iov = cur;
    m.msg_iovlen = ncur;
    if (!sent_cmsg) {
      m.msg_control = control;
      m.msg_controllen = sizeof(control);
    }
    ssize_t n;
    do n = sendmsg(fd, &m, 0);
    while (n < 0 && errno == EINTR);
    if (n <= 0) return false;
    sent_cmsg = true;
    sent += static_cast<size_t>(n);
  }
  return true;
}

inline ssize_t recv_packet(int fd, void* buf, size_t cap, int* passed_fd = nullptr) {
  if (passed_fd) *passed_fd = -1;
  uint32_t total = 0;
  size_t got_hdr = 0;
  int got_fd = -1;
  while (got_hdr < sizeof(total)) {
    iovec iov = {reinterpret_cast<uint8_t*>(&total) + got_hdr, sizeof(total) - got_hdr};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    ssize_t n;
    do n = recvmsg(fd, &msg, 0);
    while (n < 0 && errno == EINTR);
    for (cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
      if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
        int f = -1;
        memcpy(&f, CMSG_DATA(cm), sizeof(f));
        set_cloexec(f);
        if (got_fd < 0) got_fd = f;
        else if (f >= 0) ::close(f);
      }
    }
    if (n <= 0) {
      if (got_fd >= 0) ::close(got_fd);
      return n;
    }
    got_hdr += static_cast<size_t>(n);
  }
  if (total > cap) {
    if (got_fd >= 0) ::close(got_fd);
    errno = EMSGSIZE;
    return -1;
  }
  size_t got = 0;
  while (got < total) {
    iovec iov = {static_cast<uint8_t*>(buf) + got, total - got};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    ssize_t n;
    do n = recvmsg(fd, &msg, 0);
    while (n < 0 && errno == EINTR);
    for (cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
      if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
        int f = -1;
        memcpy(&f, CMSG_DATA(cm), sizeof(f));
        set_cloexec(f);
        if (got_fd < 0) got_fd = f;
        else if (f >= 0) ::close(f);
      }
    }
    if (n <= 0) {
      if (got_fd >= 0) ::close(got_fd);
      return -1;
    }
    got += static_cast<size_t>(n);
  }
  if (passed_fd) *passed_fd = got_fd;
  else if (got_fd >= 0) ::close(got_fd);
  return static_cast<ssize_t>(total);
}

// ucontext accessors (macOS __darwin_mcontext64)
inline uint64_t* uc_regs(ucontext_t* uc) { return uc->uc_mcontext->__ss.__x; }
inline const uint64_t* uc_regs(const ucontext_t* uc) { return uc->uc_mcontext->__ss.__x; }
inline uint64_t& uc_sp(ucontext_t* uc) { return uc->uc_mcontext->__ss.__sp; }
inline uint64_t uc_sp(const ucontext_t* uc) { return uc->uc_mcontext->__ss.__sp; }
inline uint64_t& uc_pc(ucontext_t* uc) { return uc->uc_mcontext->__ss.__pc; }
inline uint64_t uc_pc(const ucontext_t* uc) { return uc->uc_mcontext->__ss.__pc; }
inline uint32_t& uc_pstate(ucontext_t* uc) { return uc->uc_mcontext->__ss.__cpsr; }
inline uint32_t uc_pstate(const ucontext_t* uc) { return uc->uc_mcontext->__ss.__cpsr; }

#else  // Linux / Android

inline int32_t gettid() { return static_cast<int32_t>(::gettid()); }

inline long futex(void* addr, int op, int val, const struct timespec* ts = nullptr) {
  return syscall(SYS_futex, addr, op, val, ts, nullptr, 0);
}

inline void get_random(void* buf, size_t len) { (void)getrandom(buf, len, 0); }

inline uint64_t total_ram() {
  struct sysinfo si {};
  sysinfo(&si);
  return static_cast<uint64_t>(si.totalram) * si.mem_unit;
}

inline bool fd_path(int fd, char* out, size_t cap) {
  char proc[64];
  snprintf(proc, sizeof(proc), "/proc/self/fd/%d", fd);
  ssize_t n = readlink(proc, out, cap - 1);
  if (n <= 0) return false;
  out[n] = 0;
  return true;
}

inline bool read_self_mem(uint64_t addr, void* out, size_t n) {
  iovec local = {out, n}, remote = {reinterpret_cast<void*>(addr), n};
  return process_vm_readv(static_cast<pid_t>(syscall(SYS_getpid)), &local, 1, &remote, 1, 0) ==
         static_cast<ssize_t>(n);
}

inline void clear_icache(void* lo, size_t len) {
  __builtin___clear_cache(static_cast<char*>(lo), static_cast<char*>(lo) + len);
}

inline ssize_t xattr_get(const char* path, const char* name, void* val, size_t sz, bool follow) {
  return follow ? ::getxattr(path, name, val, sz) : ::lgetxattr(path, name, val, sz);
}
inline ssize_t xattr_fget(int fd, const char* name, void* val, size_t sz) {
  return ::fgetxattr(fd, name, val, sz);
}
inline int xattr_set(const char* path, const char* name, const void* val, size_t sz, int flags, bool follow) {
  return follow ? ::setxattr(path, name, val, sz, flags) : ::lsetxattr(path, name, val, sz, flags);
}
inline int xattr_fset(int fd, const char* name, const void* val, size_t sz, int flags) {
  return ::fsetxattr(fd, name, val, sz, flags);
}
inline int xattr_remove(const char* path, const char* name, bool follow) {
  return follow ? ::removexattr(path, name) : ::lremovexattr(path, name);
}
inline int xattr_fremove(int fd, const char* name) { return ::fremovexattr(fd, name); }
inline ssize_t xattr_list(const char* path, char* list, size_t sz, bool follow) {
  return follow ? ::listxattr(path, list, sz) : ::llistxattr(path, list, sz);
}
inline ssize_t xattr_flist(int fd, char* list, size_t sz) { return ::flistxattr(fd, list, sz); }

#ifdef __aarch64__
inline uint64_t mach_abs_time() {
  uint64_t t, off;
  asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t));
  memcpy(&off, reinterpret_cast<const void*>(0x0000000FFFFFC088ull), 8);
  return t + off;
}
inline uint64_t timebase_freq() {
  uint64_t f;
  asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return f;
}

inline uint64_t* uc_regs(ucontext_t* uc) { return reinterpret_cast<uint64_t*>(uc->uc_mcontext.regs); }
inline const uint64_t* uc_regs(const ucontext_t* uc) { return reinterpret_cast<const uint64_t*>(uc->uc_mcontext.regs); }
inline auto& uc_sp(ucontext_t* uc) { return uc->uc_mcontext.sp; }
inline uint64_t uc_sp(const ucontext_t* uc) { return static_cast<uint64_t>(uc->uc_mcontext.sp); }
inline auto& uc_pc(ucontext_t* uc) { return uc->uc_mcontext.pc; }
inline uint64_t uc_pc(const ucontext_t* uc) { return static_cast<uint64_t>(uc->uc_mcontext.pc); }
inline auto& uc_pstate(ucontext_t* uc) { return uc->uc_mcontext.pstate; }
inline uint64_t uc_pstate(const ucontext_t* uc) { return static_cast<uint64_t>(uc->uc_mcontext.pstate); }
#endif

inline void set_cloexec(int) {}
inline void set_nonblock(int) {}
inline void set_nosigpipe(int) {}

#endif

}  // namespace idroid::os
