// SPDX-License-Identifier: GPL-3.0-or-later

#include "signals.h"

#ifndef __APPLE__
#include <asm/sigcontext.h>
#endif
#include <climits>
#include <cstdio>
#include <cstdint>
#ifndef __APPLE__
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
#endif
#include <fcntl.h>
#include <time.h>
#include <cstdlib>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#ifndef __APPLE__
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cerrno>
#include <cstring>
#include <initializer_list>

#include "commpage.h"
#include "darwin.h"
#include "isa_compat.h"
#include "kevent.h"
#include "loader.h"
#include "log.h"
#include "memobj.h"
#include "os_compat.h"
#include "proc.h"
#include "trap.h"
#include "vm.h"

extern "C" void idroid_signal_entry(int, siginfo_t*, void*);
extern "C" __attribute__((visibility("hidden"))) uint32_t g_pending_guest_sigs = 0;
extern "C" __attribute__((visibility("hidden"))) uint8_t g_need_reap_children = 0;
// Read by the clock fast path in entry.S as one byte, like g_need_reap_children.
extern "C" __attribute__((visibility("hidden"))) std::atomic<bool> g_sigchld_autoreap{false};
static_assert(sizeof(std::atomic<bool>) == 1 && std::atomic<bool>::is_always_lock_free);

#ifdef __APPLE__
extern "C" {
idroid::TsdSlot idroid_tsd_table[idroid::kTsdTableSize];
uint64_t idroid_fast_svc_pc_table[idroid::kFastSvcMaxSites];
}
#endif

namespace idroid {
namespace d = darwin;

#ifdef __APPLE__
namespace {
std::atomic_flag g_tsd_lock = ATOMIC_FLAG_INIT;
std::atomic<uint32_t> g_fast_svc_nsites{0};

inline uint32_t tsd_hash(uint64_t tsd) {
  return static_cast<uint32_t>(((tsd >> 16) ^ (tsd >> 4)) & (kTsdTableSize - 1));
}

void tsd_remove_locked(uint64_t old_tsd, ThreadHost* th) {
  if (!old_tsd) return;
  uint32_t idx = tsd_hash(old_tsd);
  for (size_t step = 0; step < kTsdTableSize; ++step) {
    auto& slot = idroid_tsd_table[(idx + step) & (kTsdTableSize - 1)];
    uint64_t v = __atomic_load_n(&slot.tsd, __ATOMIC_RELAXED);
    if (v == 0) break;
    if (v == old_tsd && slot.th == th) {
      __atomic_store_n(&slot.tsd, 1, __ATOMIC_RELEASE);  // tombstone
      return;
    }
  }
}

void tsd_insert_locked(uint64_t tsd, ThreadHost* th) {
  uint32_t idx = tsd_hash(tsd);
  size_t first_free = kTsdTableSize;
  for (size_t step = 0; step < kTsdTableSize; ++step) {
    size_t pos = (idx + step) & (kTsdTableSize - 1);
    auto& slot = idroid_tsd_table[pos];
    uint64_t v = __atomic_load_n(&slot.tsd, __ATOMIC_RELAXED);
    if (v == tsd) {
      slot.th = th;
      return;
    }
    if ((v == 0 || v == 1) && first_free == kTsdTableSize) first_free = pos;
    if (v == 0) break;
  }
  if (first_free < kTsdTableSize) {
    idroid_tsd_table[first_free].th = th;
    __atomic_store_n(&idroid_tsd_table[first_free].tsd, tsd, __ATOMIC_RELEASE);
  } else {
    fatal("ikernel: TSD lookup table full");
  }
}
}  // namespace

uint32_t fast_svc_alloc_site(uint64_t ret_pc) {
  uint32_t idx = g_fast_svc_nsites.fetch_add(1, std::memory_order_relaxed);
  if (idx >= kFastSvcMaxSites) fatal("ikernel: too many fast-svc sites (%u)", idx);
  idroid_fast_svc_pc_table[idx] = ret_pc;
  return idx;
}

void fast_svc_reset_sites(uint32_t keep_count) {
  g_fast_svc_nsites.store(keep_count, std::memory_order_relaxed);
}

uint32_t fast_svc_site_count() {
  return g_fast_svc_nsites.load(std::memory_order_relaxed);
}
#endif

namespace {
// Host-TLS mirror of this thread's ThreadHost so idroid_enter_guest_regs can load
// ThreadHost* into TPIDR_EL0 even when called from a regular host pthread stack.
thread_local ThreadHost* g_tls_th = nullptr;
}  // namespace

// Darwin POSIX signals that ikernel safely maps to Linux signals for guest delivery/masking.
// Fault signals (SIGILL/SIGTRAP/SIGFPE/SIGBUS/SIGSEGV/SIGSYS), uncatchable signals
// (SIGKILL/SIGSTOP), and ikernel internal signals (kDumpSignal/kSuspendSignal) are excluded.
static constexpr int kDeliverableDarwinSigs[] = {
    1 /*SIGHUP*/,  2 /*SIGINT*/,   3 /*SIGQUIT*/,  6 /*SIGABRT*/,  13 /*SIGPIPE*/,
    14 /*SIGALRM*/, 15 /*SIGTERM*/, 16 /*SIGURG*/,  18 /*SIGTSTP*/, 19 /*SIGCONT*/,
    20 /*SIGCHLD*/, 21 /*SIGTTIN*/, 22 /*SIGTTOU*/, 23 /*SIGIO*/,   24 /*SIGXCPU*/,
    25 /*SIGXFSZ*/, 26 /*SIGVTALRM*/, 27 /*SIGPROF*/, 28 /*SIGWINCH*/, 30 /*SIGUSR1*/,
    31 /*SIGUSR2*/,
};

static bool is_deliverable_darwin_sig(int dsig) {
  for (int s : kDeliverableDarwinSigs)
    if (s == dsig) return true;
  return false;
}

static int deliverable_linux_to_darwin(int lsig) {
  if (lsig == SIGSYS || lsig == SIGSEGV || lsig == SIGBUS || lsig == SIGILL ||
      lsig == SIGTRAP || lsig == SIGFPE || lsig == kDumpSignal || lsig == kSuspendSignal)
    return 0;
  int dsig = proc::linux_signal_to_darwin(lsig);
  return is_deliverable_darwin_sig(dsig) ? dsig : 0;
}

static constexpr uint32_t kUncatchableDarwinMask = (1u << (9 - 1)) | (1u << (17 - 1));

int create_host_thread(pthread_t* t, const pthread_attr_t* attr, void* (*main)(void*), void* arg) {
  sigset_t set, old;
  sigemptyset(&set);
  sigaddset(&set, kDumpSignal);
  sigaddset(&set, kSuspendSignal);
  for (int dsig : kDeliverableDarwinSigs) {
    int lsig = proc::darwin_signal_to_linux(dsig);
    if (lsig > 0) sigaddset(&set, lsig);
  }
  pthread_sigmask(SIG_BLOCK, &set, &old);
  int r = pthread_create(t, attr, main, arg);
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  return r;
}

// kDumpSignal reaches guest threads only: the signal entry finds a thread's block from its
// alternate stack, which the kernel's own threads (timers, the panel's link) do not have.
// The process starts with it blocked, and a thread takes it while it can run guest code.
static void dump_signal_mask(int how) {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, kDumpSignal);
  sigaddset(&set, kSuspendSignal);
  pthread_sigmask(how, &set, nullptr);
}
extern char g_exe_path[1024];

namespace {

// The blocks (a thread's ThreadHost and the stack its traps run on) of threads that have
// ended. A thread cannot unmap the stack it is ending on, so its block waits here until
// the thread is gone and the next new thread takes it over.
struct Retired {
  uint64_t base;
  int32_t tid;
#ifdef __APPLE__
  pthread_t pt;
#endif
};
constexpr int kMaxRetired = 256;
Retired g_retired[kMaxRetired];
int g_nretired = 0;
std::atomic<int> g_retired_lock{0};

struct RetiredHold {
  RetiredHold() { while (g_retired_lock.exchange(1, std::memory_order_acquire)) sched_yield(); }
  ~RetiredHold() { g_retired_lock.store(0, std::memory_order_release); }
};

bool thread_gone(const Retired& r) {
#ifdef __APPLE__
  return pthread_kill(r.pt, 0) != 0 && errno == ESRCH;
#else
  return syscall(SYS_tgkill, getpid(), r.tid, 0) != 0 && errno == ESRCH;
#endif
}

bool thread_gone(int32_t tid) {
#ifdef __APPLE__
  (void)tid;
  return false;
#else
  return syscall(SYS_tgkill, getpid(), tid, 0) != 0 && errno == ESRCH;
#endif
}

// A retired block whose thread is gone (0: none).
uint64_t take_retired() {
  RetiredHold h;
  for (int i = 0; i < g_nretired; ++i)
    if (thread_gone(g_retired[i])) {
      uint64_t base = g_retired[i].base;
      g_retired[i] = g_retired[--g_nretired];
      return base;
    }
  return 0;
}

// The threads that can run guest code, for thread_suspend_port to find by their ports.
constexpr int kMaxLive = 1024;
std::atomic<ThreadHost*> g_live[kMaxLive];

void live_add(ThreadHost* th) {
  for (auto& slot : g_live) {
    ThreadHost* none = nullptr;
    if (slot.compare_exchange_strong(none, th)) return;
  }
  logf("ikernel: more than %d threads: thread_suspend will not find thread %d", kMaxLive, th->host_tid);
}

void live_remove(ThreadHost* th) {
  for (auto& slot : g_live) {
    ThreadHost* was = th;
    if (slot.compare_exchange_strong(was, nullptr)) return;
  }
}

ThreadHost* live_find(uint32_t port) {
  if (!port) return nullptr;
  for (auto& slot : g_live) {
    ThreadHost* th = slot.load(std::memory_order_acquire);
    if (th && __atomic_load_n(&th->thread_port, __ATOMIC_ACQUIRE) == port) return th;
  }
  return nullptr;
}

long futex(int32_t* word, int op, int32_t val, const struct timespec* ts = nullptr) {
  return os::futex(word, op, val, ts);
}

int32_t load(const int32_t* w) { return __atomic_load_n(w, __ATOMIC_SEQ_CST); }

// Stands still with the guest registers `uc` while the thread is suspended.
void park(ThreadHost* th, ucontext_t* uc) {
  int saved = errno;
  for (;;) {
    th->stopped_uc = uc;
    __atomic_store_n(&th->stopped, 1, __ATOMIC_SEQ_CST);
    futex(&th->stopped, FUTEX_WAKE_PRIVATE, INT32_MAX);
    for (int32_t c; (c = load(&th->suspend_count)) > 0;) futex(&th->suspend_count, FUTEX_WAIT_PRIVATE, c);
    __atomic_store_n(&th->stopped, 0, __ATOMIC_SEQ_CST);
    // A suspend between the count reaching 0 and `stopped` clearing saw the thread stopped:
    // it stays so.
    if (load(&th->suspend_count) == 0) break;
  }
  errno = saved;
}

// Darwin arm64 signal ABI structures (public XNU/Darwin layouts for 64-bit arm64).
struct DarwinSigInfo {
  int32_t signo;
  int32_t err;
  int32_t code;
  int32_t pid;
  uint32_t uid;
  int32_t status;
  uint64_t addr;
  uint64_t value;
  int64_t band;
  uint64_t pad[7];
};
static_assert(sizeof(DarwinSigInfo) == 104);

struct DarwinSigAltStack {
  uint64_t ss_sp;
  uint64_t ss_size;
  int32_t ss_flags;
  int32_t _pad;
};
static_assert(sizeof(DarwinSigAltStack) == 24);

struct DarwinUContext64 {
  int32_t uc_onstack;
  uint32_t uc_sigmask;
  DarwinSigAltStack uc_stack;
  uint64_t uc_link;
  uint64_t uc_mcsize;
  uint64_t uc_mcontext;
};
static_assert(sizeof(DarwinUContext64) == 56);

struct DarwinExceptionState64 {
  uint64_t far;
  uint32_t esr;
  uint32_t exception;
};

struct DarwinThreadState64 {
  uint64_t x[29];
  uint64_t fp;
  uint64_t lr;
  uint64_t sp;
  uint64_t pc;
  uint32_t cpsr;
  uint32_t pad;
};
static_assert(sizeof(DarwinThreadState64) == 272);

struct DarwinNeonState64 {
  uint64_t v[64];
  uint32_t fpsr;
  uint32_t fpcr;
  uint64_t pad;
};
static_assert(sizeof(DarwinNeonState64) == 528);

struct DarwinMContext64 {
  DarwinExceptionState64 es;
  DarwinThreadState64 ss;
  DarwinNeonState64 ns;
};
static_assert(sizeof(DarwinMContext64) == 816);

struct alignas(16) DarwinSigFrame {
  DarwinSigInfo si;
  uint8_t _pad0[8];
  DarwinUContext64 uc;
  uint8_t _pad1[8];
  DarwinMContext64 mc;
};
static_assert(__builtin_offsetof(DarwinSigFrame, uc) == 112);
static_assert(__builtin_offsetof(DarwinSigFrame, mc) == 176);
static_assert((sizeof(DarwinSigFrame) & 15) == 0);

constexpr int kDarwinSaOnstack = 0x0001;
constexpr int kDarwinSaRestart = 0x0002;
constexpr int kDarwinSaResethand = 0x0004;
constexpr int kDarwinSaNocldstop = 0x0008;
constexpr int kDarwinSaNodefer = 0x0010;
constexpr int kDarwinSaNocldwait = 0x0020;
constexpr int kDarwinSaSiginfo = 0x0040;
constexpr int kDarwinSsOnstack = 0x0001;
constexpr int kDarwinSsDisable = 0x0004;
constexpr int kUcTrad = 1;
constexpr int kUcFlavor = 30;
constexpr uint32_t kUcSetAltStack = 0x40000000u;
constexpr uint32_t kUcResetAltStack = 0x80000000u;

struct GuestSigAction {
  uint64_t handler;  // 0 = SIG_DFL, 1 = SIG_IGN, else user handler
  uint64_t tramp;    // _sigtramp address from libsystem_platform
  uint32_t mask;     // Darwin 32-bit sa_mask
  int32_t flags;     // Darwin SA_* flags
};

GuestSigAction g_guest_actions[32];
std::atomic<int> g_sigact_lock{0};
std::atomic<bool> g_sigchld_caught{false};
siginfo_t g_pending_siginfo[32];
int32_t g_pending_sender_pid[32];

int32_t translate_sender_pid(const siginfo_t* lsi) {
  if (!lsi) return 0;
  int32_t gpid = (lsi->si_pid > 0) ? proc::guest_pid_of_signal_safe(lsi->si_pid) : -1;
  return gpid > 0 ? gpid : lsi->si_pid;
}

struct SigActHold {
  SigActHold() { while (g_sigact_lock.exchange(1, std::memory_order_acquire)) sched_yield(); }
  ~SigActHold() { g_sigact_lock.store(0, std::memory_order_release); }
};

#ifndef __APPLE__
fpsimd_context* find_fpsimd(mcontext_t& m) {
  auto* p = m.__reserved;
  auto* end = p + sizeof m.__reserved;
  while (static_cast<size_t>(end - p) >= sizeof(_aarch64_ctx)) {
    auto* hdr = reinterpret_cast<_aarch64_ctx*>(p);
    if (hdr->size < sizeof *hdr || (hdr->size & 15) || hdr->size > end - p) break;
    if (hdr->magic == FPSIMD_MAGIC && hdr->size == sizeof(fpsimd_context))
      return reinterpret_cast<fpsimd_context*>(p);
    p += hdr->size;
  }
  return nullptr;
}
#endif

void sync_host_sigmask(uint32_t dmask) {
  sigset_t add{}, del{};
  sigemptyset(&add);
  sigemptyset(&del);
  for (int dsig : kDeliverableDarwinSigs) {
    int lsig = proc::darwin_signal_to_linux(dsig);
    if (lsig <= 0) continue;
    if (dmask & (1u << (dsig - 1))) sigaddset(&add, lsig);
    else sigaddset(&del, lsig);
  }
  pthread_sigmask(SIG_BLOCK, &add, nullptr);
  pthread_sigmask(SIG_UNBLOCK, &del, nullptr);
}

uint32_t read_host_sigmask_darwin() {
  sigset_t cur{};
  sigemptyset(&cur);
  pthread_sigmask(SIG_SETMASK, nullptr, &cur);
  uint32_t dmask = 0;
  for (int dsig : kDeliverableDarwinSigs) {
    int lsig = proc::darwin_signal_to_linux(dsig);
    if (lsig > 0 && sigismember(&cur, lsig) == 1) dmask |= 1u << (dsig - 1);
  }
  return dmask;
}

void apply_darwin_mask_to_sigset(uint32_t dmask, sigset_t* set) {
  for (int dsig : kDeliverableDarwinSigs) {
    int lsig = proc::darwin_signal_to_linux(dsig);
    if (lsig <= 0) continue;
    if (dmask & (1u << (dsig - 1))) sigaddset(set, lsig);
    else sigdelset(set, lsig);
  }
}

bool deliver_guest_signal_frame(ThreadHost* th, ucontext_t* uc, int dsig, const GuestSigAction& act,
                                const siginfo_t* lsi, int32_t sender_pid, uint32_t saved_dmask,
                                bool from_host_signal) {
  if (act.handler <= 1 || !act.tramp || !vm::in_guest(act.tramp)) return false;
  uint64_t* regs = os::uc_regs(uc);
  auto& sp = os::uc_sp(uc);
  auto& pc = os::uc_pc(uc);
  auto& pstate = os::uc_pstate(uc);
  uint64_t frame_sp = 0;
  bool use_alt = false;
  if ((act.flags & kDarwinSaOnstack) && th && !(th->altstack_flags & kDarwinSsDisable) &&
      !th->on_altstack && th->altstack_sp && th->altstack_size >= sizeof(DarwinSigFrame) + 128) {
    frame_sp = (th->altstack_sp + th->altstack_size - sizeof(DarwinSigFrame)) & ~15ull;
    use_alt = true;
  } else {
    if (sp < sizeof(DarwinSigFrame) + 128) return false;
    frame_sp = (sp - 128 - sizeof(DarwinSigFrame)) & ~15ull;
  }
  if (!vm::range_in_guest(frame_sp, sizeof(DarwinSigFrame))) return false;

  DarwinSigFrame frame{};
  frame.si.signo = dsig;
  if (lsi) {
    frame.si.err = lsi->si_errno ? d::err(lsi->si_errno) : 0;
    frame.si.code = lsi->si_code;
    frame.si.pid = sender_pid;
    frame.si.uid = lsi->si_uid;
    frame.si.status = lsi->si_status;
  }
  frame.uc.uc_onstack = (th && th->on_altstack) ? 1 : 0;
  frame.uc.uc_sigmask = saved_dmask;
  if (th) {
    frame.uc.uc_stack.ss_sp = th->altstack_sp;
    frame.uc.uc_stack.ss_size = th->altstack_size;
    frame.uc.uc_stack.ss_flags = th->altstack_flags | (th->on_altstack ? kDarwinSsOnstack : 0);
  } else {
    frame.uc.uc_stack.ss_flags = kDarwinSsDisable;
  }
  frame.uc.uc_mcsize = sizeof(DarwinMContext64);
  frame.uc.uc_mcontext = frame_sp + offsetof(DarwinSigFrame, mc);

  for (int i = 0; i < 29; ++i) frame.mc.ss.x[i] = regs[i];
  frame.mc.ss.fp = regs[29];
  frame.mc.ss.lr = regs[30];
  frame.mc.ss.sp = sp;
  frame.mc.ss.pc = pc;
  frame.mc.ss.cpsr = static_cast<uint32_t>(pstate & 0xffffffffull);

  if (th && uc == &th->fast_uc) {
    memcpy(frame.mc.ns.v, th->fast_q, sizeof frame.mc.ns.v);
    uint64_t fpsr = 0, fpcr = 0;
    asm volatile("mrs %0, fpsr" : "=r"(fpsr));
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    frame.mc.ns.fpsr = static_cast<uint32_t>(fpsr);
    frame.mc.ns.fpcr = static_cast<uint32_t>(fpcr);
  } else {
#ifdef __APPLE__
    memcpy(frame.mc.ns.v, uc->uc_mcontext->__ns.__v, sizeof frame.mc.ns.v);
    frame.mc.ns.fpsr = uc->uc_mcontext->__ns.__fpsr;
    frame.mc.ns.fpcr = uc->uc_mcontext->__ns.__fpcr;
#else
    if (fpsimd_context* fp = find_fpsimd(uc->uc_mcontext)) {
      memcpy(frame.mc.ns.v, fp->vregs, sizeof frame.mc.ns.v);
      frame.mc.ns.fpsr = fp->fpsr;
      frame.mc.ns.fpcr = fp->fpcr;
    }
#endif
  }

  memcpy(reinterpret_cast<void*>(frame_sp), &frame, sizeof frame);

  uint32_t new_dmask = saved_dmask | act.mask;
  if (!(act.flags & kDarwinSaNodefer)) new_dmask |= 1u << (dsig - 1);
  new_dmask &= ~kUncatchableDarwinMask;
  if (th) {
    th->guest_sigmask = new_dmask;
    if (use_alt) th->on_altstack = 1;
  }
  if (from_host_signal) {
    apply_darwin_mask_to_sigset(new_dmask, &uc->uc_sigmask);
  } else {
    sync_host_sigmask(new_dmask);
  }

  const uint64_t orig_pc = pc;
  regs[0] = act.handler;
  regs[1] = (act.flags & kDarwinSaSiginfo) ? kUcFlavor : kUcTrad;
  regs[2] = static_cast<uint64_t>(dsig);
  regs[3] = frame_sp + offsetof(DarwinSigFrame, si);
  regs[4] = frame_sp + offsetof(DarwinSigFrame, uc);
  regs[5] = 0;
  regs[30] = orig_pc;
  sp = frame_sp;
  pc = act.tramp;
  pstate &= ~0xf0000000ull;
  return true;
}

__attribute__((noinline)) void deliver_pending_guest_signal(ThreadHost* th, ucontext_t* uc) {
  if (__atomic_exchange_n(&g_need_reap_children, 0, __ATOMIC_ACQ_REL) ||
      (g_sigchld_autoreap.load(std::memory_order_acquire) &&
       !g_sigchld_caught.load(std::memory_order_acquire) && proc::take_child_exited())) {
    proc::reap_auto_reaped_children();
  }
  if (!th) return;
  const bool from_sigsuspend = th->has_sigsuspend_restore != 0;
  const uint32_t check_mask = from_sigsuspend ? th->sigsuspend_temp_mask : th->guest_sigmask;
  const uint32_t restore_mask = from_sigsuspend ? th->sigsuspend_restore_mask : th->guest_sigmask;
  const bool can_restart = th->can_restart != 0;
  th->can_restart = 0;

  uint32_t th_pend = __atomic_load_n(&th->pending_sigs, __ATOMIC_ACQUIRE);
  uint32_t gl_pend = __atomic_load_n(&g_pending_guest_sigs, __ATOMIC_ACQUIRE);
  uint32_t avail = (th_pend | gl_pend) & ~check_mask;
  if (!avail) {
    if (from_sigsuspend) th->has_sigsuspend_restore = 0;
    return;
  }

  for (int dsig = 1; dsig <= 31; ++dsig) {
    uint32_t bit = 1u << (dsig - 1);
    if (!(avail & bit)) continue;
    bool claimed = false;
    if (th_pend & bit) {
      if (__atomic_fetch_and(&th->pending_sigs, ~bit, __ATOMIC_ACQ_REL) & bit) claimed = true;
    }
    if (!claimed && (gl_pend & bit)) {
      if (__atomic_fetch_and(&g_pending_guest_sigs, ~bit, __ATOMIC_ACQ_REL) & bit) claimed = true;
    }
    if (!claimed) continue;

    GuestSigAction act{};
    {
      SigActHold h;
      act = g_guest_actions[dsig];
      if (act.handler > 1 && (act.flags & kDarwinSaResethand)) {
        g_guest_actions[dsig] = {};
        if (dsig == 20) {
          g_sigchld_autoreap.store(false, std::memory_order_release);
          g_sigchld_caught.store(false, std::memory_order_release);
        }
        int lsig = proc::darwin_signal_to_linux(dsig);
        if (lsig > 0) signal(lsig, SIG_DFL);
      }
    }
    siginfo_t si_copy = g_pending_siginfo[dsig];
    int32_t sender_pid = g_pending_sender_pid[dsig];
    if (act.handler > 1 && act.tramp) {
      th->has_sigsuspend_restore = 0;
      if (can_restart && (act.flags & kDarwinSaRestart)) {
        os::uc_pc(uc) = th->restart_pc;
        os::uc_regs(uc)[0] = th->restart_x0;
        os::uc_regs(uc)[16] = th->restart_x16;
        os::uc_pstate(uc) = th->restart_pstate;
      }
      if (deliver_guest_signal_frame(th, uc, dsig, act, &si_copy, sender_pid, restore_mask, false)) return;
    }
  }
  if (from_sigsuspend) th->has_sigsuspend_restore = 0;
}

// The system call a thread is in: entered, and left (where it stops if suspended meanwhile).
// call_state is 1 in a call, 2 once a suspender has taken the call's registers as the
// thread's (the thread is then stopped without a signal, which would interrupt the call).
inline void call_enter(ThreadHost* th, ucontext_t* uc) {
  th->in_call = uc;
  __atomic_store_n(&th->call_state, 1, __ATOMIC_SEQ_CST);
}

inline void call_leave(ThreadHost* th, ucontext_t* uc) {
  int32_t was = __atomic_exchange_n(&th->call_state, 0, __ATOMIC_SEQ_CST);
  if (__builtin_expect(was == 2 || load(&th->suspend_count) > 0, 0)) park(th, uc);
  th->in_call = nullptr;
  // Fast path after the SEQ_CST exchange above: skip atomic RMWs and signal delivery when
  // no pending signal, autoreap state, or syscall restart/sigsuspend restore is active.
  const uint32_t work =
      __atomic_load_n(&th->pending_sigs, __ATOMIC_RELAXED) |
      __atomic_load_n(&g_pending_guest_sigs, __ATOMIC_RELAXED) |
      static_cast<uint32_t>(__atomic_load_n(&g_need_reap_children, __ATOMIC_RELAXED)) |
      static_cast<uint32_t>(g_sigchld_autoreap.load(std::memory_order_relaxed)) |
      th->can_restart | th->has_sigsuspend_restore;
  if (__builtin_expect(work != 0, 0)) deliver_pending_guest_signal(th, uc);
}

}  // namespace

void stop_if_suspended(ThreadHost* th, ucontext_t* uc) {
  if (load(&th->suspend_count) > 0) park(th, uc);
}

int thread_suspend_port(uint32_t port) {
  ThreadHost* th = live_find(port);
  if (!th) {
    logf("ikernel: thread_suspend: no thread of port %#x", port);
    return 4;  // KERN_INVALID_ARGUMENT
  }
  if (th == g_tls_th) return 4;  // suspending oneself: nothing would resume it here
  if (__atomic_fetch_add(&th->suspend_count, 1, __ATOMIC_SEQ_CST) > 0) return 0;
  for (int tries = 0; tries < 500; ++tries) {
    if (load(&th->stopped)) return 0;
    int32_t in = 1;
    if (__atomic_compare_exchange_n(&th->call_state, &in, 2, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) ||
        in == 2)
      return 0;
#ifdef __APPLE__
    if (pthread_kill(th->host_pthread, kSuspendSignal) != 0 && errno == ESRCH) return 0;
#else
    if (syscall(SYS_tgkill, getpid(), th->host_tid, kSuspendSignal) != 0 && errno == ESRCH) return 0;
#endif
    struct timespec ts = {0, 2 * 1000 * 1000};
    futex(&th->stopped, FUTEX_WAIT_PRIVATE, 0, &ts);
  }
  logf("ikernel: thread_suspend: thread %d did not stop in a second", th->host_tid);
  __atomic_fetch_sub(&th->suspend_count, 1, __ATOMIC_SEQ_CST);
  futex(&th->suspend_count, FUTEX_WAKE_PRIVATE, INT32_MAX);
  return 5;  // KERN_FAILURE
}

int thread_resume_port(uint32_t port) {
  ThreadHost* th = live_find(port);
  if (!th) return 4;
  for (int32_t c = load(&th->suspend_count);;) {
    if (c <= 0) return 5;  // KERN_FAILURE: not suspended
    if (__atomic_compare_exchange_n(&th->suspend_count, &c, c - 1, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
      if (c == 1) futex(&th->suspend_count, FUTEX_WAKE_PRIVATE, INT32_MAX);
      return 0;
    }
  }
}

int thread_get_state_port(uint32_t port, uint32_t flavor, uint32_t* out, uint32_t* count) {
  ThreadHost* th = live_find(port);
  if (!th) return 4;
  constexpr uint32_t kWords = 68;   // ARM_THREAD_STATE64_COUNT
  constexpr uint32_t kNeonWords = 132;  // ARM_NEON_STATE64_COUNT
  uint32_t head = flavor == 1 ? 2 : 0;
  if (flavor == 17 ? *count < kNeonWords
                   : ((flavor != 6 && flavor != 1) || *count < head + kWords)) {
    logf("ikernel: thread_get_state: flavor %u count %u", flavor, *count);
    return 4;
  }
  ucontext_t* uc = nullptr;
  if (th == g_tls_th) {
    uc = th->in_call;
  } else {
    if (load(&th->suspend_count) <= 0) {
      logf("ikernel: thread_get_state of thread %d, which is not suspended", th->host_tid);
      return 5;
    }
    uc = load(&th->stopped) ? th->stopped_uc : __atomic_load_n(&th->in_call, __ATOMIC_ACQUIRE);
  }
  if (!uc) return 5;
  if (flavor == 17) {  // ARM_NEON_STATE64: v0..v31, fpsr, fpcr, two zero pad words
#ifdef __APPLE__
    if (uc == &th->fast_uc) {
      memcpy(out, th->fast_q, sizeof th->fast_q);
      out[128] = th->fast_fpsr;
      out[129] = th->fast_fpcr;
    } else if (uc->uc_mcontext) {
      memcpy(out, uc->uc_mcontext->__ns.__v, sizeof uc->uc_mcontext->__ns.__v);
      out[128] = uc->uc_mcontext->__ns.__fpsr;
      out[129] = uc->uc_mcontext->__ns.__fpcr;
    } else {
      return 5;
    }
#else
    auto& m = uc->uc_mcontext;
    fpsimd_context* fp = find_fpsimd(m);
    if (!fp && uc == &th->fast_uc) {
      // A fast svc's frame carries no fpsimd record: entry.S saved the registers in fast_q
      // and the status/control pair beside it.
      memcpy(out, th->fast_q, sizeof th->fast_q);
      out[128] = th->fast_fpsr;
      out[129] = th->fast_fpcr;
    } else if (!fp) {
      return 5;
    } else {
      memcpy(out, fp->vregs, sizeof fp->vregs);
      out[128] = fp->fpsr;
      out[129] = fp->fpcr;
    }
#endif
    out[130] = out[131] = 0;
    *count = 132;
    return 0;
  }
  const uint64_t* regs = os::uc_regs(uc);
  // arm_thread_state64: x0..x28, fp, lr, sp, pc, cpsr, flags (NO_PTRAUTH: plain pointers)
  uint64_t st[34];
  for (int i = 0; i < 31; ++i) st[i] = regs[i];
  st[31] = os::uc_sp(uc);
  st[32] = os::uc_pc(uc);
  uint32_t tail[2] = {static_cast<uint32_t>(os::uc_pstate(uc)), 1};
  memcpy(&st[33], tail, 8);
  if (head) {
    out[0] = 6;  // ARM_THREAD_STATE64
    out[1] = kWords;
  }
  memcpy(out + head, st, sizeof st);
  *count = head + kWords;
  return 0;
}

namespace {

#ifndef __APPLE__
enum class ProcStat { kOk, kGone, kError };

ProcStat read_proc_thread_stat(int32_t host_tid, uint64_t* user_us, uint64_t* sys_us, char* state) {
  char path[64];
  snprintf(path, sizeof path, "/proc/self/task/%d/stat", host_tid);
  int fd;
  do {
    fd = open(path, O_RDONLY | O_CLOEXEC);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) return (errno == ENOENT || errno == ESRCH) ? ProcStat::kGone : ProcStat::kError;
  char buf[1024];
  size_t total = 0;
  int rerr = 0;
  while (total < sizeof buf - 1) {
    ssize_t n = read(fd, buf + total, sizeof buf - 1 - total);
    if (n > 0) {
      total += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) break;
    if (errno == EINTR) continue;
    rerr = errno;
    break;
  }
  close(fd);
  if (rerr != 0) return (rerr == ENOENT || rerr == ESRCH) ? ProcStat::kGone : ProcStat::kError;
  if (total == 0) return ProcStat::kError;
  buf[total] = 0;
  // comm in (...) may contain spaces or ')': locate the last ')' before field 3 (state).
  const char* rp = strrchr(buf, ')');
  if (!rp) return ProcStat::kError;
  char st = 0;
  unsigned long long ut = 0, kt = 0;
  if (sscanf(rp + 1, " %c %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %llu %llu", &st, &ut, &kt) != 3)
    return ProcStat::kError;
  long hz = sysconf(_SC_CLK_TCK);
  if (hz <= 0) hz = 100;
  const uint64_t h = static_cast<uint64_t>(hz);
  auto ticks_to_us = [h](unsigned long long ticks) -> uint64_t {
    return (ticks / h) * 1000000ull + ((ticks % h) * 1000000ull) / h;
  };
  *user_us = ticks_to_us(ut);
  *sys_us = ticks_to_us(kt);
  *state = st;
  return ProcStat::kOk;
}

void read_proc_thread_comm(int32_t host_tid, char out[64]) {
  memset(out, 0, 64);
  char path[64];
  snprintf(path, sizeof path, "/proc/self/task/%d/comm", host_tid);
  int fd;
  do {
    fd = open(path, O_RDONLY | O_CLOEXEC);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) return;
  ssize_t n;
  do {
    n = read(fd, out, 63);
  } while (n < 0 && errno == EINTR);
  close(fd);
  if (n <= 0) {
    out[0] = 0;
    return;
  }
  out[n] = 0;
  while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r')) out[--n] = 0;
}
#endif

}  // namespace

int thread_info_port(uint32_t port, int32_t flavor, uint32_t* out, uint32_t* count) {
  if (!out || !count) return 4;
  ThreadHost* th = (port && g_tls_th &&
                    __atomic_load_n(&g_tls_th->thread_port, __ATOMIC_ACQUIRE) == port)
                       ? g_tls_th
                       : live_find(port);
  if (!th) return 4;  // KERN_INVALID_ARGUMENT

  const bool self = (th == g_tls_th);
  const int32_t host_tid = th->host_tid;
  const uint64_t tsd = __atomic_load_n(&th->tsd, __ATOMIC_RELAXED);
  const int32_t susp = load(&th->suspend_count);

  if (flavor == 4) {  // THREAD_IDENTIFIER_INFO (6 words)
    constexpr uint32_t kWords = 6;
    if (*count < kWords) return 4;
    if (!self && thread_gone(host_tid)) return 4;
    uint64_t v[3] = {static_cast<uint64_t>(host_tid), tsd, 0};
    memcpy(out, v, sizeof v);
    // XNU's THREAD_IDENTIFIER_INFO does not overwrite *thread_info_outCnt on return.
    return 0;
  }

  if (flavor == 10) {  // THREAD_SCHED_TIMESHARE_INFO (mach/policy.h)
    if (*count < 5 || (!self && thread_gone(host_tid))) return 4;
    // Same default priorities as THREAD_EXTENDED_INFO: maximum, base, current.
    // The thread is not depressed and has no saved priority.
    const int32_t info[5] = {63, 31, 31, 0, -1};
    memcpy(out, info, sizeof info);
    *count = 5;
    return 0;
  }

  if (flavor != 3 && flavor != 5) {
    ILOG(kMissing, "thread_info: flavor %d count %u", flavor, *count);
    return 4;
  }

  const uint32_t need = flavor == 3 ? 10u : 28u;
  if (*count < need) return 4;

  uint64_t user_us = 0, sys_us = 0;
  char st = 'R';
#ifdef __APPLE__
  if (!self && pthread_kill(th->host_pthread, 0) != 0 && errno == ESRCH) return 4;
  if (self) {
    struct timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0 && ts.tv_sec >= 0) {
      uint64_t ns = ts.tv_nsec > 0 ? static_cast<uint64_t>(ts.tv_nsec) : 0;
      user_us = static_cast<uint64_t>(ts.tv_sec) * 1000000ull + ns / 1000ull;
    }
  }
#else
  if (self) {
    struct rusage ru{};
    if (getrusage(RUSAGE_THREAD, &ru) == 0) {
      auto tv_to_us = [](const struct timeval& tv) -> uint64_t {
        if (tv.tv_sec < 0) return 0;
        uint64_t u = tv.tv_usec > 0 ? static_cast<uint64_t>(tv.tv_usec) : 0;
        return static_cast<uint64_t>(tv.tv_sec) * 1000000ull + u;
      };
      user_us = tv_to_us(ru.ru_utime);
      sys_us = tv_to_us(ru.ru_stime);
    } else {
      struct timespec ts{};
      if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0 && ts.tv_sec >= 0) {
        uint64_t ns = ts.tv_nsec > 0 ? static_cast<uint64_t>(ts.tv_nsec) : 0;
        user_us = static_cast<uint64_t>(ts.tv_sec) * 1000000ull + ns / 1000ull;
      }
    }
  } else {
    ProcStat ps = read_proc_thread_stat(host_tid, &user_us, &sys_us, &st);
    if (ps == ProcStat::kGone) return 4;  // KERN_INVALID_ARGUMENT
    if (ps != ProcStat::kOk) return thread_gone(host_tid) ? 4 : 5;  // KERN_INVALID_ARGUMENT / KERN_FAILURE
  }
#endif

  int32_t run_state = 1;  // TH_STATE_RUNNING
  if (susp > 0 || st == 'T' || st == 't') run_state = 2;       // TH_STATE_STOPPED
  else if (!self && (st == 'S' || st == 'D')) run_state = 3;   // TH_STATE_WAITING

  if (flavor == 3) {  // THREAD_BASIC_INFO (10 words)
    auto split_tv = [](uint64_t us, int32_t* sec, int32_t* usec) {
      uint64_t s = us / 1000000ull;
      *sec = s > static_cast<uint64_t>(INT32_MAX) ? INT32_MAX : static_cast<int32_t>(s);
      *usec = static_cast<int32_t>(us % 1000000ull);
    };
    int32_t info[10] = {};
    split_tv(user_us, &info[0], &info[1]);
    split_tv(sys_us, &info[2], &info[3]);
    info[4] = 0;          // cpu_usage (placeholder)
    info[5] = 1;          // POLICY_TIMESHARE
    info[6] = run_state;  // run_state
    info[7] = 0;          // flags
    info[8] = susp;       // suspend_count
    info[9] = 0;          // sleep_time (placeholder)
    memcpy(out, info, sizeof info);
    *count = 10;
    return 0;
  }

  // THREAD_EXTENDED_INFO (28 words, 112 bytes): measured CPU times plus placeholder
  // cpu_usage/sleep_time (0) and default Mach timeshare priorities (31/31/63).
  uint8_t ext[112] = {};
  uint64_t times_ns[2] = {user_us * 1000ull, sys_us * 1000ull};
  int32_t meta[8] = {0, 1 /*POLICY_TIMESHARE*/, run_state, 0, 0, 31, 31, 63};
  memcpy(ext, times_ns, 16);
  memcpy(ext + 16, meta, 32);
#ifdef __APPLE__
  pthread_getname_np(th->host_pthread, reinterpret_cast<char*>(ext + 48), 64);
#else
  read_proc_thread_comm(host_tid, reinterpret_cast<char*>(ext + 48));
#endif
  memcpy(out, ext, sizeof ext);
  *count = 28;
  return 0;
}

void thread_retire() {
  ThreadHost* th = g_tls_th ? g_tls_th : current_thread();
  if (!th) return;
  g_tls_th = nullptr;
  dump_signal_mask(SIG_BLOCK);
  live_remove(th);
#ifdef __APPLE__
  while (g_tsd_lock.test_and_set(std::memory_order_acquire)) {}
  tsd_remove_locked(th->tsd, th);
  g_tsd_lock.clear(std::memory_order_release);
#endif
  RetiredHold h;
  if (g_nretired == kMaxRetired) {
    // Full: give back the ones whose threads are gone.
    for (int i = 0; i < g_nretired;) {
      if (thread_gone(g_retired[i])) {
        munmap(reinterpret_cast<void*>(g_retired[i].base), ThreadHost::kStackSize);
        g_retired[i] = g_retired[--g_nretired];
      } else {
        ++i;
      }
    }
  }
  if (g_nretired < kMaxRetired) {
#ifdef __APPLE__
    g_retired[g_nretired++] = {reinterpret_cast<uint64_t>(th), os::gettid(), th->host_pthread};
#else
    g_retired[g_nretired++] = {reinterpret_cast<uint64_t>(th), static_cast<int32_t>(gettid())};
#endif
  }
}

void threads_retired_reset() {
  // After fork: the list's lock may have been held by a thread that is not here. The
  // blocks listed are threads' of the parent, gone here: the next new threads take them.
  g_retired_lock.store(0);
  // The threads of the parent but this one are not here.
  for (auto& slot : g_live)
    if (slot.load() != g_tls_th) slot.store(nullptr);
#ifdef __APPLE__
  g_tsd_lock.clear();
  memset(idroid_tsd_table, 0, sizeof(idroid_tsd_table));
  if (g_tls_th) {
    g_tls_th->host_pthread = pthread_self();
    g_tls_th->host_tid = os::gettid();
    if (g_tls_th->tsd) tsd_insert_locked(g_tls_th->tsd, g_tls_th);
  }
#endif
}

ThreadHost* thread_prepare() {
  // 256 KiB, aligned to its size so the handler finds the block from sp.
  constexpr uint64_t kSize = ThreadHost::kStackSize;
  uint64_t base = take_retired();
  if (!base) {
    auto* raw = static_cast<uint8_t*>(mmap(nullptr, 2 * kSize, PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (raw == MAP_FAILED) fatal("alt stack");
    base = (reinterpret_cast<uint64_t>(raw) + kSize - 1) & ~(kSize - 1);
    if (base > reinterpret_cast<uint64_t>(raw)) munmap(raw, base - reinterpret_cast<uint64_t>(raw));
    uint64_t end = reinterpret_cast<uint64_t>(raw) + 2 * kSize;
    if (end > base + kSize) munmap(reinterpret_cast<void*>(base + kSize), end - base - kSize);
  }
  auto* th = reinterpret_cast<ThreadHost*>(base);
  memset(th, 0, offsetof(ThreadHost, fast_q));
#ifdef __APPLE__
  memset(&th->fast_uc, 0, sizeof(th->fast_uc));
  memset(&th->fast_mc, 0, sizeof(th->fast_mc));
  memset(th->bootstrap_tsd, 0, sizeof(th->bootstrap_tsd));
  th->fast_uc.uc_mcontext = &th->fast_mc;
  th->magic = ThreadHost::kMagic;
  th->host_x18 = 0;
  uint64_t tpidrro = 0;
  asm volatile("mrs %0, tpidrro_el0" : "=r"(tpidrro));
  th->host_tpidr = tpidrro;
  th->host_pthread = pthread_self();
  th->host_tid = os::gettid();
#else
  th->fast_uc.uc_mcontext.fault_address = 0;
  th->magic = ThreadHost::kMagic;
  uint64_t x18;
  asm volatile("mov %0, x18" : "=r"(x18));
  th->host_x18 = x18;
  uint64_t tpidr;
  asm volatile("mrs %0, tpidr_el0" : "=r"(tpidr));
  th->host_tpidr = tpidr;
  th->host_tid = static_cast<int32_t>(gettid());
#endif
  th->suspend_count = 0;
  th->stopped = 0;
  th->stopped_uc = nullptr;
  th->call_state = 0;
  th->pending_sigs = 0;
  th->sigsuspend_restore_mask = 0;
  th->sigsuspend_temp_mask = 0;
  th->has_sigsuspend_restore = 0;
  th->on_altstack = 0;
  th->altstack_sp = 0;
  th->altstack_size = 0;
  th->altstack_flags = kDarwinSsDisable;
  th->can_restart = 0;
  th->thread_port_key = 0;
  g_tls_th = th;
  live_add(th);
#ifdef __APPLE__
  idroid_set_guest_tsd(th, reinterpret_cast<uint64_t>(&th->bootstrap_tsd[0]));
#endif
  stack_t ss{};
#ifdef __APPLE__
  // Upper half [base + 128KiB, base + 256KiB) is reserved exclusively for sigaltstack,
  // disjoint from the fast-svc stack [base + 8KiB, base + 128KiB).
  ss.ss_sp = reinterpret_cast<void*>(base + kSize / 2);
  ss.ss_size = kSize / 2;
#else
  ss.ss_sp = reinterpret_cast<void*>(base + ThreadHost::kAltStackOffset);
  ss.ss_size = kSize - ThreadHost::kAltStackOffset;
#endif
  if (sigaltstack(&ss, nullptr) != 0) fatal("sigaltstack");
  dump_signal_mask(SIG_UNBLOCK);
#ifdef __APPLE__
  if (pthread_main_np() != 0) {
#else
  if (th->host_tid == getpid()) {
#endif
    th->guest_sigmask = read_host_sigmask_darwin();
  } else {
    // Non-leader threads inherit the creator's mask in host_thread_main (threads.cpp).
    th->guest_sigmask = 0;
  }
#ifndef __APPLE__
  // Apple's code signs pointers; with the address keys off every PAC* leaves the
  // pointer as it is and every AUT* passes, as the preprocessed cache expects.
  // A processor without PAuth has no keys (its PAC instructions trap: isa_compat.cpp); one
  // with them cannot run the cache with its keys on, which needs the key-control prctl
  // (Linux 5.13, or a backport such as Android 5.10 GKI) to turn off.
  if (prctl(60 /* PR_PAC_SET_ENABLED_KEYS */, 0xf, 0, 0, 0) != 0 && (getauxval(AT_HWCAP) & HWCAP_PACA))
    fatal("the processor has pointer authentication, and its keys cannot be turned off "
          "(PR_PAC_SET_ENABLED_KEYS needs Linux 5.13 or later, or a kernel with the backport)");
#endif
  return th;
}

ThreadHost* current_thread() {
  uint64_t sp = reinterpret_cast<uint64_t>(__builtin_frame_address(0));
  auto* th = reinterpret_cast<ThreadHost*>(sp & ~(ThreadHost::kStackSize - 1));
  return th->magic == ThreadHost::kMagic ? th : nullptr;
}

void log_guest_frames(uint64_t fp) {
  // Frame-pointer walk through guest frames.
  for (int i = 0; i < 32 && vm::in_guest(fp) && (fp & 7) == 0; ++i) {
    uint64_t next = reinterpret_cast<uint64_t*>(fp)[0], ret = reinterpret_cast<uint64_t*>(fp)[1];
    logf("  frame %2d %#llx", i, (unsigned long long)(ret & 0x0000007FFFFFFFFFull));
    if (next <= fp) break;
    fp = next;
  }
}

namespace {

// Reads guest memory that may not be mapped: false where any of it is not.
bool read_guest(uint64_t addr, void* out, size_t n) {
  return os::read_self_mem(addr, out, n);
}

// A C string of the guest's, for the log: up to cap - 1 bytes, as far as it can be read.
void read_guest_string(uint64_t addr, char* out, size_t cap) {
  size_t n = 0;
  while (n + 1 < cap) {
    // To the end of the page, so that a string that ends before unmapped memory is read.
    size_t want = std::min<size_t>(cap - 1 - n, vm::kPage - (addr + n) % vm::kPage);
    if (!read_guest(addr + n, out + n, want)) break;
    if (void* nul = memchr(out + n, 0, want)) {
      n = static_cast<char*>(nul) - out;
      break;
    }
    n += want;
  }
  out[n] = 0;
  for (char* c = out; *c; ++c)
    if (*c == '\n') *c = ' ';
}

}  // namespace

// What the process's libraries left for the crash reporter: each image of the shared cache
// may have a __crash_info section (crashreporter_annotations_t: a version, then pointers to
// a message, a signature, a backtrace and a second message), where abort(), assertions,
// the Swift runtime, libdispatch and others put the reason before they stop the process.
// On a phone the reason is in the crash log; here it is logged with the fault.
void log_crash_messages() {
  const uint64_t base = loader::g_cache.base;
  uint32_t images[2];  // imagesOffset, imagesCount
  if (!base || !read_guest(base + 0x1c0, images, sizeof images) || images[1] > 20000) return;
  for (uint32_t i = 0; i < images[1]; ++i) {
    struct { uint64_t address, mod_time, inode; uint32_t path_offset, pad; } info;
    if (!read_guest(base + images[0] + i * sizeof info, &info, sizeof info)) return;
    const uint64_t img_addr = info.address + vm::kGuestSlide;
    uint32_t mh[8];  // mach_header_64: magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds
    if (!read_guest(img_addr, mh, sizeof mh) || mh[0] != 0xfeedfacf || mh[5] > (1u << 20)) continue;
    static uint8_t cmds[1u << 16];
    const uint32_t size = std::min<uint32_t>(mh[5], sizeof cmds);
    if (!read_guest(img_addr + sizeof mh, cmds, size)) continue;
    for (uint32_t at = 0, k = 0; k < mh[4] && at + 8 <= size; ++k) {
      uint32_t cmd, len;
      memcpy(&cmd, cmds + at, 4);
      memcpy(&len, cmds + at + 4, 4);
      if (len < 8 || len > size - at) break;
      if (cmd == 0x19 && len >= 72) {  // LC_SEGMENT_64, its sections after 72 bytes, 80 each
        uint32_t nsects;
        memcpy(&nsects, cmds + at + 64, 4);
        for (uint32_t n = 0; n < nsects && 72 + (n + 1) * 80ull <= len; ++n) {
          const uint8_t* sect = cmds + at + 72 + n * 80;
          if (strncmp(reinterpret_cast<const char*>(sect), "__crash_info", 16) != 0) continue;
          uint64_t addr, fields[5];
          memcpy(&addr, sect + 32, 8);
          if (!read_guest(addr + vm::kGuestSlide, fields, sizeof fields)) continue;
          static const char* const kNames[] = {nullptr, "message", "signature", "backtrace", "message 2"};
          for (int f = 1; f < 5; ++f) {
            if (!fields[f]) continue;
            char text[1024], path[256];
            read_guest_string(fields[f], text, sizeof text);
            read_guest_string(base + info.path_offset, path, sizeof path);
            const char* name = strrchr(path, '/');
            if (text[0]) logf("  %s's %s: %s", name ? name + 1 : path, kNames[f], text);
          }
        }
      }
      at += len;
    }
  }
}

namespace {

// --probe: debugging breakpoints in guest code. A probe logs the registers when its
// address is reached, up to its hit limit. The instruction is put back to run; a second
// breakpoint on the next instruction re-arms the probe (not after a branch: one hit).
struct Probe {
  uint64_t addr;
  uint32_t orig, next_orig;
  int hits_left;
  bool armed, rearm_armed;
  int reg;         // -1, or: also log the 8 bytes at x[reg] + off
  int64_t off;
  int64_t off2;    // INT64_MIN, or: and the 8 bytes at that value + off2
};
Probe g_probes[64];
int g_nprobes = 0;
constexpr uint32_t kProbeBrk = 0xD420FA00, kRearmBrk = 0xD420FA20, kSvcBrk = 0xD420FA40;  // brk #0x7d0 / #0x7d1 / #0x7d2

bool poke(uint64_t addr, uint32_t insn) { return vm::write_code(addr, &insn, 4); }

bool is_branch(uint32_t i) {
  return (i & 0x7C000000) == 0x14000000 ||  // b, bl
         (i & 0xFF000010) == 0x54000000 ||  // b.cond
         (i & 0x7E000000) == 0x34000000 ||  // cbz, cbnz
         (i & 0x7E000000) == 0x36000000 ||  // tbz, tbnz
         (i & 0xFE000000) == 0xD6000000;    // br, blr, ret (and the authenticated forms)
}

bool probe_hit(ucontext_t* uc) {
  uint64_t* regs = os::uc_regs(uc);
  uint64_t pc = os::uc_pc(uc);
  for (int k = 0; k < g_nprobes; ++k) {
    Probe& p = g_probes[k];
    if (pc == p.addr && p.armed) {
      logf("probe %#llx tid %d: x0 %#llx x1 %#llx x2 %#llx x3 %#llx x8 %#llx x9 %#llx x19 %#llx x20 %#llx lr %#llx",
           (unsigned long long)p.addr, static_cast<int>(os::gettid()), (unsigned long long)regs[0],
           (unsigned long long)regs[1], (unsigned long long)regs[2], (unsigned long long)regs[3],
           (unsigned long long)regs[8], (unsigned long long)regs[9], (unsigned long long)regs[19],
           (unsigned long long)regs[20], (unsigned long long)regs[30]);
      if (p.reg >= 0) {
        uint64_t a = regs[p.reg] + p.off, v = 0, v2 = 0;
        if (vm::range_in_guest(a, 8)) memcpy(&v, reinterpret_cast<void*>(a), 8);
        if (p.off2 != INT64_MIN && vm::range_in_guest(v + p.off2, 8))
          memcpy(&v2, reinterpret_cast<void*>(v + p.off2), 8);
        logf("  [x%d+%#llx] = %#llx%s%#llx", p.reg, (unsigned long long)p.off, (unsigned long long)v,
             p.off2 != INT64_MIN ? " -> " : " ", (unsigned long long)v2);
      }
      poke(p.addr, p.orig);
      p.armed = false;
      if (--p.hits_left > 0 && !is_branch(p.orig)) {
        memcpy(&p.next_orig, reinterpret_cast<void*>(p.addr + 4), 4);
        p.rearm_armed = poke(p.addr + 4, kRearmBrk);
      }
      return true;
    }
    if (pc == p.addr + 4 && p.rearm_armed) {
      poke(p.addr + 4, p.next_orig);
      p.rearm_armed = false;
      p.armed = poke(p.addr, kProbeBrk);
      return true;
    }
  }
  return false;
}

void crash_report(int sig, siginfo_t* si, ucontext_t* uc, const char* why) {
  const uint64_t* regs = os::uc_regs(uc);
  if (sig == SIGTRAP || sig == SIGSEGV) kevent::dump_recent();
  logf("ikernel: guest %s (%s pid %d): signal %d code %d pc %#llx lr %#llx sp %#llx fault %#llx", why,
       g_exe_path, proc::self_pid(), sig, si->si_code, (unsigned long long)os::uc_pc(uc), (unsigned long long)regs[30],
       (unsigned long long)os::uc_sp(uc), (unsigned long long)reinterpret_cast<uint64_t>(si->si_addr));
  for (int i = 0; i < 30; i += 4)
    logf("  x%-2d %016llx x%-2d %016llx x%-2d %016llx x%-2d %016llx", i,
         (unsigned long long)regs[i], i + 1, (unsigned long long)regs[i + 1], i + 2,
         (unsigned long long)(i + 2 < 31 ? regs[i + 2] : 0), i + 3,
         (unsigned long long)(i + 3 < 31 ? regs[i + 3] : 0));
  log_guest_frames(regs[29]);
  log_crash_messages();
}

// Apple implementation-defined system registers some cache code touches; emulated
// here because the host CPU has none of them.
bool emulate_sysreg(ucontext_t* uc) {
  uint64_t* regs = os::uc_regs(uc);
  auto& pc = os::uc_pc(uc);
  uint32_t insn;
  memcpy(&insn, reinterpret_cast<void*>(pc), 4);
  if ((insn & 0xFFD00000) != 0xD5100000) return false;  // MSR/MRS (op0=2/3)
  bool read = insn & (1u << 21);
  uint32_t reg = (insn >> 5) & 0xFFFF;
  uint32_t rt = insn & 31;
  uint64_t value = 0;
  switch (reg) {
    case 0xF78D:  // S3_6_C15_C1_5: SPRR/TPRO permission (JIT write protect): no-op
    case 0xDE85:  // S3_3_C13_C0_5: TPIDR2_EL0 (SME) when the host lacks it
      break;
    case 0xE7D6:  // S3_4_C15_C10_6: ACNTPCT_EL0
    case 0xE7D5:  // S3_4_C15_C10_5
#ifdef __APPLE__
      value = os::mach_abs_time();
#else
      value = commpage::absolute_time() - *reinterpret_cast<const uint64_t*>(vm::kCommpage + 0x88);
#endif
      break;
    default:
      return false;
  }
  if (read && rt != 31) regs[rt] = value;
  pc += 4;
  return true;
}

// kDumpSignal. The thread the process's signal reaches sends it on to each of the others,
// one at a time so that their lines do not mix, and then answers for itself.
void dump_guest_threads(siginfo_t* si, ucontext_t* uc) {
  int saved = errno;
  int self = os::gettid();
#ifdef __APPLE__
  // On macOS, pthread_kill sets si_code == 0 just like external kill(1), so guard fan-out
  // with an atomic flag to avoid recursive signal storms across threads.
  static std::atomic<bool> g_dumping{false};
  bool leader = (si->si_code <= 0) && !g_dumping.exchange(true, std::memory_order_acq_rel);
  if (leader) {
    for (auto& slot : g_live) {
      ThreadHost* th = slot.load(std::memory_order_acquire);
      if (!th || th->host_tid == self) continue;
      if (pthread_kill(th->host_pthread, kDumpSignal) == 0) {
        struct timespec ts = {0, 20 * 1000 * 1000};
        nanosleep(&ts, nullptr);
      }
    }
    g_dumping.store(false, std::memory_order_release);
  }
#else
  if (si->si_code == SI_USER) {
    int fd = open("/proc/self/task", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    char buf[4096];
    for (long n; fd >= 0 && (n = syscall(SYS_getdents64, fd, buf, sizeof buf)) > 0;) {
      for (long at = 0; at < n;) {
        // linux_dirent64: ino, off, reclen (u16 at 16), type, name (at 19)
        uint16_t len;
        memcpy(&len, buf + at + 16, 2);
        int tid = atoi(buf + at + 19);
        at += len;
        if (tid <= 0 || tid == self) continue;
        if (syscall(SYS_tgkill, syscall(SYS_getpid), tid, kDumpSignal) == 0) {
          struct timespec ts = {0, 20 * 1000 * 1000};
          nanosleep(&ts, nullptr);
        }
      }
    }
    if (fd >= 0) close(fd);
  }
#endif
  ThreadHost* th = current_thread();
  ucontext_t* g = vm::in_guest(os::uc_pc(uc)) ? uc : th ? th->in_call : nullptr;
  if (!g) {
    logf("ikernel: thread %d (%s pid %d): not in guest code", self, g_exe_path, proc::self_pid());
  } else {
    const uint64_t* regs = os::uc_regs(g);
    logf("ikernel: thread %d (%s pid %d): %s pc %#llx lr %#llx x16 %lld x0 %#llx x1 %#llx x2 %#llx", self,
         g_exe_path, proc::self_pid(), g == uc ? "running" : "in a call", (unsigned long long)os::uc_pc(g),
         (unsigned long long)regs[30], (long long)regs[16], (unsigned long long)regs[0],
         (unsigned long long)regs[1], (unsigned long long)regs[2]);
    log_guest_frames(regs[29]);
  }
  errno = saved;
}

}  // namespace

#ifdef __APPLE__
extern "C" uint64_t idroid_set_guest_tsd(ThreadHost* th, uint64_t tsd) {
  if (!tsd) tsd = reinterpret_cast<uint64_t>(&th->bootstrap_tsd[0]);
  if (th->tsd == tsd) return tsd;
  while (g_tsd_lock.test_and_set(std::memory_order_acquire)) {}
  tsd_remove_locked(th->tsd, th);
  th->tsd = tsd;
  tsd_insert_locked(tsd, th);
  g_tsd_lock.clear(std::memory_order_release);
  return tsd;
}
#endif

extern "C" ThreadHost* idroid_thread_host_for_enter() {
  // Always prefer host TLS (set in thread_prepare): calling current_thread() from a
  // regular pthread stack could probe its guard page at (sp & ~(256KiB - 1)).
  if (g_tls_th) return g_tls_th;
  return current_thread();
}

extern "C" void idroid_fast_svc_dispatch(ThreadHost* th, ucontext_t* uc) {
  call_enter(th, uc);
  trap::dispatch(uc);
  call_leave(th, uc);
}

extern "C" void idroid_signal_dispatch(int sig, siginfo_t* si, void* ctx) {
  auto* uc = static_cast<ucontext_t*>(ctx);
  uint64_t pc = os::uc_pc(uc);
  if (sig == kDumpSignal) {
    dump_guest_threads(si, uc);
    return;
  }
  if (sig == kSuspendSignal) {
    // thread_suspend_port: in guest code the thread stands here; in a call the suspender
    // takes the call's registers (call_state); elsewhere (on the way in or out of a call)
    // the suspender sends again.
    ThreadHost* th = current_thread();
    if (th && vm::in_guest(pc)) stop_if_suspended(th, uc);
    return;
  }
  if (int dsig = deliverable_linux_to_darwin(sig)) {
    // Capture guest sender PID before signalling autoreap, so deferred delivery still sees
    // the child's guest PID even if automatic reaping retires its Proc slot first.
    const int32_t sender_pid = translate_sender_pid(si);
    if (dsig == 20 /*SIGCHLD*/ && g_sigchld_autoreap.load(std::memory_order_acquire)) {
      __atomic_store_n(&g_need_reap_children, 1, __ATOMIC_RELEASE);
    }
    ThreadHost* th = current_thread();
    if (!th) th = g_tls_th;
    if (vm::in_guest(pc) && th && g_sigact_lock.exchange(1, std::memory_order_acquire) == 0) {
      GuestSigAction act = g_guest_actions[dsig];
      if (act.handler > 1 && (act.flags & kDarwinSaResethand)) {
        g_guest_actions[dsig] = {};
        if (dsig == 20) {
          g_sigchld_autoreap.store(false, std::memory_order_release);
          g_sigchld_caught.store(false, std::memory_order_release);
        }
        signal(sig, SIG_DFL);
      }
      g_sigact_lock.store(0, std::memory_order_release);
      if (act.handler > 1 && act.tramp) {
        uint32_t saved_mask = th->guest_sigmask;
        if (deliver_guest_signal_frame(th, uc, dsig, act, si, sender_pid, saved_mask, true)) return;
      }
      return;
    }
    if (dsig == 20 && g_sigchld_autoreap.load(std::memory_order_acquire) &&
        !g_sigchld_caught.load(std::memory_order_acquire)) {
      return;
    }
    if (si) g_pending_siginfo[dsig] = *si;
    g_pending_sender_pid[dsig] = sender_pid;
    uint32_t bit = 1u << (dsig - 1);
    if (th) __atomic_fetch_or(&th->pending_sigs, bit, __ATOMIC_RELEASE);
    else __atomic_fetch_or(&g_pending_guest_sigs, bit, __ATOMIC_RELEASE);
    return;
  }
  // A write into memory that is being made shareable: it waited, and goes again.
  if ((sig == SIGSEGV || sig == SIGBUS) && vm::write_held(reinterpret_cast<uint64_t>(si->si_addr))) return;
  // Lazily realize a cross-task mach_vm_map / mach_vm_remap published into this task.
  if ((sig == SIGSEGV || sig == SIGBUS) && memobj::on_remote_fault(reinterpret_cast<uint64_t>(si->si_addr))) return;
  // A write into a write-protected CoW snapshot range: restore writability and retry.
  // (On macOS ARM64, protection faults on mapped pages arrive as SIGBUS with BUS_ADRERR or SIGSEGV.)
  if ((sig == SIGSEGV || sig == SIGBUS) &&
      memobj::handle_write_fault(sig, si->si_code, pc, reinterpret_cast<uint64_t>(si->si_addr))) return;
  // A fault accessing a guest word in store32 or cas32 returns -1.
  if ((sig == SIGSEGV || sig == SIGBUS) &&
      pc >= reinterpret_cast<uint64_t>(idroid_guest_word_fault_lo) &&
      pc < reinterpret_cast<uint64_t>(idroid_guest_word_fault_hi)) {
    os::uc_pc(uc) = reinterpret_cast<uint64_t>(idroid_guest_word_recover);
    return;
  }
  if (!vm::in_guest(pc)) {
    const uint64_t* regs = os::uc_regs(uc);
    // A fault in the kernel itself: report and die with the default action.
    logf("ikernel: host fault signal %d pc %#llx lr %#llx addr %#llx (%s)", sig, (unsigned long long)pc,
         (unsigned long long)regs[30],
         (unsigned long long)reinterpret_cast<uint64_t>(si->si_addr), g_exe_path);
    uint64_t fp = regs[29];
    for (int i = 0; i < 12 && fp && !(fp & 7); ++i) {
      uint64_t f[2];
      memcpy(f, reinterpret_cast<void*>(fp), 16);
      logf("  host frame %d %#llx", i, (unsigned long long)f[1]);
      if (f[0] <= fp) break;
      fp = f[0];
    }
    if (si->si_code <= 0) {
      // Sent by kill(1): dump guest stacks of threads waiting in syscalls and recent kevents.
      for (auto& slot : g_live) {
        ThreadHost* lt = slot.load(std::memory_order_acquire);
        if (!lt) continue;
        ucontext_t* guc = lt->in_call;
        if (guc && vm::in_guest(os::uc_pc(guc))) {
          const uint64_t* gregs = os::uc_regs(guc);
          logf("  guest tid %d pc %#llx lr %#llx", lt->host_tid,
               (unsigned long long)os::uc_pc(guc),
               (unsigned long long)gregs[30]);
          log_guest_frames(gregs[29]);
        }
      }
      kevent::dump_recent();
    }
    signal(sig, SIG_DFL);
    return;
  }
  proc::stay_if_ending();  // (nor does a fault of such a thread count)
  switch (sig) {
    case SIGSYS: {
      ThreadHost* th = current_thread();
      if (th) call_enter(th, uc);
      trap::dispatch(uc);
      if (th) {
        call_leave(th, uc);
        // Linux rt_sigreturn restores uc_sigmask on return from SIGSYS; mirror the
        // thread's final Darwin mask so sigprocmask/sigreturn/signal delivery persist.
        apply_darwin_mask_to_sigset(th->guest_sigmask, &uc->uc_sigmask);
      }
      return;
    }
    case SIGILL:
      if (si->si_code == ILL_ILLOPC && isa_compat::emulate(uc)) return;
      if (emulate_sysreg(uc)) return;
      crash_report(sig, si, uc, "illegal instruction");
      break;
    case SIGTRAP: {
#ifdef __APPLE__
      uint32_t insn = 0;
      if (read_guest(pc, &insn, 4) && insn == kSvcBrk) {
        // Rewritten `svc #0x80` -> `brk #0x7d2`: advance pc past instruction before dispatch!
        os::uc_pc(uc) = pc + 4;
        ThreadHost* th = current_thread();
        if (th) call_enter(th, uc);
        trap::dispatch(uc);
        if (th) call_leave(th, uc);
        return;
      }
#endif
      if (probe_hit(uc)) return;
      crash_report(sig, si, uc, "breakpoint (brk)");
      break;
    }
    default:
      crash_report(sig, si, uc, "fault");
      break;
  }
  trap::guest_crashed(sig);
}

void probe_add(uint64_t addr, int hits, int reg, int64_t off, int64_t off2) {
  if (g_nprobes < 64) g_probes[g_nprobes++] = {addr, 0, 0, hits, false, false, reg, off, off2};
}

bool g_probes_on = false;
std::atomic<uint32_t> g_probe_traps{0};
uint32_t g_probe_after = 2000;  // --probe-after N: arm at the program's Nth trap
extern int g_npokes;
void probes_arm();
void probes_enable(bool on) {
  g_probes_on = on;
  g_probe_traps = 0;  // counted from this program's start
}
bool probes_configured() { return g_nprobes > 0 || g_npokes > 0; }
void probe_tick() {
  if (g_probes_on && (g_nprobes || g_npokes) && g_probe_traps.fetch_add(1) == g_probe_after) probes_arm();
}

// --poke ADDR=INSN: an instruction written over guest code (experiments before a patch
// goes into tools/fwprep/cache.go); applied with the probes.
struct Poke { uint64_t addr; uint32_t insn; };
Poke g_pokes[16];
int g_npokes = 0;
void poke_add(uint64_t addr, uint32_t insn) {
  if (g_npokes < 16) g_pokes[g_npokes++] = {addr, insn};
}

void probes_arm() {
  for (int k = 0; k < g_npokes; ++k)
    logf("ikernel: poke %#llx = %#x: %s", (unsigned long long)g_pokes[k].addr, g_pokes[k].insn,
         poke(g_pokes[k].addr, g_pokes[k].insn) ? "done" : "cannot write");
  for (int k = 0; k < g_nprobes; ++k) {
    Probe& p = g_probes[k];
    memcpy(&p.orig, reinterpret_cast<void*>(p.addr), 4);
    p.armed = poke(p.addr, kProbeBrk);
    logf("ikernel: probe %#llx (%#x): %s", (unsigned long long)p.addr, p.orig, p.armed ? "armed" : "cannot write");
  }
}

void install_signal_handlers() {
  isa_compat::init();
  struct sigaction sa{};
  sa.sa_sigaction = reinterpret_cast<void (*)(int, siginfo_t*, void*)>(idroid_signal_entry);
  sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
  sigemptyset(&sa.sa_mask);
  for (int s : {SIGSYS, SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE})
    if (sigaction(s, &sa, nullptr) != 0) fatal("sigaction %d", s);
  sa.sa_flags |= SA_RESTART;
  if (sigaction(kDumpSignal, &sa, nullptr) != 0) fatal("sigaction %d", kDumpSignal);
  if (sigaction(kSuspendSignal, &sa, nullptr) != 0) fatal("sigaction %d", kSuspendSignal);
#ifdef __APPLE__
  signal(SIGPIPE, SIG_IGN);
#endif
  dump_signal_mask(SIG_BLOCK);
}

int guest_sigaction(int dsig, uint64_t nsa_addr, uint64_t osa_addr) {
  if (dsig < 1 || dsig > 31) return d::EINVAL_;
  if (nsa_addr && (dsig == 9 || dsig == 17)) return d::EINVAL_;
  if (osa_addr && !vm::range_in_guest(osa_addr, 16)) return d::EFAULT_;
  if (nsa_addr && !vm::range_in_guest(nsa_addr, 24)) return d::EFAULT_;

  GuestSigAction old_act{};
  GuestSigAction new_act{};
  if (nsa_addr) {
    const auto* src = reinterpret_cast<const uint8_t*>(nsa_addr);
    memcpy(&new_act.handler, src + 0, 8);
    memcpy(&new_act.tramp, src + 8, 8);
    memcpy(&new_act.mask, src + 16, 4);
    memcpy(&new_act.flags, src + 20, 4);
    new_act.mask &= ~kUncatchableDarwinMask;
  }

  {
    SigActHold h;
    old_act = g_guest_actions[dsig];
    if (old_act.handler == 0 && is_deliverable_darwin_sig(dsig)) {
      int lsig = proc::darwin_signal_to_linux(dsig);
      struct sigaction cur{};
      if (lsig > 0 && sigaction(lsig, nullptr, &cur) == 0 && cur.sa_handler == SIG_IGN)
        old_act.handler = 1;
    }
    if (nsa_addr) {
      g_guest_actions[dsig] = new_act;
      if (is_deliverable_darwin_sig(dsig)) {
        int lsig = proc::darwin_signal_to_linux(dsig);
        if (lsig > 0) {
          struct sigaction sa{};
          sigemptyset(&sa.sa_mask);
          if (dsig == 20 /*SIGCHLD*/) {
            bool autoreap = (new_act.handler == 1) || ((new_act.flags & kDarwinSaNocldwait) != 0);
            bool caught = (new_act.handler > 1 && new_act.tramp && vm::in_guest(new_act.tramp));
            g_sigchld_autoreap.store(autoreap, std::memory_order_release);
            g_sigchld_caught.store(caught, std::memory_order_release);
            if (autoreap) __atomic_store_n(&g_need_reap_children, 1, __ATOMIC_RELEASE);
            // Never forward SIG_IGN or SA_NOCLDWAIT on SIGCHLD to Linux: kernel auto-reaping
            // would bypass ikernel's waitpid cleanup and leak shared Proc table slots.
            // When SIGCHLD is not caught by the guest (SIG_DFL, SIG_IGN, or SIG_DFL|SA_NOCLDWAIT),
            // keep Linux SIG_DFL so exiting children never interrupt blocking syscalls (read,
            // poll, select, pselect, nanosleep, ...) with EINTR; ikernel reaps zombies internally.
            if (!caught) {
              sa.sa_handler = SIG_DFL;
              if (new_act.flags & kDarwinSaNocldstop) sa.sa_flags |= SA_NOCLDSTOP;
              sigaction(lsig, &sa, nullptr);
            } else {
              sa.sa_sigaction = reinterpret_cast<void (*)(int, siginfo_t*, void*)>(idroid_signal_entry);
              sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
              if (new_act.flags & kDarwinSaNodefer) sa.sa_flags |= SA_NODEFER;
              if (new_act.flags & kDarwinSaNocldstop) sa.sa_flags |= SA_NOCLDSTOP;
              apply_darwin_mask_to_sigset(new_act.mask, &sa.sa_mask);
              sigaction(lsig, &sa, nullptr);
            }
          } else if (new_act.handler == 0 || new_act.handler == 1) {
            sa.sa_handler = (new_act.handler == 1) ? SIG_IGN : SIG_DFL;
            sigaction(lsig, &sa, nullptr);
          } else if (new_act.tramp && vm::in_guest(new_act.tramp)) {
            // Do not set Linux SA_RESTART: caught signals must interrupt blocking host
            // syscalls so call_leave delivers the guest handler immediately; eligible
            // syscalls with guest SA_RESTART are rewound in deliver_pending_guest_signal.
            sa.sa_sigaction = reinterpret_cast<void (*)(int, siginfo_t*, void*)>(idroid_signal_entry);
            sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
            if (new_act.flags & kDarwinSaNodefer) sa.sa_flags |= SA_NODEFER;
            apply_darwin_mask_to_sigset(new_act.mask, &sa.sa_mask);
            sigaction(lsig, &sa, nullptr);
          }
        }
      }
    }
  }

  if (osa_addr) {
    auto* dst = reinterpret_cast<uint8_t*>(osa_addr);
    memset(dst, 0, 16);
    memcpy(dst + 0, &old_act.handler, 8);
    memcpy(dst + 8, &old_act.mask, 4);
    memcpy(dst + 12, &old_act.flags, 4);
  }
  return 0;
}

int guest_sigprocmask(ThreadHost* th, int how, uint64_t set_addr, uint64_t oset_addr) {
  if (oset_addr && !vm::range_in_guest(oset_addr, 4)) return d::EFAULT_;
  if (set_addr && !vm::range_in_guest(set_addr, 4)) return d::EFAULT_;
  if (set_addr && how != 1 && how != 2 && how != 3) return d::EINVAL_;
  uint32_t old = th ? th->guest_sigmask : read_host_sigmask_darwin();
  if (oset_addr) memcpy(reinterpret_cast<void*>(oset_addr), &old, 4);
  if (set_addr) {
    uint32_t dmask = 0;
    memcpy(&dmask, reinterpret_cast<const void*>(set_addr), 4);
    dmask &= ~kUncatchableDarwinMask;
    uint32_t next = old;
    if (how == 1 /*SIG_BLOCK*/) next = old | dmask;
    else if (how == 2 /*SIG_UNBLOCK*/) next = old & ~dmask;
    else next = dmask;
    if (th) th->guest_sigmask = next;
    sync_host_sigmask(next);
  }
  return 0;
}

int guest_sigsuspend(ThreadHost* th, uint32_t dmask) {
  dmask &= ~kUncatchableDarwinMask;
  const uint32_t old_dmask = th ? th->guest_sigmask : read_host_sigmask_darwin();
  // Block all deliverable host signals before checking pending bits so a signal arriving
  // right before ::sigsuspend cannot be queued without waking the wait (lost wakeup).
  sigset_t all_deliv{}, saved_lmask{}, lmask{};
  sigemptyset(&all_deliv);
  for (int dsig : kDeliverableDarwinSigs) {
    int lsig = proc::darwin_signal_to_linux(dsig);
    if (lsig > 0) sigaddset(&all_deliv, lsig);
  }
  pthread_sigmask(SIG_BLOCK, &all_deliv, &saved_lmask);
  lmask = saved_lmask;
  apply_darwin_mask_to_sigset(dmask, &lmask);

  for (;;) {
    if (__atomic_exchange_n(&g_need_reap_children, 0, __ATOMIC_ACQ_REL) ||
        (g_sigchld_autoreap.load(std::memory_order_acquire) &&
         !g_sigchld_caught.load(std::memory_order_acquire) && proc::take_child_exited())) {
      proc::reap_auto_reaped_children();
    }
    uint32_t th_pend = th ? __atomic_load_n(&th->pending_sigs, __ATOMIC_ACQUIRE) : 0;
    uint32_t gl_pend = __atomic_load_n(&g_pending_guest_sigs, __ATOMIC_ACQUIRE);
    if (((th_pend | gl_pend) & ~dmask) != 0) {
      if (th) {
        th->sigsuspend_restore_mask = old_dmask;
        th->sigsuspend_temp_mask = dmask;
        th->has_sigsuspend_restore = 1;
      }
      pthread_sigmask(SIG_SETMASK, &saved_lmask, nullptr);
      return d::EINTR_;
    }
    ::sigsuspend(&lmask);
  }
}

int guest_sigaltstack(ThreadHost* th, uint64_t nss_addr, uint64_t oss_addr) {
  if (oss_addr && !vm::range_in_guest(oss_addr, sizeof(DarwinSigAltStack))) return d::EFAULT_;
  if (nss_addr && !vm::range_in_guest(nss_addr, sizeof(DarwinSigAltStack))) return d::EFAULT_;
  if (oss_addr) {
    DarwinSigAltStack oss{};
    if (th) {
      oss.ss_sp = th->altstack_sp;
      oss.ss_size = th->altstack_size;
      oss.ss_flags = th->altstack_flags | (th->on_altstack ? kDarwinSsOnstack : 0);
    } else {
      oss.ss_flags = kDarwinSsDisable;
    }
    memcpy(reinterpret_cast<void*>(oss_addr), &oss, sizeof oss);
  }
  if (nss_addr && th) {
    if (th->on_altstack) return d::EPERM_;
    DarwinSigAltStack nss{};
    memcpy(&nss, reinterpret_cast<const void*>(nss_addr), sizeof nss);
    if (nss.ss_flags & ~kDarwinSsDisable) return d::EINVAL_;
    if (nss.ss_flags & kDarwinSsDisable) {
      th->altstack_sp = 0;
      th->altstack_size = 0;
      th->altstack_flags = kDarwinSsDisable;
    } else {
      if (nss.ss_size < 32768) return d::ENOMEM_;
      th->altstack_sp = nss.ss_sp;
      th->altstack_size = nss.ss_size;
      th->altstack_flags = 0;
    }
  }
  return 0;
}

bool guest_sigreturn(ThreadHost* th, ucontext_t* uc, uint64_t uctx_addr, int infostyle, int* err_out) {
  *err_out = 0;
  if (uctx_addr == 0) {
    uint32_t style = static_cast<uint32_t>(infostyle);
    if (th) {
      if (style == kUcSetAltStack) th->on_altstack = 1;
      else if (style == kUcResetAltStack) th->on_altstack = 0;
    }
    return false;
  }
  if (!vm::range_in_guest(uctx_addr, sizeof(DarwinUContext64))) {
    *err_out = d::EFAULT_;
    return false;
  }
  DarwinUContext64 duc{};
  memcpy(&duc, reinterpret_cast<const void*>(uctx_addr), sizeof duc);
  if (!vm::range_in_guest(duc.uc_mcontext, sizeof(DarwinMContext64))) {
    *err_out = d::EFAULT_;
    return false;
  }
  DarwinMContext64 dmc{};
  memcpy(&dmc, reinterpret_cast<const void*>(duc.uc_mcontext), sizeof dmc);
  if (!vm::in_guest(dmc.ss.pc)) {
    *err_out = d::EINVAL_;
    return false;
  }

  uint64_t* regs = os::uc_regs(uc);
  for (int i = 0; i < 29; ++i) regs[i] = dmc.ss.x[i];
  regs[29] = dmc.ss.fp;
  regs[30] = dmc.ss.lr;
  os::uc_sp(uc) = dmc.ss.sp;
  os::uc_pc(uc) = dmc.ss.pc;
  auto& pstate = os::uc_pstate(uc);
  pstate = (static_cast<uint64_t>(pstate) & ~0xf0000000ull) |
           (static_cast<uint64_t>(dmc.ss.cpsr) & 0xf0000000ull);

  if (th && uc == &th->fast_uc) {
    memcpy(th->fast_q, dmc.ns.v, sizeof dmc.ns.v);
  } else {
#ifdef __APPLE__
    memcpy(uc->uc_mcontext->__ns.__v, dmc.ns.v, sizeof dmc.ns.v);
    uc->uc_mcontext->__ns.__fpsr = dmc.ns.fpsr;
    uc->uc_mcontext->__ns.__fpcr = dmc.ns.fpcr;
#else
    if (fpsimd_context* fp = find_fpsimd(uc->uc_mcontext)) {
      memcpy(fp->vregs, dmc.ns.v, sizeof dmc.ns.v);
      fp->fpsr = dmc.ns.fpsr;
      fp->fpcr = dmc.ns.fpcr;
    }
#endif
  }

  uint32_t restored_mask = duc.uc_sigmask & ~kUncatchableDarwinMask;
  if (th) {
    th->on_altstack = (duc.uc_onstack != 0) ? 1 : 0;
    th->guest_sigmask = restored_mask;
  }
  sync_host_sigmask(restored_mask);
  return true;
}

bool guest_signal_is_caught(int dsig) {
  if (dsig < 1 || dsig > 31 || !is_deliverable_darwin_sig(dsig)) return false;
  SigActHold h;
  return g_guest_actions[dsig].handler > 1 && g_guest_actions[dsig].tramp != 0;
}

bool guest_signal_has_pending(ThreadHost* th) {
  uint32_t mask = th ? th->guest_sigmask : 0;
  uint32_t th_pend = th ? __atomic_load_n(&th->pending_sigs, __ATOMIC_ACQUIRE) : 0;
  uint32_t gl_pend = __atomic_load_n(&g_pending_guest_sigs, __ATOMIC_ACQUIRE);
  return ((th_pend | gl_pend) & ~mask) != 0;
}

bool guest_sigchld_autoreap() {
  return g_sigchld_autoreap.load(std::memory_order_acquire);
}

void guest_signals_set_mask(ThreadHost* th, uint32_t dmask) {
  dmask &= ~kUncatchableDarwinMask;
  if (th) th->guest_sigmask = dmask;
  sync_host_sigmask(dmask);
}

void guest_signals_reset_default(uint32_t dmask) {
  SigActHold h;
  for (int dsig : kDeliverableDarwinSigs) {
    if (!(dmask & (1u << (dsig - 1)))) continue;
    g_guest_actions[dsig] = {};
    if (dsig == 20) {
      g_sigchld_autoreap.store(false, std::memory_order_release);
      g_sigchld_caught.store(false, std::memory_order_release);
    }
    int lsig = proc::darwin_signal_to_linux(dsig);
    if (lsig > 0) signal(lsig, SIG_DFL);
  }
}

void guest_signals_on_fork(ThreadHost* th) {
  g_sigact_lock.store(0, std::memory_order_relaxed);
  __atomic_store_n(&g_pending_guest_sigs, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_need_reap_children, 0, __ATOMIC_RELAXED);
  memset(g_pending_sender_pid, 0, sizeof g_pending_sender_pid);
  if (th) {
    th->pending_sigs = 0;
    th->has_sigsuspend_restore = 0;
    th->can_restart = 0;
    th->thread_port_key = 0;
  }
}

void guest_signals_on_exec(ThreadHost* th) {
  {
    SigActHold h;
    for (int dsig = 1; dsig <= 31; ++dsig) {
      if (g_guest_actions[dsig].handler > 1) {
        g_guest_actions[dsig] = {};
        if (dsig == 20) {
          g_sigchld_autoreap.store(false, std::memory_order_release);
          g_sigchld_caught.store(false, std::memory_order_release);
        }
        if (is_deliverable_darwin_sig(dsig)) {
          int lsig = proc::darwin_signal_to_linux(dsig);
          if (lsig > 0) signal(lsig, SIG_DFL);
        }
      }
    }
  }
  __atomic_store_n(&g_pending_guest_sigs, 0, __ATOMIC_RELAXED);
  __atomic_store_n(&g_need_reap_children, 0, __ATOMIC_RELAXED);
  memset(g_pending_sender_pid, 0, sizeof g_pending_sender_pid);
  if (th) {
    th->pending_sigs = 0;
    th->has_sigsuspend_restore = 0;
    th->can_restart = 0;
    th->on_altstack = 0;
    th->altstack_sp = 0;
    th->altstack_size = 0;
    th->altstack_flags = kDarwinSsDisable;
    th->thread_port_key = 0;
  }
}

void install_seccomp() {
#ifndef __APPLE__
  // Trap every syscall whose pc is in [kGuestLo, kGuestHi): the guest's code.
  struct sock_filter f[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, instruction_pointer) + 4),
      BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, static_cast<uint32_t>(vm::kGuestLo >> 32), 0, 2),
      BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, static_cast<uint32_t>(vm::guest_hi() >> 32), 1, 0),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_TRAP),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
  };
  struct sock_fprog prog = {sizeof f / sizeof f[0], f};
  if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) fatal("no_new_privs");
  // TSYNC: every thread of the process gets the filter.
  if (syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &prog) != 0)
    fatal("seccomp: %s", strerror(errno));
#endif
}

}  // namespace idroid
