// SPDX-License-Identifier: GPL-3.0-or-later

// macOS-only Mach VM, sysctl, and libproc wrappers isolated from the rest of ikernel so
// host <mach/message.h> and <sys/proc.h> macros/types never collide with guest Darwin defs.
#ifdef __APPLE__

#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/mach_vm.h>
#include <sys/mman.h>
#include <sys/proc.h>
#include <sys/sysctl.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>

namespace idroid::os {

struct VmRegion {
  uint64_t start;
  uint64_t size;
  uint64_t offset;
  int prot;
  bool is_shared;
  bool is_file;
};

uint64_t total_ram() {
  uint64_t mem = 0;
  size_t sz = sizeof(mem);
  if (sysctlbyname("hw.memsize", &mem, &sz, nullptr, 0) == 0 && mem) return mem;
  return 16ull << 30;
}

bool read_self_mem(uint64_t addr, void* out, size_t n) {
  mach_vm_size_t got = 0;
  return mach_vm_read_overwrite(mach_task_self(), addr, n,
                                reinterpret_cast<mach_vm_address_t>(out), &got) == KERN_SUCCESS &&
         got == n;
}

size_t read_self_mem_partial(uint64_t addr, void* out, size_t n) {
  mach_vm_size_t got = 0;
  if (mach_vm_read_overwrite(mach_task_self(), addr, n,
                             reinterpret_cast<mach_vm_address_t>(out), &got) != KERN_SUCCESS)
    return 0;
  return static_cast<size_t>(got);
}

bool write_self_mem(uint64_t dst, const void* src, size_t n) {
  mach_vm_size_t got = 0;
  return mach_vm_read_overwrite(mach_task_self(), reinterpret_cast<mach_vm_address_t>(src), n,
                                dst, &got) == KERN_SUCCESS &&
         got == n;
}

bool vm_remap_self(uint64_t src, uint64_t len, uint64_t dst, bool inherit_share) {
  mach_vm_address_t target = dst;
  vm_prot_t cur = 0, maxp = 0;
  return mach_vm_remap(mach_task_self(), &target, len, 0,
                       VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), src, FALSE,
                       &cur, &maxp, inherit_share ? VM_INHERIT_SHARE : VM_INHERIT_COPY) == KERN_SUCCESS;
}

bool vm_query_region(uint64_t addr, uint64_t limit, VmRegion* out) {
  mach_vm_address_t cur = addr;
  mach_vm_size_t sz = 0;
  natural_t depth = 1;
  while (cur < limit) {
    vm_region_submap_info_data_64_t info{};
    mach_msg_type_number_t cnt = VM_REGION_SUBMAP_INFO_COUNT_64;
    if (mach_vm_region_recurse(mach_task_self(), &cur, &sz, &depth,
                               reinterpret_cast<vm_region_recurse_info_t>(&info), &cnt) != KERN_SUCCESS)
      return false;
    if (info.is_submap) {
      depth++;
      continue;
    }
    int prot = ((info.protection & VM_PROT_READ) ? PROT_READ : 0) |
               ((info.protection & VM_PROT_WRITE) ? PROT_WRITE : 0) |
               ((info.protection & VM_PROT_EXECUTE) ? PROT_EXEC : 0);
    // On XNU, a single-mapped MAP_SHARED file reports SM_PRIVATE with inheritance=VM_INHERIT_SHARE
    // and external_pager=1, shadow_depth=0; MAP_SHARED|MAP_ANON reports SM_EMPTY with VM_INHERIT_SHARE.
    bool shared = (info.inheritance == VM_INHERIT_SHARE ||
                   info.share_mode == SM_SHARED || info.share_mode == SM_TRUESHARED ||
                   info.share_mode == SM_SHARED_ALIASED ||
                   (info.external_pager && info.shadow_depth == 0 && info.share_mode != SM_COW));
    out->start = cur;
    out->size = sz;
    out->offset = info.offset;
    out->prot = prot;
    out->is_shared = shared;
    out->is_file = (info.external_pager != 0);
    return true;
  }
  return false;
}

bool process_is_zombie(pid_t pid) {
  struct proc_bsdshortinfo bi{};
  int n = proc_pidinfo(pid, PROC_PIDT_SHORTBSDINFO, 0, &bi, sizeof(bi));
  return n <= 0 || bi.pbsi_status == SZOMB;
}

bool process_alive(pid_t pid) {
  if (pid <= 0) return false;
  struct proc_bsdshortinfo bi{};
  errno = 0;
  int n = proc_pidinfo(pid, PROC_PIDT_SHORTBSDINFO, 0, &bi, sizeof(bi));
  if (n > 0) return bi.pbsi_status != SZOMB;
  if (errno == ESRCH) return false;
  // Fallback via sysctl KERN_PROC_PID if proc_pidinfo did not report ESRCH.
  struct kinfo_proc kp{};
  int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
  size_t ksz = sizeof(kp);
  if (sysctl(mib, 4, &kp, &ksz, nullptr, 0) == 0)
    return ksz >= sizeof(kp) && kp.kp_proc.p_stat != SZOMB;
  return true;
}

struct Gap { uint64_t lo, hi; };

int vm_reserve_free_gaps(uint64_t lo, uint64_t hi, uint64_t align, uint64_t min_size,
                         Gap* out, int max_out) {
  const uint64_t kMargin = 0x4000000ull;  // 64 MiB margin from host xzone mappings
  int count = 0;
  uint64_t prev = lo;

  auto try_gap = [&](uint64_t g_lo, uint64_t g_hi, bool adj_lo, bool adj_hi) {
    if (count >= max_out) return;
    uint64_t a = adj_lo ? g_lo + kMargin : g_lo;
    uint64_t b = adj_hi && g_hi > kMargin ? g_hi - kMargin : g_hi;
    if (b <= a) return;
    a = (a + align - 1) & ~(align - 1);
    b = b & ~(align - 1);
    if (b <= a || (b - a) < min_size) return;
    mach_vm_address_t target = a;
    if (mach_vm_allocate(mach_task_self(), &target, b - a, VM_FLAGS_FIXED) == KERN_SUCCESS) {
      mprotect(reinterpret_cast<void*>(target), b - a, PROT_NONE);
      out[count++] = {a, b};
    }
  };

  mach_vm_address_t cur = lo;
  mach_vm_size_t sz = 0;
  natural_t depth = 1;
  bool seen_any = false;
  while (cur < hi) {
    vm_region_submap_info_data_64_t info{};
    mach_msg_type_number_t cnt = VM_REGION_SUBMAP_INFO_COUNT_64;
    if (mach_vm_region_recurse(mach_task_self(), &cur, &sz, &depth,
                               reinterpret_cast<vm_region_recurse_info_t>(&info), &cnt) != KERN_SUCCESS)
      break;
    if (info.is_submap) {
      depth++;
      continue;
    }
    if (cur >= hi) break;
    if (cur > prev) try_gap(prev, cur, seen_any, true);
    seen_any = true;
    if (cur + sz > prev) prev = cur + sz;
    cur += sz;
  }
  if (prev < hi) try_gap(prev, hi, seen_any, false);
  return count;
}

uint64_t mach_abs_time() { return mach_absolute_time(); }

void timebase_info(uint64_t* numer, uint64_t* denom) {
  mach_timebase_info_data_t tb{1, 1};
  mach_timebase_info(&tb);
  *numer = tb.numer ? tb.numer : 1;
  *denom = tb.denom ? tb.denom : 1;
}

uint64_t timebase_freq() {
  uint64_t numer = 1, denom = 1;
  timebase_info(&numer, &denom);
  return 1000000000ull * denom / numer;
}

}  // namespace idroid::os

#endif
