// SPDX-License-Identifier: GPL-3.0-or-later

#include "vm.h"

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <mutex>

#include "log.h"
#include "memobj.h"
#include "os_compat.h"
#include "shm.h"

namespace idroid::vm {
#ifdef __APPLE__
HeapRange g_heap_gaps[8];
int g_nheap_gaps = 0;
HeapRange g_mr0 = {0, 0}, g_mr1 = {0, 0};
uint64_t g_heap_alloc_lo = 0;
uint64_t g_heap_alloc_hi = 0;
#endif
namespace {

constexpr uint64_t kPages = (kGuestHi - kGuestLo) / kPage;
uint64_t g_bits[kPages / 64];  // 1 = used
#ifdef __APPLE__
constexpr uint64_t kHeapZonePages = (kHeapZoneHi - kHeapZoneLo) / kPage;
uint64_t g_heap_bits[kHeapZonePages / 64];  // 1 = used (host regions start 1 and stay 1)
#endif
std::atomic_flag g_lock = ATOMIC_FLAG_INIT;
uint64_t g_alloc_cur = 0;  // next-fit page cursor for kAllocHint
uint64_t g_heap_cur = 0;   // next-fit page cursor for heap_range_lo()

constexpr int kMaxRoRanges = 256;
Range g_ro_ranges[kMaxRoRanges];
int g_nro_ranges = 0;
uint64_t g_ro_lo = 0, g_ro_hi = 0;
std::atomic<bool> g_ro_dirty{false};

bool overlaps_ro_cache(uint64_t addr, uint64_t len) {
  int n = g_nro_ranges;
  if (!n || !len) return false;
  uint64_t end = addr + len;
  if (end <= g_ro_lo || addr >= g_ro_hi) return false;
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (g_ro_ranges[mid].hi <= addr) lo = mid + 1;
    else hi = mid;
  }
  return lo < n && g_ro_ranges[lo].lo < end;
}

bool any_used(uint64_t lo_addr, uint64_t hi_addr) {
  if (hi_addr <= lo_addr) return false;
  uint64_t p = (lo_addr - kGuestLo) / kPage;
  uint64_t end = (hi_addr - kGuestLo) / kPage;
  uint64_t w = p >> 6, w_end = end >> 6;
  if (w == w_end) {
    uint64_t mask = ((1ull << (end - p)) - 1) << (p & 63);
    return (g_bits[w] & mask) != 0;
  }
  if (p & 63) {
    if (g_bits[w] & (~0ull << (p & 63))) return true;
    ++w;
  }
  for (; w < w_end; ++w)
    if (g_bits[w]) return true;
  if (end & 63) {
    if (g_bits[w_end] & ((1ull << (end & 63)) - 1)) return true;
  }
  return false;
}

struct Guard {
  Guard() { while (g_lock.test_and_set(std::memory_order_acquire)) {} }
  ~Guard() { g_lock.clear(std::memory_order_release); }
};

// Returns the first used page index in [p, p + n) of bitmap `bits`, or UINT64_MAX if all free.
uint64_t first_used_in_bits(const uint64_t* bits, uint64_t p, uint64_t n) {
  uint64_t end = p + n;
  uint64_t w = p >> 6, w_end = end >> 6;
  if (w == w_end) {
    uint64_t mask = ((1ull << n) - 1) << (p & 63);
    uint64_t v = bits[w] & mask;
    return v ? (w << 6) + static_cast<uint64_t>(__builtin_ctzll(v)) : UINT64_MAX;
  }
  if (p & 63) {
    uint64_t mask = ~0ull << (p & 63);
    uint64_t v = bits[w] & mask;
    if (v) return (w << 6) + static_cast<uint64_t>(__builtin_ctzll(v));
    ++w;
  }
  for (; w < w_end; ++w) {
    if (bits[w]) return (w << 6) + static_cast<uint64_t>(__builtin_ctzll(bits[w]));
  }
  if (end & 63) {
    uint64_t mask = (1ull << (end & 63)) - 1;
    uint64_t v = bits[w_end] & mask;
    if (v) return (w_end << 6) + static_cast<uint64_t>(__builtin_ctzll(v));
  }
  return UINT64_MAX;
}

void set_bits_range(uint64_t* bits, uint64_t p, uint64_t n, bool v) {
  if (!n) return;
  uint64_t end = p + n;
  uint64_t w = p >> 6, w_end = end >> 6;
  if (w == w_end) {
    uint64_t mask = ((1ull << (end - p)) - 1) << (p & 63);
    if (v) { if ((bits[w] & mask) != mask) bits[w] |= mask; }
    else { if (bits[w] & mask) bits[w] &= ~mask; }
    return;
  }
  if (p & 63) {
    uint64_t mask = ~0ull << (p & 63);
    if (v) { if ((bits[w] & mask) != mask) bits[w] |= mask; }
    else { if (bits[w] & mask) bits[w] &= ~mask; }
    ++w;
  }
  const uint64_t fill = v ? ~0ull : 0ull;
  for (; w < w_end; ++w)
    if (bits[w] != fill) bits[w] = fill;
  if (end & 63) {
    uint64_t mask = (1ull << (end & 63)) - 1;
    if (v) { if ((bits[w_end] & mask) != mask) bits[w_end] |= mask; }
    else { if (bits[w_end] & mask) bits[w_end] &= ~mask; }
  }
}

uint64_t first_used_in_range(uint64_t p, uint64_t n) { return first_used_in_bits(g_bits, p, n); }
void set_range(uint64_t p, uint64_t n, bool v) { set_bits_range(g_bits, p, n, v); }

// Clears allocator bits in [lo, hi) while leaving [kNestingStart, kNestingEnd) marked used,
// keeping the nesting range's bitmap pages untouched and shared across forks.
void clear_outside_nesting(uint64_t lo, uint64_t hi) {
  if (lo < kNestingStart) {
    uint64_t end = hi < kNestingStart ? hi : kNestingStart;
    set_range((lo - kGuestLo) / kPage, (end - lo) / kPage, false);
  }
  if (hi > kNestingEnd) {
    uint64_t start = lo > kNestingEnd ? lo : kNestingEnd;
    set_range((start - kGuestLo) / kPage, (hi - start) / kPage, false);
  }
}

}  // namespace

void reserve_all() {
#ifdef __APPLE__
  void* r = mmap(reinterpret_cast<void*>(kGuestLo), kGuestHi - kGuestLo, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
  if (r != reinterpret_cast<void*>(kGuestLo))
    fatal("cannot reserve the guest range %#llx..%#llx: %s", (unsigned long long)kGuestLo,
          (unsigned long long)kGuestHi, strerror(errno));
  // Mark all of [kHeapZoneLo..kHeapZoneHi) used first, then reserve every free gap >= 1 GiB
  // (32 MiB aligned, matching xzone's 0x2000000 alignment) and mark only those gaps free.
  set_bits_range(g_heap_bits, 0, kHeapZonePages, true);
  os::Gap raw[8];
  int ng = os::vm_reserve_free_gaps(kHeapZoneLo, kHeapZoneHi, 0x2000000ull, 0x40000000ull, raw, 8);
  if (ng <= 0) fatal("cannot reserve any guest 39-bit heap gap in 0x7000000000..0x8000000000");
  g_nheap_gaps = ng;
  for (int i = 0; i < ng; ++i) {
    g_heap_gaps[i] = {raw[i].lo, raw[i].hi};
    set_bits_range(g_heap_bits, (raw[i].lo - kHeapZoneLo) / kPage, (raw[i].hi - raw[i].lo) / kPage, false);
  }
  // xzone_malloc computes:
  //   usable_space = max(0, mr0.size - 4 GiB) + max(0, mr1.size - 4 GiB) >= 16 GiB (0x400000000)
  // Pick the 2 largest gaps sorted by address; if both > 4 GiB, use both for mr0 and mr1
  // (giving ~26-30 GiB usable space) and carve 2 GiB for tagged heap_alloc from the largest.
  // If only 1 gap > 4 GiB, use mr0={g.lo,g.lo} (0-byte range -> 0 guard) and mr1=g (minus alloc).
  int best = 0, second = -1;
  for (int i = 1; i < ng; ++i) {
    uint64_t s = g_heap_gaps[i].hi - g_heap_gaps[i].lo;
    if (s > g_heap_gaps[best].hi - g_heap_gaps[best].lo) {
      second = best;
      best = i;
    } else if (second < 0 || s > g_heap_gaps[second].hi - g_heap_gaps[second].lo) {
      second = i;
    }
  }
  const uint64_t kAllocSz = 0x80000000ull;  // 2 GiB for tagged heap / metadata / IOSurfaces
  if (second >= 0 && (g_heap_gaps[second].hi - g_heap_gaps[second].lo) > 0x100000000ull) {
    int lo_i = best < second ? best : second;
    int hi_i = best < second ? second : best;
    HeapRange g0 = g_heap_gaps[lo_i], g1 = g_heap_gaps[hi_i];
    if ((g0.hi - g0.lo) >= (g1.hi - g1.lo)) {
      g_heap_alloc_lo = g0.hi - kAllocSz;
      g_heap_alloc_hi = g0.hi;
      g_mr0 = {g0.lo, g0.hi - kAllocSz};
      g_mr1 = g1;
    } else {
      g_mr0 = g0;
      g_heap_alloc_lo = g1.lo;
      g_heap_alloc_hi = g1.lo + kAllocSz;
      g_mr1 = {g1.lo + kAllocSz, g1.hi};
    }
  } else {
    HeapRange g0 = g_heap_gaps[best];
    if (second >= 0 && (g_heap_gaps[second].hi - g_heap_gaps[second].lo) >= kAllocSz) {
      g_heap_alloc_lo = g_heap_gaps[second].lo;
      g_heap_alloc_hi = g_heap_gaps[second].hi;
      g_mr0 = {g0.lo, g0.lo};
      g_mr1 = g0;
    } else {
      g_heap_alloc_lo = g0.lo;
      g_heap_alloc_hi = g0.lo + kAllocSz;
      g_mr0 = {g_heap_alloc_hi, g_heap_alloc_hi};
      g_mr1 = {g_heap_alloc_hi, g0.hi};
    }
  }
  ILOG(kVm, "macOS 39-bit heap: %d gaps, mr0=%#llx..%#llx mr1=%#llx..%#llx alloc=%#llx..%#llx",
       g_nheap_gaps, (unsigned long long)g_mr0.lo, (unsigned long long)g_mr0.hi,
       (unsigned long long)g_mr1.lo, (unsigned long long)g_mr1.hi,
       (unsigned long long)g_heap_alloc_lo, (unsigned long long)g_heap_alloc_hi);
#else
  void* r = mmap(reinterpret_cast<void*>(kGuestLo), kGuestHi - kGuestLo, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
  if (r != reinterpret_cast<void*>(kGuestLo))
    fatal("cannot reserve the guest range %#llx..%#llx: %s", (unsigned long long)kGuestLo,
          (unsigned long long)kGuestHi, strerror(errno));
#endif
  // Keep the commpage nesting area out of the allocator.
  set_range((kNestingStart - kGuestLo) / kPage, (kNestingEnd - kNestingStart) / kPage, true);
}

void reset() {
  memobj::reset_local();
  mmap(reinterpret_cast<void*>(kGuestLo), kGuestHi - kGuestLo, PROT_NONE,
       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
#ifdef __APPLE__
  for (int i = 0; i < g_nheap_gaps; ++i) {
    uint64_t len = g_heap_gaps[i].hi - g_heap_gaps[i].lo;
    mmap(reinterpret_cast<void*>(g_heap_gaps[i].lo), len, PROT_NONE,
         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    set_bits_range(g_heap_bits, (g_heap_gaps[i].lo - kHeapZoneLo) / kPage, len / kPage, false);
  }
#endif
  // (Not memset: untouched pages of the map stay shared with the parent.)
  clear_outside_nesting(kGuestLo, kGuestHi);
  set_range((kNestingStart - kGuestLo) / kPage, (kNestingEnd - kNestingStart) / kPage, true);
  g_alloc_cur = 0;
  g_heap_cur = 0;
  g_lock.clear();
}

void reset_keeping(const Range* kept, int nkept) {
  memobj::reset_local();
#ifdef __APPLE__
  for (int i = 0; i < g_nheap_gaps; ++i) {
    uint64_t p = (g_heap_gaps[i].lo - kHeapZoneLo) / kPage;
    uint64_t n = (g_heap_gaps[i].hi - g_heap_gaps[i].lo) / kPage;
    if (first_used_in_bits(g_heap_bits, p, n) != UINT64_MAX) {
      mmap(reinterpret_cast<void*>(g_heap_gaps[i].lo), g_heap_gaps[i].hi - g_heap_gaps[i].lo, PROT_NONE,
           MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
      set_bits_range(g_heap_bits, p, n, false);
    }
  }
#endif
  uint64_t cur = kGuestLo;
  for (int i = 0; i < nkept; ++i) {
    if (kept[i].lo > cur) {
      if (any_used(cur, kept[i].lo)) {
        mmap(reinterpret_cast<void*>(cur), kept[i].lo - cur, PROT_NONE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
      }
      clear_outside_nesting(cur, kept[i].lo);
    }
    if (kept[i].hi > cur) cur = kept[i].hi;
  }
  if (cur < kGuestHi) {
    if (any_used(cur, kGuestHi)) {
      mmap(reinterpret_cast<void*>(cur), kGuestHi - cur, PROT_NONE,
           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    }
    clear_outside_nesting(cur, kGuestHi);
  }
  g_alloc_cur = 0;
  g_heap_cur = 0;
  g_lock.clear();
  set_range((kNestingStart - kGuestLo) / kPage, (kNestingEnd - kNestingStart) / kPage, true);
  for (int i = 0; i < nkept; ++i)
    set_range((kept[i].lo - kGuestLo) / kPage, (kept[i].hi - kept[i].lo) / kPage, true);
}

void set_ro_cache_ranges(const Range* ranges, int nranges) {
  g_nro_ranges = nranges > kMaxRoRanges ? 0 : nranges;
  for (int i = 0; i < g_nro_ranges; ++i) g_ro_ranges[i] = ranges[i];
  g_ro_lo = g_nro_ranges ? g_ro_ranges[0].lo : 0;
  g_ro_hi = g_nro_ranges ? g_ro_ranges[g_nro_ranges - 1].hi : 0;
  g_ro_dirty.store(false, std::memory_order_relaxed);
}

void note_ro_cache_write(uint64_t addr, uint64_t len) {
  if (overlaps_ro_cache(addr, len)) g_ro_dirty.store(true, std::memory_order_relaxed);
}

bool ro_cache_dirty() { return g_ro_dirty.load(std::memory_order_relaxed); }
void clear_ro_cache_dirty() { g_ro_dirty.store(false, std::memory_order_relaxed); }

void mark(uint64_t addr, uint64_t len, bool v) {
  Guard g;
#ifdef __APPLE__
  if (range_in_heap(addr, round_up(len))) {
    uint64_t p = (addr - kHeapZoneLo) / kPage, n = round_up(len) / kPage;
    set_bits_range(g_heap_bits, p, n, v);
    if (!v && g_heap_cur == p + n) g_heap_cur = p;
    return;
  }
#endif
  uint64_t p = (addr - kGuestLo) / kPage, n = round_up(len) / kPage;
  set_range(p, n, v);
  if (!v) {
    if (g_alloc_cur == p + n) g_alloc_cur = p;
#ifndef __APPLE__
    if (g_heap_cur == p + n) g_heap_cur = p;
#endif
  }
}

bool is_free(uint64_t addr, uint64_t len) {
  if (!range_in_guest(addr, len)) return false;
  Guard g;
#ifdef __APPLE__
  if (range_in_heap(addr, round_up(len))) {
    uint64_t p = (addr - kHeapZoneLo) / kPage, n = round_up(len) / kPage;
    return n == 0 || first_used_in_bits(g_heap_bits, p, n) == UINT64_MAX;
  }
#endif
  uint64_t p = (addr - kGuestLo) / kPage, n = round_up(len) / kPage;
  return n == 0 || first_used_in_range(p, n) == UINT64_MAX;
}

uint64_t allocate(uint64_t len, uint64_t hint, uint64_t align) {
  uint64_t n = round_up(len) / kPage;
  if (n == 0) return 0;
  uint64_t step = align / kPage;
  Guard g;
  auto search_bits = [&](uint64_t* bits, uint64_t base, uint64_t from, uint64_t to) -> uint64_t {
    uint64_t p = step == 1 ? from : (from + step - 1) / step * step;
    while (p + n <= to) {
      uint64_t w = p >> 6;
      uint64_t bit = p & 63;
      uint64_t rem = bits[w] >> bit;
      if (rem == (~0ull >> bit)) {
        uint64_t next_p = (w + 1) << 6;
        while (next_p + n <= to && bits[next_p >> 6] == ~0ull) next_p += 64;
        p = step == 1 ? next_p : (next_p + step - 1) / step * step;
        continue;
      }
      if (rem & 1) {
        uint64_t next_p = p + static_cast<uint64_t>(__builtin_ctzll(~rem));
        p = step == 1 ? next_p : (next_p + step - 1) / step * step;
        continue;
      }
      uint64_t hit = first_used_in_bits(bits, p, n);
      if (hit == UINT64_MAX) {
        set_bits_range(bits, p, n, true);
        return base + p * kPage;
      }
      uint64_t next_p = hit + 1;
      p = step == 1 ? next_p : (next_p + step - 1) / step * step;
    }
    return UINT64_MAX;
  };
#ifdef __APPLE__
  if (hint >= kHeapZoneLo && hint < kHeapZoneHi) {
    uint64_t pref_lo = (g_heap_alloc_lo - kHeapZoneLo) / kPage;
    uint64_t pref_hi = (g_heap_alloc_hi - kHeapZoneLo) / kPage;
    uint64_t h = (round_down(hint) - kHeapZoneLo) / kPage;
    uint64_t r = UINT64_MAX;
    if (hint == g_heap_alloc_lo && g_heap_cur >= pref_lo && g_heap_cur < pref_hi) {
      r = search_bits(g_heap_bits, kHeapZoneLo, g_heap_cur, pref_hi);
      if (r == UINT64_MAX && g_heap_cur > pref_lo) {
        uint64_t wrap_hi = g_heap_cur + n < pref_hi ? g_heap_cur + n : pref_hi;
        r = search_bits(g_heap_bits, kHeapZoneLo, pref_lo, wrap_hi);
      }
    } else if (hint >= g_heap_alloc_lo && hint < g_heap_alloc_hi) {
      r = search_bits(g_heap_bits, kHeapZoneLo, h, pref_hi);
      if (r == UINT64_MAX && h > pref_lo) {
        uint64_t wrap_hi = h + n < pref_hi ? h + n : pref_hi;
        r = search_bits(g_heap_bits, kHeapZoneLo, pref_lo, wrap_hi);
      }
    } else {
      r = search_bits(g_heap_bits, kHeapZoneLo, h, kHeapZonePages);
      if (r == UINT64_MAX && h > 0) {
        uint64_t wrap_hi = h + n < kHeapZonePages ? h + n : kHeapZonePages;
        r = search_bits(g_heap_bits, kHeapZoneLo, 0, wrap_hi);
      }
    }
    if (r == UINT64_MAX) return 0;
    if (hint == g_heap_alloc_lo) {
      uint64_t end_p = (r - kHeapZoneLo) / kPage + n;
      if (end_p >= pref_lo && end_p <= pref_hi) g_heap_cur = end_p;
    }
    return r;
  }
#endif
  auto search = [&](uint64_t from, uint64_t to) -> uint64_t {
    return search_bits(g_bits, kGuestLo, from, to);
  };
  uint64_t h = hint < kGuestLo ? 0 : (round_down(hint) - kGuestLo) / kPage;
  uint64_t top = kPages;
#ifdef __APPLE__
  uint64_t* cur = hint == kAllocHint ? &g_alloc_cur : nullptr;
  uint64_t pref_hi = hint == kAllocHint ? (kDefaultRangeEnd - kGuestLo) / kPage : top;
#else
  uint64_t* cur = hint == kAllocHint ? &g_alloc_cur : (hint == kHeapRangeLo ? &g_heap_cur : nullptr);
  // Keep default-range allocations in [kAllocHint, kDefaultRangeEnd) before spilling above,
  // and heap-range allocations in [kHeapRangeLo, kHeapRangeHi) before spilling.
  uint64_t pref_hi = hint == kAllocHint ? (kDefaultRangeEnd - kGuestLo) / kPage
                   : (hint == kHeapRangeLo ? (kHeapRangeHi - kGuestLo) / kPage : top);
#endif
  uint64_t r = UINT64_MAX;
  if (cur && *cur >= h && *cur < pref_hi) {
    r = search(*cur, pref_hi);
    if (r == UINT64_MAX && *cur > h) {
      uint64_t wrap_hi = *cur + n < pref_hi ? *cur + n : pref_hi;
      r = search(h, wrap_hi);
    }
  } else {
    r = search(h, pref_hi);
  }
  if (r == UINT64_MAX && pref_hi < top) r = search(pref_hi, top);
  if (r == UINT64_MAX && h) r = search(0, h + n < top ? h + n : top);
  if (r == UINT64_MAX) return 0;
  if (cur) {
    uint64_t end_p = (r - kGuestLo) / kPage + n;
    if (end_p >= h && end_p <= pref_hi) *cur = end_p;
  }
  return r;
}

void release(uint64_t addr, uint64_t len) {
  len = round_up(len);
  memobj::on_unmap(addr, len);
  note_ro_cache_write(addr, len);
  ILOG(kVm, "release %#llx+%#llx", (unsigned long long)addr, (unsigned long long)len);
  mmap(reinterpret_cast<void*>(addr), len, PROT_NONE,
       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
  mark(addr, len, false);
}

bool is_heap_tag(uint32_t tag) {
  switch (tag) {
    case 2: case 3: case 4: case 7: case 9: case 12: case 13: case 42: case 43: case 45:
    case 51: case 53: case 70: case 88: case 89: case 100:
      return true;
    default:
      return false;
  }
}

int map_anon(uint64_t* addr_io, uint64_t size, uint64_t mask, uint32_t flags, int prot) {
  uint64_t len = round_up(size);
  if (!len) return 4;  // KERN_INVALID_ARGUMENT
  uint64_t addr = *addr_io;
  uint64_t align = kPage;
  if (mask >= kPage) align = mask + 1;
  if (flags & 1) {  // VM_FLAGS_ANYWHERE
    bool heap = is_heap_tag(flags >> 24);
#ifdef __APPLE__
    // On macOS, prefer the 39-bit [g_heap_alloc_lo, g_heap_alloc_hi) arena (< XZM_LIMIT_ADDRESS)
    // for all anonymous allocations (xzone metadata uses VM_MEMORY_MALLOC=1 and untagged pages).
    uint64_t lo = heap_range_lo(), hi = heap_range_hi();
    uint64_t hint = (addr >= lo && addr < hi) ? addr : lo;
    addr = allocate(len, hint, align);
    if (addr && (addr < lo || addr + len > hi)) {
      mark(addr, len, false);
      addr = 0;
    }
    if (!addr && !heap) {
      lo = kGuestLo;
      hi = kDefaultRangeEnd;
      addr = allocate(len, kAllocHint, align);
      if (addr && (addr < lo || addr + len > hi)) {
        mark(addr, len, false);
        addr = 0;
      }
    }
#else
    uint64_t lo = heap ? heap_range_lo() : kGuestLo, hi = heap ? heap_range_hi() : kDefaultRangeEnd;
    uint64_t hint = (addr >= lo && addr < hi) ? addr : (heap ? heap_range_lo() : kAllocHint);
    addr = allocate(len, hint, align);
    if (addr && (addr < lo || addr + len > hi)) {  // spilled out of its range
      mark(addr, len, false);
      addr = 0;
    }
#endif
    if (!addr) return 3;  // KERN_NO_SPACE
  } else if (!range_in_guest(addr, len) || (addr & (kPage - 1))) {
    return 1;  // KERN_INVALID_ADDRESS
  } else if (!(flags & 0x4000) && !is_free(addr, len)) {
    return 3;
  }
  if (!(flags & 1)) note_ro_cache_write(addr, len);
  memobj::on_unmap(addr, len);
  if (mmap(reinterpret_cast<void*>(addr), len, prot, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED)
    return 3;
  mark(addr, len, true);
  *addr_io = addr;
  ILOG(kVm, "vm_map anon %#llx+%#llx flags %#x prot %d", (unsigned long long)addr,
       (unsigned long long)len, flags, prot);
  return 0;
}

int protect(uint64_t a, uint64_t size, int prot) {
  uint64_t addr = round_down(a), len = round_up(a + size - addr);
  if (!len) return 0;
  if (!range_in_guest(addr, len)) return 1;
  if (prot & PROT_WRITE) note_ro_cache_write(addr, len);
  memobj::on_protect(addr, len, prot);
#ifdef __APPLE__
  // Ensure no unpatched svc #0x80 becomes executable (e.g. JIT or dynamically decrypted code).
  if ((prot & PROT_EXEC) && !(prot & PROT_WRITE)) {
    if (mprotect(reinterpret_cast<void*>(addr), len, PROT_READ | PROT_WRITE) == 0) {
      auto* w = reinterpret_cast<uint32_t*>(addr);
      bool changed = false;
      for (uint64_t i = 0; i < len / 4; ++i) {
        if (w[i] == 0xD4001001u) {
          w[i] = 0xD420FA40u;  // brk #0x7d2
          changed = true;
        }
      }
      if (changed) os::clear_icache(reinterpret_cast<void*>(addr), len);
    }
  }
#endif
  return mprotect(reinterpret_cast<void*>(addr), len, prot) == 0 ? 0 : 2;  // KERN_PROTECTION_FAILURE
}

int deallocate(uint64_t a, uint64_t size) {
  uint64_t addr = round_down(a), len = round_up(a + size - addr);
  if (len && range_in_guest(addr, len)) release(addr, len);
  return 0;
}

bool write_code(uint64_t addr, const void* bytes, size_t n) {
  uint64_t page = round_down(addr), len = round_up(addr + n) - page;
  memobj::prepare_write(page, len);
  note_ro_cache_write(page, len);
  void* at = reinterpret_cast<void*>(page);
#ifdef __APPLE__
  // Atomic replacement via an anonymous RW->RX copy + mach_vm_remap(OVERWRITE), safe while other
  // threads execute the old pages and compliant with Apple Silicon W^X.
  void* copy = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (copy == MAP_FAILED) return false;
  memcpy(copy, at, len);
  memcpy(static_cast<char*>(copy) + (addr - page), bytes, n);
  os::clear_icache(copy, len);
  if (mprotect(copy, len, PROT_READ | PROT_EXEC) != 0) {
    munmap(copy, len);
    return false;
  }
  bool ok = os::vm_remap_self(reinterpret_cast<uint64_t>(copy), len, page, false);
  munmap(copy, len);
  if (!ok) return false;
  os::clear_icache(reinterpret_cast<void*>(addr), n);
  return true;
#else
  if (mprotect(at, len, PROT_READ | PROT_WRITE | PROT_EXEC) == 0) {
    memcpy(reinterpret_cast<void*>(addr), bytes, n);
    mprotect(at, len, PROT_READ | PROT_EXEC);
  } else {
    void* copy = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (copy == MAP_FAILED) return false;
    memcpy(copy, at, len);
    memcpy(static_cast<char*>(copy) + (addr - page), bytes, n);
    if (mprotect(copy, len, PROT_READ | PROT_EXEC) != 0 ||
        mremap(copy, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, at) == MAP_FAILED) {
      munmap(copy, len);
      return false;
    }
  }
  __builtin___clear_cache(reinterpret_cast<char*>(addr), reinterpret_cast<char*>(addr + n));
  return true;
#endif
}

// ---- memory mapped twice -------------------------------------------------------------------------

namespace {

// The range whose writers make_shareable holds, and when it let them go: a write fault
// taken while it held may reach its handler after.
std::mutex g_share_lock;  // one make_shareable at a time
std::atomic<uint64_t> g_held_lo{0}, g_held_hi{0};
std::atomic<uint32_t> g_holding{0};  // 1 while the range is held
std::atomic<int64_t> g_released_ns{0};

int64_t monotonic_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000000000ll + ts.tv_nsec;
}

}  // namespace

bool make_shareable(uint64_t addr, uint64_t len, int prot) {
  memobj::prepare_write(addr, len);
  note_ro_cache_write(addr, len);
#ifdef __APPLE__
  // On macOS, mach_vm_remap(..., copy=FALSE) natively aliases any anonymous mapping directly!
  (void)prot;
  return true;
#else
  int fd = static_cast<int>(syscall(SYS_memfd_create, "ikernel-twice", 1 /*MFD_CLOEXEC*/));
  if (fd < 0) return false;
  if (ftruncate(fd, static_cast<off_t>(len)) != 0) {
    close(fd);
    return false;
  }
  void* at = reinterpret_cast<void*>(addr);
  std::lock_guard<std::mutex> hold(g_share_lock);
  g_held_lo = addr;
  g_held_hi = addr + len;
  g_holding = 1;
  // Read-only while its bytes move, so they are the same in the file as in the memory it
  // replaces.
  mprotect(at, len, PROT_READ);
  if (pwrite(fd, at, len, 0) != static_cast<ssize_t>(len)) {
    // Some of it cannot be read: page by page, and such a page stays zero.
    for (uint64_t o = 0; o < len; o += kPage)
      (void)!pwrite(fd, reinterpret_cast<void*>(addr + o), kPage, static_cast<off_t>(o));
  }
  const bool ok = mmap(at, len, prot, MAP_SHARED | MAP_FIXED, fd, 0) != MAP_FAILED;
  if (!ok) mprotect(at, len, prot);
  close(fd);
  g_released_ns = monotonic_ns();
  g_holding = 0;
  syscall(SYS_futex, &g_holding, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
  return ok;
#endif
}

bool share_at(uint64_t src, uint64_t len, uint64_t dst) {
  memobj::on_unmap(dst, len);
  note_ro_cache_write(dst, len);
#ifdef __APPLE__
  return os::vm_remap_self(src, len, dst, true);
#else
  // An old size of 0 maps a shared mapping's pages again and leaves the mapping where it is.
  return mremap(reinterpret_cast<void*>(src), 0, len, MREMAP_MAYMOVE | MREMAP_FIXED,
                reinterpret_cast<void*>(dst)) != MAP_FAILED;
#endif
}

bool write_held(uint64_t addr) {
  if (addr < g_held_lo.load() || addr >= g_held_hi.load()) return false;
  while (g_holding.load() == 1) shm::wait(&g_holding, 1, 100 * 1000000ll);
  // One taken while the range was held; a fault there long after it is another matter.
  return monotonic_ns() - g_released_ns.load() < 2 * 1000000000ll;
}

}  // namespace idroid::vm
