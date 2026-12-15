// SPDX-License-Identifier: GPL-3.0-or-later

// Apple Silicon macOS guest entry, userspace fast-svc trampoline, and signal entry.
//
// Unlike Linux (which uses x18 for guest TLS and TPIDR_EL0 for ThreadHost*), macOS XNU
// zeroes x18 on preemption and overwrites TPIDR_EL0 with the CPU/cluster ID, while natively
// preserving TPIDRRO_EL0 via _thread_set_tsd_base (platform syscall 0x80000000, x3=2).
//
// Therefore on macOS:
//   - Guest code executes `mrs xN, tpidrro_el0` and `mrs xN, tpidr_el0` natively (unmodified!).
//   - TPIDRRO_EL0 holds the guest thread's TSD while running guest code, and host libpthread's
//     TSD while running ikernel C++ code.
//   - Fast-svc trampolines pack (site_index << 32) | uint32(guest_x16) into x18 (which is
//     free scratch across Darwin svc #0x80) and use x16/x17 + x18[59:48] to look up
//     ThreadHost* from _idroid_tsd_table[4096] without touching guest stack or guest regs.
//   - Signal handlers run on the 256 KiB-aligned sigaltstack (ThreadHost* = sp & ~0x3ffff)
//     and switch TPIDRRO_EL0 to host TSD before calling C++ and back to guest TSD on return.

    .text
    .p2align 2

#define TH_MAGIC      0
#define TH_TSD        16
#define TH_HOST_TPIDR 48
#define TH_FAST_Q     96
#define TH_FAST_UC    608
#define TH_FAST_MC    672
// Offsets inside __darwin_mcontext64 (relative to TH_FAST_MC):
// __ss starts at +16; __x[0..28] at +16..+247, __fp at +248, __lr at +256,
// __sp at +264, __pc at +272, __cpsr at +280.
#define TH_FAST_SS    (TH_FAST_MC + 16)
#define SS_REGS       0
#define SS_SP         248
#define SS_PC         256
#define SS_CPSR       264

// Clobbers x0, x3, x16, x17, x18, nzcv. Preserves x19..x28, fp, lr, sp.
.macro SET_TPIDRRO reg
    mov  x0, \reg
    mov  x3, #2
    movz x16, #0x8000, lsl #16
    svc  #0x80
.endm

// void idroid_enter_guest_regs(const uint64_t regs[11])  x0..x7, sp, pc, tsd(x18 slot)
    .globl _idroid_enter_guest_regs
_idroid_enter_guest_regs:
    mov  x19, x0                        // preserve regs pointer across calls (noreturn)
    bl   _idroid_thread_host_for_enter  // x0 = ThreadHost* th
    mov  x20, x0
    ldr  x1, [x19, #80]                 // regs[10] = initial guest tsd (0 => use bootstrap_tsd)
    mov  x0, x20
    bl   _idroid_set_guest_tsd          // registers (tsd -> th) in _idroid_tsd_table; returns final tsd in x0
    mov  x21, x0
    SET_TPIDRRO x21                     // switch hardware TPIDRRO_EL0 -> guest tsd

    mov  x17, x19
    ldr  x16, [x17, #72]                // pc
    ldr  x9,  [x17, #64]                // sp
    mov  sp,  x9
    ldp  x0,  x1, [x17, #0]
    ldp  x2,  x3, [x17, #16]
    ldp  x4,  x5, [x17, #32]
    ldp  x6,  x7, [x17, #48]
    mov  x8,  #0
    mov  x9,  #0
    mov  x10, #0
    mov  x11, #0
    mov  x12, #0
    mov  x13, #0
    mov  x14, #0
    mov  x15, #0
    mov  x17, #0
    mov  x18, #0
    mov  x19, #0
    mov  x20, #0
    mov  x21, #0
    mov  x22, #0
    mov  x23, #0
    mov  x24, #0
    mov  x25, #0
    mov  x26, #0
    mov  x27, #0
    mov  x28, #0
    mov  x29, #0
    mov  x30, #0
    br   x16

// Userspace fast-svc entry reached from rewritten `svc #0x80` trampolines.
// On entry:
//   x16[31:0]  = uint32_t(guest x16) (Darwin syscall number)
//   x16[47:32] = global site index into _idroid_fast_svc_pc_table
//   x17        = free scratch
//   x18        = NEVER USED (macOS XNU zeroes x18 on preemption!)
//   x0..x15, x19..x30, sp, q0..q31 = untouched guest values.
    .globl _idroid_fast_svc_entry
_idroid_fast_svc_entry:
    // Spill x9, x10, x11 briefly to perform a 100% preemption-safe lookup in _idroid_tsd_table.
    stp  x9,  x10, [sp, #-32]!
    str  x11,      [sp, #16]
    mrs  x9,  tpidrro_el0               // x9 = guest tsd
    lsr  x10, x9,  #16
    eor  x10, x10, x9, lsr #4
    and  x10, x10, #0xFFF               // x10 = slot (0..4095)
    adrp x11, _idroid_tsd_table@PAGE
    add  x11, x11, _idroid_tsd_table@PAGEOFF
Ltsd_probe:
    add  x17, x11, x10, lsl #4          // x17 = &table[slot]
    ldr  x17, [x17, #0]                 // x17 = entry.tsd
    cbz  x17, Ltsd_miss
    cmp  x17, x9
    b.eq Ltsd_hit
    add  x10, x10, #1
    and  x10, x10, #0xFFF
    b    Ltsd_probe
Ltsd_miss:
    brk  #0x7d3                         // diagnostic trap if thread TSD wasn't registered
Ltsd_hit:
    add  x17, x11, x10, lsl #4
    ldr  x17, [x17, #8]                 // x17 = ThreadHost* th
    ldr  x11,      [sp, #16]
    ldp  x9,  x10, [sp], #32            // guest x9, x10, x11, sp fully restored

    // Save guest x0..x15 using x17 = &th->fast_mc.__ss (keeping x16 intact!).
    add  x17, x17, #TH_FAST_SS
    stp  x0,  x1,  [x17, #SS_REGS + 0*8]
    stp  x2,  x3,  [x17, #SS_REGS + 2*8]
    stp  x4,  x5,  [x17, #SS_REGS + 4*8]
    stp  x6,  x7,  [x17, #SS_REGS + 6*8]
    stp  x8,  x9,  [x17, #SS_REGS + 8*8]
    stp  x10, x11, [x17, #SS_REGS + 10*8]
    stp  x12, x13, [x17, #SS_REGS + 12*8]
    stp  x14, x15, [x17, #SS_REGS + 14*8]

    // Unpack guest x16 from w16: 0x80000000 stays unsigned (platform call), else sign-extend 32->64.
    mov  w0,  w16
    movz w1,  #0x8000, lsl #16
    cmp  w0,  w1
    b.eq 1f
    sxtw x0,  w0
1:  stp  x0,  xzr, [x17, #SS_REGS + 16*8]
    stp  xzr, x19, [x17, #SS_REGS + 18*8]
    stp  x20, x21, [x17, #SS_REGS + 20*8]
    stp  x22, x23, [x17, #SS_REGS + 22*8]
    stp  x24, x25, [x17, #SS_REGS + 24*8]
    stp  x26, x27, [x17, #SS_REGS + 26*8]
    stp  x28, x29, [x17, #SS_REGS + 28*8]
    mov  x0,  sp
    stp  x30, x0,  [x17, #SS_REGS + 30*8]  // __lr (240), __sp (248)

    // Unpack site_index = x16[47:32] -> return PC from _idroid_fast_svc_pc_table.
    ubfx x0,  x16, #32, #16
    adrp x1,  _idroid_fast_svc_pc_table@PAGE
    add  x1,  x1, _idroid_fast_svc_pc_table@PAGEOFF
    ldr  x0,  [x1, x0, lsl #3]
    str  x0,  [x17, #SS_PC]
    str  wzr, [x17, #SS_CPSR]

    // Recover ThreadHost* th into x19, then preserve guest SIMD/FP q0..q31.
    sub  x19, x17, #TH_FAST_SS
    add  x1,  x19, #TH_FAST_Q
    stp  q0,  q1,  [x1, #0*32]
    stp  q2,  q3,  [x1, #1*32]
    stp  q4,  q5,  [x1, #2*32]
    stp  q6,  q7,  [x1, #3*32]
    stp  q8,  q9,  [x1, #4*32]
    stp  q10, q11, [x1, #5*32]
    stp  q12, q13, [x1, #6*32]
    stp  q14, q15, [x1, #7*32]
    stp  q16, q17, [x1, #8*32]
    stp  q18, q19, [x1, #9*32]
    stp  q20, q21, [x1, #10*32]
    stp  q22, q23, [x1, #11*32]
    stp  q24, q25, [x1, #12*32]
    stp  q26, q27, [x1, #13*32]
    stp  q28, q29, [x1, #14*32]
    stp  q30, q31, [x1, #15*32]

    // Switch to dedicated fast-svc stack [th + 8KiB, th + 128KiB) — strictly below
    // sigaltstack [th + 128KiB, th + 256KiB) so signals arriving during a syscall never
    // overwrite the active fast-svc frame — and switch TPIDRRO_EL0 -> host TSD.
    add  x0,  x19, #0x20, lsl #12       // th + 0x20000
    sub  sp,  x0,  #32                  // th + 0x1ffe0 (16-byte aligned)
    mov  x29, #0
    ldr  x1,  [x19, #TH_HOST_TPIDR]
    SET_TPIDRRO x1

    mov  x0,  x19                       // arg0: ThreadHost* th
    add  x1,  x19, #TH_FAST_UC          // arg1: ucontext_t* uc
    bl   _idroid_fast_svc_dispatch

    // Back from dispatch (works across fork and workqueue restart()).
    mov  x19, sp
    and  x19, x19, #~(0x40000 - 1)      // x19 = ThreadHost* th
    ldr  x1,  [x19, #TH_TSD]            // guest TSD (may have been updated by set_cthread!)
    SET_TPIDRRO x1
    mov  x17, x19

    add  x1,  x17, #TH_FAST_Q
    ldp  q0,  q1,  [x1, #0*32]
    ldp  q2,  q3,  [x1, #1*32]
    ldp  q4,  q5,  [x1, #2*32]
    ldp  q6,  q7,  [x1, #3*32]
    ldp  q8,  q9,  [x1, #4*32]
    ldp  q10, q11, [x1, #5*32]
    ldp  q12, q13, [x1, #6*32]
    ldp  q14, q15, [x1, #7*32]
    ldp  q16, q17, [x1, #8*32]
    ldp  q18, q19, [x1, #9*32]
    ldp  q20, q21, [x1, #10*32]
    ldp  q22, q23, [x1, #11*32]
    ldp  q24, q25, [x1, #12*32]
    ldp  q26, q27, [x1, #13*32]
    ldp  q28, q29, [x1, #14*32]
    ldp  q30, q31, [x1, #15*32]

    add  x16, x17, #TH_FAST_SS
    ldr  w0,  [x16, #SS_CPSR]
    msr  nzcv, x0
    ldp  x0,  x1,  [x16, #SS_REGS + 0*8]
    ldp  x2,  x3,  [x16, #SS_REGS + 2*8]
    ldp  x4,  x5,  [x16, #SS_REGS + 4*8]
    ldp  x6,  x7,  [x16, #SS_REGS + 6*8]
    ldp  x8,  x9,  [x16, #SS_REGS + 8*8]
    ldp  x10, x11, [x16, #SS_REGS + 10*8]
    ldp  x12, x13, [x16, #SS_REGS + 12*8]
    ldp  x14, x15, [x16, #SS_REGS + 14*8]
    ldp  x18, x19, [x16, #SS_REGS + 18*8]
    ldp  x20, x21, [x16, #SS_REGS + 20*8]
    ldp  x22, x23, [x16, #SS_REGS + 22*8]
    ldp  x24, x25, [x16, #SS_REGS + 24*8]
    ldp  x26, x27, [x16, #SS_REGS + 26*8]
    ldp  x28, x29, [x16, #SS_REGS + 28*8]
    ldp  x30, x17, [x16, #SS_REGS + 30*8]  // x30 = guest lr, x17 = guest sp
    mov  sp,  x17
    ldr  x17, [x16, #SS_PC]                // x17 = return PC (or workqueue restart PC)
    ldr  x16, [x16, #SS_REGS + 16*8]       // restore guest x16
    br   x17

// void idroid_signal_entry(int sig, siginfo_t*, void* ucontext)  (SA_SIGINFO|SA_ONSTACK)
// Runs on the 256 KiB-aligned sigaltstack. Switches TPIDRRO_EL0 from guest TSD to host TSD
// before entering C++, and restores (possibly updated) guest TSD before returning to _sigtramp.
    .globl _idroid_signal_entry
_idroid_signal_entry:
    stp  x29, x30, [sp, #-64]!
    mov  x29, sp
    stp  x19, x20, [sp, #16]
    stp  x0,  x1,  [sp, #32]
    str  x2,       [sp, #48]
    mrs  x19, tpidrro_el0               // x19 = interrupted world's TPIDRRO_EL0
    mov  x20, #0                        // x20 = th if we switched from guest TSD
    mov  x9,  sp
    and  x9,  x9,  #~(0x40000 - 1)      // ThreadHost at 256 KiB-aligned stack base
    ldr  x10, [x9, #TH_MAGIC]
    movz x11, #0x4944
    movk x11, #0x524f, lsl #16
    cmp  x10, x11
    b.ne 1f
    ldr  x10, [x9, #TH_HOST_TPIDR]
    cmp  x19, x10
    b.eq 1f                             // interrupted host code: already using host TSD
    mov  x20, x9
    SET_TPIDRRO x10
1:  ldp  x0,  x1,  [sp, #32]
    ldr  x2,       [sp, #48]
    bl   _idroid_signal_dispatch
    cbz  x20, 2f
    ldr  x10, [x20, #TH_TSD]            // restore guest TSD (picks up set_cthread updates too)
    SET_TPIDRRO x10
2:  ldp  x19, x20, [sp, #16]
    ldp  x29, x30, [sp], #64
    ret

// int idroid_guest_store32(void* addr, uint32_t value)
// Fault-contained 32-bit store at a checked guest address, returning -1 on SIGSEGV/SIGBUS.
    .globl _idroid_guest_word_fault_lo
    .globl _idroid_guest_word_fault_hi
    .globl _idroid_guest_word_recover
    .globl _idroid_guest_store32
_idroid_guest_word_fault_lo:
_idroid_guest_store32:
    str  w1, [x0]
    mov  w0, #0
    ret

// int idroid_guest_cas32(uint32_t* addr, uint32_t* expected, uint32_t desired)
// Fault-contained 32-bit sequentially-consistent compare-exchange on guest memory.
// Returns 1 on swap, 0 on mismatch (*expected updated), -1 on SIGSEGV/SIGBUS.
    .globl _idroid_guest_cas32
_idroid_guest_cas32:
    ldr  w3, [x1]
1:  ldaxr w4, [x0]
    cmp  w4, w3
    b.ne 2f
    stlxr w5, w2, [x0]
_idroid_guest_word_fault_hi:
    cbnz w5, 1b
    mov  w0, #1
    ret
2:  clrex
    str  w4, [x1]
    mov  w0, #0
    ret
_idroid_guest_word_recover:
    clrex
    mov  w0, #-1
    ret
