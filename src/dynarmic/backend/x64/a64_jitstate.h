/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4324)  // Structure was padded due to alignment specifier
#endif

struct A64JitState {
    using ProgramCounterType = u64;

    // x86Sim Perf 20: r15 points kR15Bias bytes into the state, so reg[0..30] and sp ([-128, +120]) are disp8 operands
    // (x16-x30 and sp took a 4-byte displacement each); every r15-relative offset is JSO(field).
    static constexpr std::ptrdiff_t kR15Bias = 128;

    A64JitState() {
        ResetRSB();
        ResetObjcImpCache();
    }

    std::array<u64, 31> reg{};
    u64 sp = 0;
    u64 pc = 0;

    u32 cpsr_nzcv = 0;

    u32 GetPstate() const {
        return NZCV::FromX64(cpsr_nzcv);
    }
    void SetPstate(u32 new_pstate) {
        cpsr_nzcv = NZCV::ToX64(new_pstate);
    }

    alignas(16) std::array<u64, 64> vec{};  // Extension registers.

    // For internal use (See: BlockOfCode::RunCode)
    u32 guest_MXCSR = 0x00001f80;
    u32 asimd_MXCSR = 0x00009fc0;
    volatile u32 halt_reason = 0;

    // Exclusive state
    static constexpr u64 RESERVATION_GRANULE_MASK = 0xFFFF'FFFF'FFFF'FFF0ull;
    u8 exclusive_state = 0;

    // x86Sim Perf 6: 32 (was 8). Swift/ObjC call chains are deeper than 8: every return past the eighth level
    // missed and went through the fast dispatch probe (~15% of SpringBoard during an app launch in the handlers).
    static constexpr size_t RSBSize = 32;  // MUST be a power of 2.
    static constexpr size_t RSBPtrMask = RSBSize - 1;
    u32 rsb_ptr = 0;
    std::array<u64, RSBSize> rsb_location_descriptors;
    std::array<u64, RSBSize> rsb_codeptrs;
    void ResetRSB() {
        rsb_location_descriptors.fill(0xFFFFFFFFFFFFFFFFull);
        rsb_codeptrs.fill(0);
    }

    u32 fpsr_exc = 0;
    u32 fpsr_qc = 0;
    u32 fpcr = 0;
    u32 GetFpcr() const;
    u32 GetFpsr() const;
    void SetFpcr(u32 value);
    void SetFpsr(u32 value);

    u64 GetUniqueHash() const noexcept {
        const u64 fpcr_u64 = static_cast<u64>(fpcr & A64::LocationDescriptor::fpcr_mask) << A64::LocationDescriptor::fpcr_shift;
        const u64 pc_u64 = pc & A64::LocationDescriptor::pc_mask;
        return pc_u64 | fpcr_u64;
    }

    // x86Sim: per-thread values that a shared translation cache (UserConfig::shared_translations) cannot bake into
    // the code: TPIDR_EL0/TPIDRRO_EL0 locations and this thread's exclusive monitor slots.
    std::uint64_t* tpidr_el0_ptr = nullptr;
    const std::uint64_t* tpidrro_el0_ptr = nullptr;
    // x86Sim Inv 169: direct cached value of *tpidrro_el0_ptr (immutable per GuestThread) so
    // GetTPIDRRO and inline ARC/mutex/TLV stubs use 1 load instead of a 2-load pointer chase.
    std::uint64_t tpidrro_el0_val = 0;
    // x86Sim Inv 169: signed displacement decoded by SigAction on a folded fastmem [base + disp32]
    // fault; added to vaddr and immediately zeroed inside GenFastmemFallbacks.
    s64 fastmem_disp = 0;
    void* excl_address_ptr = nullptr;
    void* excl_value_ptr = nullptr;
    // Shared across threads of one process; still live in JitState so persisted blocks load them
    // instead of baking ASLR-sensitive Imm64s (warm MAPERR on ldxr/stxr lock word).
    void* excl_lock_ptr = nullptr;
    void* excl_addresses_base = nullptr;  // ExclusiveMonitor::exclusive_addresses.data()
    // x86Sim: with Unsafe_IgnoreGlobalMonitor and shared translations, excl_address_ptr/excl_value_ptr point here: a
    // reservation private to this thread (processor_id is a counter mod the monitor size, so monitor slots can be
    // shared by two threads, and without the lock one thread's STXR could compare against the other's LDXR value)
    alignas(16) std::uint64_t own_excl_value[2]{};
    std::uint64_t own_excl_address = 0;
    // x86Sim Speed 25: return stack buffer under shared translations. Another thread's Invalidate/ClearCache bumps
    // the shared invalidate_gen (*invalidate_gen_ptr); a pop whose rsb_gen differs drops this thread's entries and
    // takes the FastDispatch path, so a stale code pointer is never jumped to (the same check-then-jump window as a
    // FastDispatch entry).
    const volatile std::uint64_t* invalidate_gen_ptr = nullptr;
    std::uint64_t rsb_gen = 0;
    // x86Sim Typing 1: this process's fast dispatch table index mask (apps and daemons differ: Speed 7), for the probe
    // that block code inlines (shared image code cannot embed it)
    std::uint32_t fd_mask = 0;

    // x86Sim Inv 165: read-only L1D mask constants for fused x86-64 memory operands in inline ObjC/ARC
    // stubs, plus process-global packed main SDK info pointer for DyldProgSdkAtLeast (shared-AOT safe).
    const std::uint64_t* dyld_main_sdk_ptr = nullptr;
    std::uint64_t const_tbi_mask = 0x00FFFFFFFFFFFFFFull;
    std::uint64_t const_msgsend_isa_mask = 0x007FFFFFFFFFFFF8ull;
    std::uint64_t const_arc_isa_mask = 0x00007FFFFFFFFFF8ull;
    std::uint64_t const_buckets_mask = 0x0000FFFFFFFFFFFFull;
    std::uint64_t const_rc_one = 0x0100000000000000ull;

    // x86Sim Inv 164: L1D-resident per-thread 128-entry (2 KiB) direct-mapped IMP cache for
    // EmitInlineObjCMsgSend. Avoids L2/L3-missing 8 MiB shared FastDispatchTable lookups during
    // ObjC-heavy UIKit/CoreAutoLayout bursts. Validated against *invalidate_gen_ptr like RSB.
    static constexpr size_t ObjcImpCacheSize = 128;  // MUST be a power of 2.
    std::uint64_t objc_imp_gen = 0;
    alignas(16) std::array<std::uint64_t, ObjcImpCacheSize * 2> objc_imp_cache{};

    // x86Sim Inv 165/167: per-thread L1D-resident 512-entry (32 KiB) monomorphic call-site IC for
    // direct BL _objc_msgSend / _objc_msgSendSuper2 sites. Each call site gets its own x86-64
    // indirect `jmp` (private BTB entry) and validates cls, *(cls+0x10) cache_word, live
    // bucket->sel, live bucket->imp, and *invalidate_gen_ptr (100% swizzle, cache-erase, and
    // JIT-invalidation safe; zero code patching).
    static constexpr size_t ObjcSiteICSize = 512;  // MUST be a power of 2.
    struct alignas(64) ObjcSiteICEntry {
        std::uint64_t cls = 0;         // [0]  *(obj & kTbi) & kIsaMask (non-zero when valid)
        std::uint64_t cache_word = 0;  // [8]  *(cls + 0x10) (buckets_ptr | (mask << 48))
        std::uint64_t bucket_ptr = 0;  // [16] exact pointer to matching bucket in buckets
        std::uint64_t stored_imp = 0;  // [24] raw bucket->imp (imp ^ cls)
        std::uint64_t host_ep = 0;     // [32] translated x86-64 entrypoint of IMP
        std::uint64_t gen = 0;         // [40] invalidate_gen when entry was populated (avoids 32 KiB L1D flush storm)
    };
    static_assert(sizeof(ObjcSiteICEntry) == 64);
    std::int32_t objc_site_miss_idx = -1;
    alignas(64) std::array<ObjcSiteICEntry, ObjcSiteICSize> objc_site_ic{};

    // x86Sim Inv 173 (H2-3b): per-thread L1D-resident 256-entry (4 KiB) monomorphic indirect-branch
    // (BLR/BR) call-site IC. Validated against *invalidate_gen_ptr; skips crc32 + XMM cross-domain
    // moves + 8 MiB shared FastDispatchTable L2/L3 misses with zero code patching (100% AOT-safe).
    static constexpr size_t BlrSiteICSize = 256;  // MUST be a power of 2.
    struct alignas(16) BlrSiteICEntry {
        std::uint64_t loc_desc = 0xFFFFFFFFFFFFFFFFull;
        std::uint64_t host_ep = 0;
    };
    static_assert(sizeof(BlrSiteICEntry) == 16);
    std::uint64_t blr_ic_gen = 0;
    alignas(64) std::array<BlrSiteICEntry, BlrSiteICSize> blr_site_ic{};

    void ResetObjcImpCache() {
        for (size_t i = 0; i < ObjcImpCacheSize; i++) {
            objc_imp_cache[i * 2] = 0xFFFFFFFFFFFFFFFFull;
            objc_imp_cache[i * 2 + 1] = 0;
        }
        for (auto& e : objc_site_ic) {
            e.cls = 0;
            e.host_ep = 0;
            e.gen = 0;
        }
        objc_site_miss_idx = -1;
        for (auto& e : blr_site_ic) {
            e.loc_desc = 0xFFFFFFFFFFFFFFFFull;
            e.host_ep = 0;
        }
    }
};

#ifdef _MSC_VER
#    pragma warning(pop)
#endif

using CodePtr = const void*;

// x86Sim Perf 20: an A64JitState field's offset from r15
#define JSO(field) (static_cast<std::ptrdiff_t>(offsetof(::Dynarmic::Backend::X64::A64JitState, field)) - ::Dynarmic::Backend::X64::A64JitState::kR15Bias)

}  // namespace Dynarmic::Backend::X64
