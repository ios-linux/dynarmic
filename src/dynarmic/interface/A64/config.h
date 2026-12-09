/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

#include "dynarmic/interface/optimization_flags.h"

namespace Dynarmic {
class ExclusiveMonitor;
}  // namespace Dynarmic

namespace Dynarmic {
namespace A64 {

using VAddr = std::uint64_t;

using Vector = std::array<std::uint64_t, 2>;
static_assert(sizeof(Vector) == sizeof(std::uint64_t) * 2, "Vector must be 128 bits in size");

enum class Exception {
    /// An UndefinedFault occured due to executing instruction with an unallocated encoding
    UnallocatedEncoding,
    /// An UndefinedFault occured due to executing instruction containing a reserved value
    ReservedValue,
    /// An unpredictable instruction is to be executed. Implementation-defined behaviour should now happen.
    /// This behaviour is up to the user of this library to define.
    /// Note: Constraints on unpredictable behaviour are specified in the ARMv8 ARM.
    UnpredictableInstruction,
    /// A WFI instruction was executed. You may now enter a low-power state. (Hint instruction.)
    WaitForInterrupt,
    /// A WFE instruction was executed. You may now enter a low-power state if the event register is clear. (Hint instruction.)
    WaitForEvent,
    /// A SEV instruction was executed. The event register of all PEs should be set. (Hint instruction.)
    SendEvent,
    /// A SEVL instruction was executed. The event register of the current PE should be set. (Hint instruction.)
    SendEventLocal,
    /// A YIELD instruction was executed. (Hint instruction.)
    Yield,
    /// A BRK instruction was executed. (Hint instruction.)
    Breakpoint,
    /// Attempted to execute a code block at an address for which MemoryReadCode returned std::nullopt.
    /// (Intended to be used to emulate memory protection faults.)
    NoExecuteFault,
};

enum class DataCacheOperation {
    /// DC CISW
    CleanAndInvalidateBySetWay,
    /// DC CIVAC
    CleanAndInvalidateByVAToPoC,
    /// DC CSW
    CleanBySetWay,
    /// DC CVAC
    CleanByVAToPoC,
    /// DC CVAU
    CleanByVAToPoU,
    /// DC CVAP
    CleanByVAToPoP,
    /// DC ISW
    InvalidateBySetWay,
    /// DC IVAC
    InvalidateByVAToPoC,
    /// DC ZVA
    ZeroByVA,
};

enum class InstructionCacheOperation {
    /// IC IVAU
    InvalidateByVAToPoU,
    /// IC IALLU
    InvalidateAllToPoU,
    /// IC IALLUIS
    InvalidateAllToPoUInnerSharable
};

struct UserCallbacks {
    virtual ~UserCallbacks() = default;

    // All reads through this callback are 4-byte aligned.
    // Memory must be interpreted as little endian.
    virtual std::optional<std::uint32_t> MemoryReadCode(VAddr vaddr) { return MemoryRead32(vaddr); }

    // Reads through these callbacks may not be aligned.
    virtual std::uint8_t MemoryRead8(VAddr vaddr) = 0;
    virtual std::uint16_t MemoryRead16(VAddr vaddr) = 0;
    virtual std::uint32_t MemoryRead32(VAddr vaddr) = 0;
    virtual std::uint64_t MemoryRead64(VAddr vaddr) = 0;
    /// x86Sim: the current value of a 64-bit slot the code loads a branch target from (an import stub's GOT entry),
    /// or nullopt when it cannot be read safely. Used only for guarded direct links (A64StubLinkPass).
    virtual std::optional<std::uint64_t> MemoryReadConstant64(VAddr) { return std::nullopt; }
    virtual Vector MemoryRead128(VAddr vaddr) = 0;

    // Writes through these callbacks may not be aligned.
    virtual void MemoryWrite8(VAddr vaddr, std::uint8_t value) = 0;
    virtual void MemoryWrite16(VAddr vaddr, std::uint16_t value) = 0;
    virtual void MemoryWrite32(VAddr vaddr, std::uint32_t value) = 0;
    virtual void MemoryWrite64(VAddr vaddr, std::uint64_t value) = 0;
    virtual void MemoryWrite128(VAddr vaddr, Vector value) = 0;

    // Writes through these callbacks may not be aligned.
    virtual bool MemoryWriteExclusive8(VAddr /*vaddr*/, std::uint8_t /*value*/, std::uint8_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive16(VAddr /*vaddr*/, std::uint16_t /*value*/, std::uint16_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive32(VAddr /*vaddr*/, std::uint32_t /*value*/, std::uint32_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive64(VAddr /*vaddr*/, std::uint64_t /*value*/, std::uint64_t /*expected*/) { return false; }
    virtual bool MemoryWriteExclusive128(VAddr /*vaddr*/, Vector /*value*/, Vector /*expected*/) { return false; }

    // If this callback returns true, the JIT will assume MemoryRead* callbacks will always
    // return the same value at any point in time for this vaddr. The JIT may use this information
    // in optimizations.
    // A conservative implementation that always returns false is safe.
    virtual bool IsReadOnlyMemory(VAddr /*vaddr*/) { return false; }

    /// The interpreter must execute exactly num_instructions starting from PC.
    virtual void InterpreterFallback(VAddr pc, size_t num_instructions) = 0;

    // This callback is called whenever a SVC instruction is executed.
    virtual void CallSVC(std::uint32_t swi) = 0;

    virtual void ExceptionRaised(VAddr pc, Exception exception) = 0;
    virtual void DataCacheOperationRaised(DataCacheOperation /*op*/, VAddr /*value*/) {}
    virtual void InstructionCacheOperationRaised(InstructionCacheOperation /*op*/, VAddr /*value*/) {}
    virtual void InstructionSynchronizationBarrierRaised() {}

    // Timing-related callbacks
    // ticks ticks have passed
    virtual void AddTicks(std::uint64_t ticks) = 0;
    // How many more ticks am I allowed to execute?
    virtual std::uint64_t GetTicksRemaining() = 0;
    // Get value in the emulated counter-timer physical count register.
    virtual std::uint64_t GetCNTPCT() = 0;
};

struct UserConfig {
    UserCallbacks* callbacks;

    size_t processor_id = 0;
    ExclusiveMonitor* global_monitor = nullptr;

    /// This selects other optimizations than can't otherwise be disabled by setting other
    /// configuration options. This includes:
    /// - IR optimizations
    /// - Block linking optimizations
    /// - RSB optimizations
    /// This is intended to be used for debugging.
    OptimizationFlag optimizations = all_safe_optimizations;

    bool HasOptimization(OptimizationFlag f) const {
        if (!unsafe_optimizations) {
            f &= all_safe_optimizations;
        }
        return (f & optimizations) != no_optimizations;
    }

    /// This enables unsafe optimizations that reduce emulation accuracy in favour of speed.
    /// For safety, in order to enable unsafe optimizations you have to set BOTH this flag
    /// AND the appropriate flag bits above.
    /// The prefered and tested mode for this library is with unsafe optimizations disabled.
    bool unsafe_optimizations = false;

    /// When set to true, UserCallbacks::DataCacheOperationRaised will be called when any
    /// data cache instruction is executed. Notably DC ZVA will not implicitly do anything.
    /// When set to false, UserCallbacks::DataCacheOperationRaised will never be called.
    /// Executing DC ZVA in this mode will result in zeros being written to memory.
    bool hook_data_cache_operations = false;

    /// When set to true, UserCallbacks::InstructionSynchronizationBarrierRaised will be
    /// called when an ISB instruction is executed.
    /// When set to false, ISB will be treated as a NOP instruction.
    bool hook_isb = false;

    /// When set to true, UserCallbacks::ExceptionRaised will be called when any hint
    /// instruction is executed.
    bool hook_hint_instructions = false;

    /// Counter-timer frequency register. The value of the register is not interpreted by
    /// dynarmic.
    std::uint32_t cntfrq_el0 = 600000000;

    /// CTR_EL0<27:24> is log2 of the cache writeback granule in words.
    /// CTR_EL0<23:20> is log2 of the exclusives reservation granule in words.
    /// CTR_EL0<19:16> is log2 of the smallest data/unified cacheline in words.
    /// CTR_EL0<15:14> is the level 1 instruction cache policy.
    /// CTR_EL0<3:0> is log2 of the smallest instruction cacheline in words.
    std::uint32_t ctr_el0 = 0x8444c004;

    /// DCZID_EL0<3:0> is log2 of the block size in words
    /// DCZID_EL0<4> is 0 if the DC ZVA instruction is permitted.
    std::uint32_t dczid_el0 = 4;

    /// Pointer to where TPIDRRO_EL0 is stored. This pointer will be inserted into
    /// emitted code.
    const std::uint64_t* tpidrro_el0 = nullptr;

    /// Pointer to where TPIDR_EL0 is stored. This pointer will be inserted into
    /// emitted code.
    std::uint64_t* tpidr_el0 = nullptr;

    /// Pointer to the page table which we can use for direct page table access.
    /// If an entry in page_table is null, the relevant memory callback will be called.
    /// If page_table is nullptr, all memory accesses hit the memory callbacks.
    void** page_table = nullptr;
    /// Declares how many valid address bits are there in virtual addresses.
    /// Determines the size of page_table. Valid values are between 12 and 64 inclusive.
    /// This is only used if page_table is not nullptr.
    size_t page_table_address_space_bits = 36;
    /// Masks out the first N bits in host pointers from the page table.
    /// The intention behind this is to allow users of Dynarmic to pack attributes in the
    /// same integer and update the pointer attribute pair atomically.
    /// If the configured value is 3, all pointers will be forcefully aligned to 8 bytes.
    int page_table_pointer_mask_bits = 0;
    /// Determines what happens if the guest accesses an entry that is off the end of the
    /// page table. If true, Dynarmic will silently mirror page_table's address space. If
    /// false, accessing memory outside of page_table bounds will result in a call to the
    /// relevant memory callback.
    /// This is only used if page_table is not nullptr.
    bool silently_mirror_page_table = true;
    /// Determines if the pointer in the page_table shall be offseted locally or globally.
    /// 'false' will access page_table[addr >> bits][addr & mask]
    /// 'true'  will access page_table[addr >> bits][addr]
    /// Note: page_table[addr >> bits] will still be checked to verify active pages.
    ///       So there might be wrongly faulted pages which maps to nullptr.
    ///       This can be avoided by carefully allocating the memory region.
    bool absolute_offset_page_table = false;
    /// Determines if we should detect memory accesses via page_table that straddle are
    /// misaligned. Accesses that straddle page boundaries will fallback to the relevant
    /// memory callback.
    /// This value should be the required access sizes this applies to ORed together.
    /// To detect any access, use: 8 | 16 | 32 | 64 | 128.
    std::uint8_t detect_misaligned_access_via_page_table = 0;
    /// Determines if the above option only triggers when the misalignment straddles a
    /// page boundary.
    bool only_detect_misalignment_via_page_table_on_page_boundary = false;

    /// Fastmem Pointer
    /// This should point to the beginning of a 2^page_table_address_space_bits bytes
    /// address space which is in arranged just like what you wish for emulated memory to
    /// be. If the host page faults on an address, the JIT will fallback to calling the
    /// MemoryRead*/MemoryWrite* callbacks.
    std::optional<uintptr_t> fastmem_pointer = std::nullopt;
    /// Determines if instructions that pagefault should cause recompilation of that block
    /// with fastmem disabled.
    /// Recompiled code will use the page_table if this is available, otherwise memory
    /// accesses will hit the memory callbacks.
    bool recompile_on_fastmem_failure = true;
    /// Declares how many valid address bits are there in virtual addresses.
    /// Determines the size of fastmem arena. Valid values are between 12 and 64 inclusive.
    /// This is only used if fastmem_pointer is set.
    size_t fastmem_address_space_bits = 36;
    /// Determines what happens if the guest accesses an entry that is off the end of the
    /// fastmem arena. If true, Dynarmic will silently mirror fastmem's address space. If
    /// false, accessing memory outside of fastmem bounds will result in a call to the
    /// relevant memory callback.
    /// This is only used if fastmem_pointer is set.
    bool silently_mirror_fastmem = true;
    /// x86Sim (RAM 3): the host checks the address range. With fastmem_pointer == 0 (guest address == host address)
    /// and fastmem_address_space_bits == 47 on x86-64, an address with any of bits 47-63 set is non-canonical (#GP) or
    /// kernel space: the access faults and the fastmem fault handler calls the callback. No inline check, no
    /// out-of-line stub, no r13 base (r13 becomes an allocatable register). Ignored when silently_mirror_fastmem.
    bool fastmem_unchecked = false;

    /// Determines if we should use the above fastmem_pointer for exclusive reads and
    /// writes. On x64, dynarmic currently relies on x64 cmpxchg semantics which may not
    /// provide fully accurate emulation.
    bool fastmem_exclusive_access = false;
    /// Determines if exclusive access instructions that pagefault should cause
    /// recompilation of that block with fastmem disabled. Recompiled code will use memory
    /// callbacks.
    bool recompile_on_exclusive_fastmem_failure = true;

    /// This option relates to translation. Generally when we run into an unpredictable
    /// instruction the ExceptionRaised callback is called. If this is true, we define
    /// definite behaviour for some unpredictable instructions.
    bool define_unpredictable_behaviour = false;

    /// HACK:
    /// This tells the translator a wall clock will be used, thus allowing it
    /// to avoid writting certain unnecessary code only needed for cycle timers.
    bool wall_clock_cntpct = false;

    /// This allows accurately emulating protection fault handlers. If true, we check
    /// for exit after every data memory access by the emulated program.
    bool check_halt_on_memory_access = false;

    /// This option allows you to disable cycle counting. If this is set to false,
    /// AddTicks and GetTicksRemaining are never called, and no cycle counting is done.
    bool enable_cycle_counting = true;

    // Minimum size is about 8MiB. Maximum size is about 128MiB (arm64 host) or 2GiB (x64 host).
    // Maximum size is limited by the maximum length of a x86_64 / arm64 jump.
    size_t code_cache_size = 128 * 1024 * 1024;  // bytes

    /// x86Sim: the translation cache is shared by several Jits (one per thread) through Jit::MakeSharedCode.
    /// Emitted code then takes tpidr_el0/tpidrro_el0 and the exclusive monitor slot (processor_id) from the running
    /// Jit's state, the fast dispatch table and block links are updated with atomic stores, and code is never freed
    /// while the process runs (invalidation only unlinks blocks). callbacks must not depend on which Jit runs.
    bool shared_translations = false;

    /// x86Sim: an "svc; ret" thunk block skips PushRSB and ends in FastDispatchHint (not PopRSBHint, which is
    /// ReturnFromRunCode with RSB off), so the ret block runs without leaving Run(). Frontend only.
    bool fuse_svc_ret = false;

    /// x86Sim: conditional branches become side exits, up to this many per block (A64::TranslationOptions::max_side_exits)
    std::size_t max_side_exits = 0;

    /// x86Sim: tiered translation: a block runs in the interpreter (backend/x64/a64_interp.h) its first this many
    /// times and is translated after that (0: always translated)
    std::size_t interpret_threshold = 0;

    /// x86Sim: import stubs link directly to their GOT slot's current target, guarded (A64StubLinkPass).
    bool link_import_stubs = false;

    /// x86Sim Perf 8: blocks starting in [persist_svc_lo, persist_svc_hi) call CallSVC through the callbacks object's
    /// vtable (`this` relocated, no host function address embedded), so an svc thunk block there can be persisted.
    /// The embedder guarantees the code there is the same in every process (the libsystem stub dylibs).
    std::uint64_t persist_svc_lo = 0, persist_svc_hi = 0;

    /// x86Sim Perf 14: guest registers kept in host r12, r13, r14, rbp across blocks (0-30: Xn, 31: SP, 32: NZCV;
    /// -1: none).
    /// Stored to / loaded from the JitState around everything that reads guest registers from C++ (svc, exceptions,
    /// the interpreter, memory fallbacks, every exit to the dispatcher's caller) and loaded on RunCode entry.
    std::array<std::int8_t, 4> pinned_regs{-1, -1, -1, -1};

    /// x86Sim Perf 9: when false, a LinkBlock to a higher PC than its block's start does not check halt_reason (the
    /// backward links of every cycle still do).
    bool halt_check_all_links = false;

    /// x86Sim: when non-zero, the block at this guest PC is emitted as a hand-written x86 objc_msgSend
    /// cache probe (no A64 translate, no CallSVC). Hits FastDispatch to the IMP; misses go to uncached.
    std::uint64_t inline_objc_msgsend = 0;
    std::uint64_t inline_objc_msgsend_super2 = 0;
    std::uint64_t inline_objc_uncached = 0;
    std::uint64_t inline_objc_tagged = 0;
    /// Optional atomic hit/miss counters (64-bit) updated with lock inc from the probe.
    std::uint64_t* inline_objc_hit_counter = nullptr;
    std::uint64_t* inline_objc_miss_counter = nullptr;

    /// x86Sim PR #73/#76: hand-written inline x86 ObjC ARC, TLV & dispatch_once entry blocks.
    /// 0 = disabled. Fallbacks jump to entry + 8 (retain/release) or entry + 4 (*ReturnValue / tlv / dispatch_once).
    std::array<std::uint64_t, 29> inline_objc_retain_x{};
    std::array<std::uint64_t, 29> inline_objc_release_x{};
    std::uint64_t inline_objc_retain = 0;
    std::uint64_t inline_objc_release = 0;
    std::uint64_t inline_objc_autorelease_rv = 0;
    std::uint64_t inline_objc_claim_rv = 0;
    std::uint64_t inline_objc_retain_autorelease_rv = 0;
    std::uint64_t inline_tlv_get_addr = 0;
    std::uint32_t inline_tlv_w0 = 0;
    std::uint64_t inline_dispatch_once = 0;
    std::uint32_t inline_dispatch_once_w0 = 0;
    std::uint64_t inline_dispatch_once_f = 0;
    std::uint32_t inline_dispatch_once_f_w0 = 0;
    /// x86Sim PR #74: hand-written inline x86-64 libsystem_platform memmove/memcpy/bzero (fixed stub PCs).
    std::uint64_t inline_platform_memmove = 0;
    std::uint64_t inline_platform_memcpy = 0;
    std::uint64_t inline_platform_bzero = 0;
    /// x86Sim PR #79: hand-written inline x86-64 libsystem_pthread mutex lock/unlock/trylock (fixed 3-word stub PCs).
    std::uint64_t inline_pthread_mutex_lock = 0;
    std::uint64_t inline_pthread_mutex_unlock = 0;
    std::uint64_t inline_pthread_mutex_trylock = 0;

    /// x86Sim PR #81: unified dynamic table of inline x86-64 hooks (gheap malloc/free + os_unfair_lock/recursive).
    enum class InlineHookKind : std::uint8_t {
        None = 0,
        Malloc = 1,
        Calloc = 2,
        Free = 3,
        Realloc = 4,
        ZoneMalloc = 5,
        ZoneCalloc = 6,
        ZoneFree = 7,
        ZoneRealloc = 8,
        ZoneMallocOpt = 9,
        DefaultZone = 10,
        ZoneFromPtr = 11,
        GoodSize = 12,
        MallocSize = 13,
        UnfairLock = 14,
        UnfairTrylock = 15,
        UnfairUnlock = 16,
        UnfairAssertOwner = 17,
        RecLock = 18,
        RecTrylock = 19,
        RecUnlock = 20,
        RecTryUnlock4Objc = 21,
        ObjcAutorelease = 22,
        ObjcOptClass = 23,
        ObjcOptIsKindOfClass = 24,
        AlignedAlloc = 25,
        PosixMemalign = 26,
        ZoneMemalign = 27,
        ObjcOptSelf = 28,
        PlatformMemset = 29,
        PlatformStrlen = 30,
        DyldProgSdkAtLeast = 31,
        ObjcLoadWeakRetained = 32,
        ObjcGetAssociatedObject = 33,
        ObjcStoreStrong = 34,
        CacheGetImp = 35,
        ObjcRootAutorelease = 36,
        ObjcOptRespondsToSelector = 37,
    };
    struct InlineHookEntry {
        std::uint64_t entry_pc = 0;
        std::uint64_t slow_pc = 0;
        InlineHookKind kind = InlineHookKind::None;
        std::uint32_t aux_w0 = 0;
    };
    const InlineHookEntry* inline_hooks = nullptr;
    const std::size_t* inline_hook_count = nullptr;
    /// x86Sim Inv 173 (H3-1): guest address of _objc_msgForward_impcache for fail-closed ObjcOptRespondsToSelector.
    std::uint64_t inline_objc_msg_forward_impcache = 0;
    /// x86Sim Inv 165: pointer to process-global packed (u64(sdk) << 32) | base_platform for DyldProgSdkAtLeast.
    const std::uint64_t* dyld_main_sdk_ptr = nullptr;
    /// x86Sim Inv 170 (E2): optional fixed-address storage for SharedCode::invalidate_gen (in FixedData,
    /// fixed rel32 offset from code cache) so PopRSBHint/ObjcCallSiteIC/InlineObjCMsgSend use a single
    /// RIP-relative load instead of a 2-load pointer chase through A64JitState::invalidate_gen_ptr.
    std::uint64_t* external_invalidate_gen = nullptr;
    /// x86Sim Inv 173 (H2-3b): optional fixed-address pointer slot (in FixedData, fixed rel32 offset
    /// from code cache) populated with fast_dispatch_table.data() so EmitInlineFastDispatch and
    /// EmitInlineObjCMsgSend load it via 7-byte RIP-relative mov instead of 10-byte movabs + AOT reloc.
    void** external_fast_dispatch_table_ptr = nullptr;
    /// x86Sim Inv 174 (J2): when true, guest userland PCs are canonical (< 2^48, top byte always 0),
    /// allowing EmitStaticLocationDescriptor to elide `shl rbx, 8; shr rbx, 8` on every RET/BLR/BR/msgSend.
    bool canonical_user_pc = false;

    /// Internal use only
    bool very_verbose_debugging_output = false;
};

}  // namespace A64
}  // namespace Dynarmic
