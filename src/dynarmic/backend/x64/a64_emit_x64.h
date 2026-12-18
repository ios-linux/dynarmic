/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>

#include <array>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>

#include <boost/container/flat_map.hpp>

#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/fastmem_table.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

// x86Sim RAM 3: see A64::UserConfig::fastmem_unchecked
inline bool FastmemUnchecked(const A64::UserConfig& conf) {
    return conf.fastmem_unchecked && conf.fastmem_pointer && *conf.fastmem_pointer == 0 && !conf.silently_mirror_fastmem
        && conf.fastmem_address_space_bits == 47;
}
// The fastmem address of vaddr for code that does not check the range itself (LSE atomics, CAS).
inline Xbyak::RegExp FastmemBase(const A64::UserConfig& conf, Xbyak::Reg64 vaddr) {
    if (FastmemUnchecked(conf)) {
        return vaddr;
    }
    return Xbyak::util::r13 + vaddr;
}


class RegAlloc;

struct A64EmitContext final : public EmitContext {
    A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block);

    A64::LocationDescriptor Location() const;
    bool IsSingleStep() const;
    FP::FPCR FPCR(bool fpcr_controlled = true) const override;

    bool HasOptimization(OptimizationFlag flag) const override {
        return conf.HasOptimization(flag);
    }

    const A64::UserConfig& conf;
    /// x86Sim: set when the block emits a HostCall (CallSVC, etc.); those blocks are not persisted.
    bool has_host_call = false;
    /// x86Sim RAM 3: unchecked fastmem, but this block's accesses faulted often: emit the inline check here.
    bool checked_memory = false;
};

class A64EmitX64 final : public EmitX64 {
public:
    A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface);
    ~A64EmitX64() override;

    /**
     * Emit host machine code for a basic block with intermediate representation `block`.
     * @note block is modified.
     */
    BlockDescriptor Emit(IR::Block& block);

    /// x86Sim: emit a hand-written x86 objc_msgSend cache probe for conf.inline_objc_*.
    BlockDescriptor EmitInlineObjCMsgSend(IR::LocationDescriptor descriptor, bool is_super2 = false);

    /// x86Sim PR #73/#74/#76: hand-written inline x86 ObjC ARC, TLV, dispatch_once & platform memmove/bzero entry blocks.
    enum class InlineArcKind : u8 {
        None,
        RetainX,
        ReleaseX,
        AutoreleaseRV,
        ClaimRV,
        RetainAutoreleaseRV,
        TlvGetAddr,
        DispatchOnce,
        DispatchOnceF,
        PlatformMemmove,
        PlatformBzero,
        PthreadMutexLock,
        PthreadMutexUnlock,
        PthreadMutexTrylock,
        Hook,
    };
    struct InlineArcMatch {
        InlineArcKind kind = InlineArcKind::None;
        int reg = 0;
        A64::UserConfig::InlineHookKind hook_kind = A64::UserConfig::InlineHookKind::None;
        u64 slow_pc = 0;
        u32 aux_w0 = 0;
    };
    InlineArcMatch MatchInlineArc(u64 pc) const;
    BlockDescriptor EmitInlineObjCArc(IR::LocationDescriptor descriptor, InlineArcMatch match);

    /// x86Sim: persistent translation cache (dyld shared-cache blocks without host calls).
    size_t SavePersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi);
    /// shared_image: map the code from a relocated, linked copy of the file (`<path>.<layout hash>.map`, written by the
    /// first process with this layout when ASLR is off) so processes share its pages (Stage 4 step 2).
    size_t LoadPersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi, bool shared_image = false);
    std::vector<u64> DynamicDescriptors(u64 lo, u64 hi);  // Speed 31 (Jit::GetDynamicDescriptors)
    // x86Sim: fastmem faults taken, blocks retranslated with the address check (X86SIM_A64_PROFILE)
    u64 FastmemFaults() const { return fastmem_faults; }
    static std::string BlockCountHistogram();  // x86Sim: X86SIM_A64_BLOCKCOUNT
    CodePtr EmitInterpStub(const void* fn);  // x86Sim: tiered translation (UserConfig::interpret_threshold)
    u64 CheckedRetranslations() const { return checked_retranslations; }
    std::vector<u64> UsedImageDescriptors(u64 lo, u64 hi);  // RAM 2 (Jit::GetUsedImageDescriptors)
    static std::vector<u64> ReadPersistentDescriptors(const std::string& path, const u8 cache_uuid[16], u64 build_id);
    /// x86Sim Speed 18 (chunked AOT image): when set, Emit appends the block's direct successors (link targets, call
    /// return addresses) here, so a static builder can follow them.
    std::vector<u64>* aot_successors = nullptr;
    /// Save only the code from code_off on (one chunk's slot) as an "A64CK01" chunk file; offsets stay slab-absolute.
    size_t SaveChunk(const std::string& path, const u8 cache_uuid[16], u64 build_id, u64 cache_lo, u64 cache_hi, u64 code_off);
    /// Start a chunk: drop every registered block and emit from code_off on.
    void BeginChunk(u64 code_off);
    /// Constant pool bytes of a chunk or image file (empty on failure).
    static std::vector<u8> ReadPersistentPool(const std::string& path);
    /// Restore the union pool and put new constants from byte offset region_off on (parallel builders: disjoint regions).
    void SetConstantPoolRegion(const std::vector<u8>& pool, size_t region_off);

    void ClearCache() override;

    // x86sim: true when any translated (or static-image) block was found in the ranges
    bool InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges);

    /// x86Sim Speed 8 (shared translations): GetBlock's FastDispatch probe (one atomic 16-byte read of the entry the
    /// dispatcher would use) and fill (only with the shared mutex held).
    CodePtr FastDispatchProbe(u64 location_descriptor) const;
    void FastDispatchFill(u64 location_descriptor, CodePtr code_ptr);
    /// Default on (Speed 9); X86SIM_A64_GETBLOCK_FD=0: the old way (the dispatcher's miss path fills).
    static bool GetBlockFillsFastDispatch();

    // x86Sim: with shared_translations, guards the block map, patch/fastmem info and emission.
    std::recursive_mutex shared_mutex;

    struct PersistEntry {
        u64 location_descriptor;
        CodePtr entrypoint;
        size_t size;
    };
    /// x86Sim: approximate host bytes held by the emitter's maps, one "name MB" list for memlog.
    std::string MemoryReport() const;

    /// x86Sim: emitter-recorded relocation for absolute host Imm64 embeds (AOT stage 4 precursor).
    /// On load: *(u64*)(code_begin + offset) += new_base[kind] - old_base[kind].
    enum class RelocKind : u8 {
        CodeBegin = 0,          // JIT translated-code slab (GetCodeBegin)
        ReturnFromRun = 1,      // dispatcher leave
        ForceReturn = 2,
        TermFastDispatch = 3,   // terminal_handler_fast_dispatch_hint
        TermPopRSB = 4,
        FastDispatchTable = 5,  // fast_dispatch_table.data()
        ObjcHitCounter = 6,
        ObjcMissCounter = 7,
        CallbackThis = 8,       // conf.callbacks
        ExternalInvalidateGen = 9,  // x86Sim Inv 170: fixed-delta RIP-relative invalidate_gen
        Count = 10,
    };
    struct RelocEntry {
        u32 offset;  // byte offset from GetCodeBegin()
        RelocKind kind;
    };
    std::vector<RelocEntry, MetaAlloc<RelocEntry, kMetaRelocs>> reloc_entries;

    /// Emit `mov reg, Imm64(value)` and record a reloc when value is relative to `kind`.
    void EmitMovAbs64(const Xbyak::Reg64& reg, u64 value, RelocKind kind);
    /// x86Sim Inv 170 (E2): load shared invalidate_gen into dst (RIP-relative 1-load when external_invalidate_gen is in rel32 reach).
    void EmitLoadInvalidateGen(const Xbyak::Reg64& dst);
    void EmitLoadFastDispatchTable(const Xbyak::Reg64& dst);
    // x86Sim Typing 1: the fast dispatch probe inline (see EmitInlineFastDispatch)
    void EmitInlineFastDispatch(IR::LocationDescriptor location, bool pc_in_rax);
    void EmitStaticLocationDescriptor(IR::LocationDescriptor location, const Xbyak::Reg64& pc);
    bool block_sets_fpcr = true;  // whether the block being emitted writes FPCR (its exits' FPCR is not its entry's)
    bool InlineFastDispatch() const;
    u32 FastDispatchMask() const { return static_cast<u32>(fast_dispatch_table_mask); }

protected:
    const A64::UserConfig conf;
    A64::Jit* jit_interface;
    BlockRangeInformation<u64> block_ranges;

    struct FastDispatchEntry {
        u64 location_descriptor = 0;  // x86Sim: stored inverted (~desc), so all-zero memory is an empty entry
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(FastDispatchEntry) == 0x10);
    // x86Sim: 64K entries (1 MB) instead of 1M (16 MB, all touched when cleared): there is one Jit per guest thread
    // x86Sim: 256K entries (4 MB); 64K thrashed with 175K-750K-block hot sets (SpringBoard startup: ~35% in GetBlock).
    // x86Sim Speed 7: set per process before the emitter exists (SetFastDispatchEntries): 64K for daemons.
    const size_t fast_dispatch_table_size = NextFastDispatchEntries();
    const u64 fast_dispatch_table_mask = (fast_dispatch_table_size - 1) << 4;
    static size_t NextFastDispatchEntries();
    // x86Sim: mapped right after the code cache (a fixed address relative to it, so code that embeds the table's
    // address is identical in processes with the same code cache address: shared AOT image). 16-byte atomic entries.
    struct FastDispatchStorage {
        explicit FastDispatchStorage(BlockOfCode& code);
        ~FastDispatchStorage();
        FastDispatchEntry* data() const { return table; }
        FastDispatchEntry* begin() const { return table; }
        FastDispatchEntry* end() const { return table + size; }
        size_t size;
        void fill(const FastDispatchEntry& v) { std::fill(begin(), end(), v); }
        FastDispatchEntry* table;
    } fast_dispatch_table{code};
    // x86Sim shared translations: original first 8 bytes of each unlinked jg/jz/jmp patch site
    void EmitSharedPatchSite(int kind, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
    void WriteSharedLinkHead(int kind, CodePtr site, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
    // The first 8 bytes of an unlinked site: `mov rax, imm64` (48 B8) and the low 6 bytes of the target PC
    // (x86Sim Speed 6: computed instead of kept in a site -> head map, 48 MB for SpringBoard).
    static u64 UnlinkedHead(const IR::LocationDescriptor& target_desc) {
        return 0xB848u | (A64::LocationDescriptor{target_desc}.PC() << 16);
    }
    void ClearFastDispatchTable();
    // x86Sim Perf 14: pinned guest registers (UserConfig::pinned_regs) in r12/r13/r14
    static size_t GuestRegOffset(int guest) {
        return guest == 32 ? JSO(cpsr_nzcv) : guest == 31 ? JSO(sp) : JSO(reg) + sizeof(u64) * static_cast<size_t>(guest);
    }
    std::optional<Xbyak::Reg64> PinnedHost(int guest) const {
        static const Xbyak::Reg64 hosts[4] = {Xbyak::util::r12, Xbyak::util::r13, Xbyak::util::r14, Xbyak::util::rbp};
        for (size_t i = 0; i < 4; i++) {
            if (conf.pinned_regs[i] == guest) {
                return hosts[i];
            }
        }
        return std::nullopt;
    }
    void EmitPinnedStore();
    void EmitPinnedLoad();
    void LoadGuestX(const Xbyak::Reg64& dst, int guest);
    void StoreGuestX(int guest, const Xbyak::Reg64& src);
    FastDispatchEntry* FastDispatchSlot(u64 location_descriptor) const;

    void (*memory_read_128)();
    void (*memory_write_128)();
    void (*memory_exclusive_write_128)();
    void GenMemory128Accessors();

    // x86Sim Load 1: flat (sorted vector) maps: ~2K fallbacks each, built once per process and only looked up; as
    // std::map they were ~390 KB of 64-byte nodes in every process's heap (same keys, same sorted iteration order).
    using FallbackMap = boost::container::flat_map<std::tuple<bool, size_t, int, int>, void (*)()>;
    FallbackMap read_fallbacks;
    FallbackMap write_fallbacks;
    FallbackMap exclusive_write_fallbacks;
    tsl::robin_map<u64, s8> fallback_vaddr_idx;
    s8 GetFallbackVaddrIdx(u64 cb) const {
        const auto it = fallback_vaddr_idx.find(cb);
        return it != fallback_vaddr_idx.end() ? it->second : s8(-1);
    }
    void GenFastmemFallbacks();

    const void* terminal_handler_pop_rsb_hint;
    const void* terminal_handler_fast_dispatch_hint = nullptr;
    const void* blr_ic_flush_stub = nullptr;
    // x86Sim Load 1: unlinked shared link sites jump here with the guest PC in rax (EmitSharedPatchSite)
    const void* terminal_handler_store_pc_dispatch = nullptr;
    const void* terminal_handler_store_pc_return = nullptr;
    // a shared link site: 10-byte `mov rax, pc` head + jcc (6) / jmp (5)
    static constexpr size_t SharedSiteSize(int kind) { return kind == 2 ? 15 : 16; }
    // x86Sim Perf 1: the code pointer of an RSB entry whose target is not linked (not translated yet, or a site in
    // the mapped AOT image, whose sites are only linked at load to blocks of the image). It was ReturnFromRunCode:
    // the dispatcher's C++ LookupBlock on every such return, even when the RSB predicted it (cold Settings: ~77M
    // lookups, 99.96% from there; e.g. _xpc_dictionary_insert's two return sites 5.4M each). The fast dispatch
    // handler recomputes the location from jit_state.pc and probes the table inline (GetBlock fills it), calling
    // LookupBlock only on a real miss. Like a FastDispatchHint terminal it does not check halt_reason (CheckHalt
    // terminals do: every svc block).
    CodePtr UnlinkedRsbTarget() const {
        if (conf.HasOptimization(OptimizationFlag::FastDispatch) && terminal_handler_fast_dispatch_hint) {
            return static_cast<CodePtr>(terminal_handler_fast_dispatch_hint);
        }
        return code.GetReturnFromRunCodeAddress();
    }
    FastDispatchEntry& (*fast_dispatch_table_lookup)(u64) = nullptr;
    void GenTerminalHandlers();

    // Microinstruction emitters
    void EmitPushRSB(EmitContext& ctx, IR::Inst* inst);
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) void EmitA64##name(A64EmitContext& ctx, IR::Inst* inst);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const override;

    // Fastmem information
    using DoNotFastmemMarker = std::tuple<IR::LocationDescriptor, unsigned>;
    // x86Sim: keep the fault→fallback map to two u64s. The marker/recompile flag live in a
    // side map that stays empty when recompile_on_fastmem_failure is false (our default),
    // shrinking ~1.5M-entry bucket storage from ~224 MB (56 B/entry) to ~128 MB (32 B/entry).
    FastmemTable fastmem_patch_info;
    // x86Sim RAM 3 (under the fastmem callback's lock): fastmem faults; fault rip -> count; blocks retranslated with
    // the inline address check after one of their sites faulted kCheckAfterFaults times (unchecked fastmem only).
    u64 fastmem_faults = 0;
    std::map<u64, u64> fault_sites;
    tsl::robin_set<u64> checked_blocks;
    // x86Sim Perf 1d: the image block containing a host address, without a scan of every block (OnFastmemFault).
    // The image's blocks are sorted by guest PC and a library's blocks share a slot of the code, so consecutive groups
    // of kStaticGroup blocks span narrow code ranges: [lo, hi) per group, built on first use (~1.6K groups, 26 KB).
    // A block containing the address belongs to a group whose range contains it, so only those groups are scanned.
    static constexpr size_t kStaticGroup = 4096;
    struct StaticGroup {
        u32 lo, hi;
    };
    std::vector<StaticGroup> static_groups;
    std::optional<u64> StaticImageBlockAt(u64 off);
    size_t checked_retranslations = 0;
    static constexpr u64 kCheckAfterFaults = 8;
    void OnFastmemFault(u64 rip);
public:
    /// x86Sim: the location descriptor of the block (dynamic or static image) whose code contains host address rip.
    std::optional<u64> BlockContaining(u64 rip);
    u64* shared_invalidate_gen = nullptr;  // SharedCode::invalidate_gen (bumped when a block is retranslated checked)
protected:
    std::vector<FastmemTable::StaticEntry> static_fm_own;  // static fastmem sites when the index file is not mapped
    void PublishStaticIndex(const std::string& idx_path, std::vector<FastmemTable::StaticEntry> fm, std::vector<u64> cbs, bool complete);
    bool MapStaticIndex(const std::string& idx_path, u8* begin);
    tsl::robin_map<u64, DoNotFastmemMarker> fastmem_recompile_markers;
    std::set<DoNotFastmemMarker> do_not_fastmem;
    std::optional<DoNotFastmemMarker> ShouldFastmem(A64EmitContext& ctx, IR::Inst* inst) const;
    static constexpr std::ptrdiff_t kFastmemDispOffset = JSO(fastmem_disp);
    FakeCall FastmemCallback(u64 rip);
    void FoldFastmemDisplacements(A64EmitContext& ctx, IR::Block& block);

    // Precomputed per-emitter GPR allocation order & reusable FoldFastmemDisplacements scratch
    // (eliminates 12 per-block heap allocations/frees during cold JIT translation).
    std::vector<HostLoc> default_gpr_order;
    struct PinnedGetInfo {
        int slot;
        u32 ver;
        bool is32 = false;
    };
    struct SibCandidate {
        IR::Inst* base;
        IR::Inst* idx;
        IR::Inst* lsl_inst;
        u8 scale;
    };
    struct FoldScratch {
        tsl::robin_map<IR::Inst*, PinnedGetInfo> get_info;
        std::vector<IR::Inst*> get_list;
        tsl::robin_map<IR::Inst*, std::array<u32, 4>> inst_ver;
        tsl::robin_map<IR::Inst*, size_t> foldable_uses;
        tsl::robin_map<IR::Inst*, size_t> mem_only_uses;
        tsl::robin_set<IR::Inst*> can_erase;
        tsl::robin_map<IR::Inst*, SibCandidate> sib_candidates;
        std::vector<IR::Inst*> erase_order;
        std::vector<IR::Inst*> sib_erase_order;
        std::vector<IR::Inst*> lsl_erase_order;
        void clear() {
            get_info.clear();
            get_list.clear();
            inst_ver.clear();
            foldable_uses.clear();
            mem_only_uses.clear();
            can_erase.clear();
            sib_candidates.clear();
            erase_order.clear();
            sib_erase_order.clear();
            lsl_erase_order.clear();
        }
    } fold_scratch;

    // Memory access helpers
    void EmitCheckMemoryAbort(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* end = nullptr);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryRead(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryWrite(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemoryInline(A64EmitContext& ctx, IR::Inst* inst);

    // Terminal instruction emitters
    // x86Sim: a side exit's taken path (EmitA64SideExitIf/IfBit)
    void EmitSideExitLink(A64EmitContext& ctx, IR::LocationDescriptor target);
    void EmitObjcCallSiteIC(IR::LocationDescriptor initial_location, bool is_super2);
    EmitContext::CheckBitFlag side_exit_bit_flag = EmitContext::CheckBitFlag::None;
    bool set_pc_feeds_terminal = false;
    bool host_rbx_holds_pc = false;
    void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;

    // Patching
    void Unpatch(const IR::LocationDescriptor& target_desc) override;
    void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) override;
};

}  // namespace Dynarmic::Backend::X64
