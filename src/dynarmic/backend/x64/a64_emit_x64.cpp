/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/vma_name.h"
#include <cerrno>
#include <dirent.h>
#include <dlfcn.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ctime>
#include <sys/mman.h>
#include <thread>
#include <signal.h>
#include <sys/file.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/personality.h>
#include <malloc.h>
#include <fcntl.h>
#include "dynarmic/backend/x64/a64_emit_x64.h"
#include <immintrin.h>
#include <algorithm>
#include <limits>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <string>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <fmt/ostream.h>
#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>
#include <mcl/type_traits/integer_of_size.hpp>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

// x86sim: how far a block translated ahead of time (a jitcache file's or the static image's) is taken to reach. Those
// files keep a block's guest start, not its length, so an invalidation of [first, last] used to drop only the blocks
// that start in it: code written into the middle of a cached block (a patch of the runtime's own code, e.g.
// libsimshim's) kept running its old translation. A block runs to its first branch; 4 KB (1024 instructions) covers
// what compiled code has between branches. Too long only costs a retranslation of a neighbouring cached block, on
// the rare write into cached code; JIT-translated blocks keep their exact ranges.
constexpr u64 kCachedBlockReach = 4096;

using namespace Xbyak::util;

A64EmitContext::A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block)
        : EmitContext(reg_alloc, block), conf(conf) {
    // Any HostCall in this block marks it non-persistable (absolute host fn/this embeds).
    reg_alloc.SetHostCallFlag(&has_host_call);
}

A64::LocationDescriptor A64EmitContext::Location() const {
    return A64::LocationDescriptor{block.Location()};
}

bool A64EmitContext::IsSingleStep() const {
    return Location().SingleStepping();
}

FP::FPCR A64EmitContext::FPCR(bool fpcr_controlled) const {
    return fpcr_controlled ? Location().FPCR() : Location().FPCR().ASIMDStandardValue();
}

static size_t g_fd_entries = 0x40000;

void SetFastDispatchEntries(size_t n) {
    if (n >= 0x1000 && n <= 0x100000 && (n & (n - 1)) == 0) {
        g_fd_entries = n;
    }
}

size_t A64EmitX64::NextFastDispatchEntries() {
    return g_fd_entries;
}

A64EmitX64::FastDispatchStorage::FastDispatchStorage(BlockOfCode& code) : size(g_fd_entries) {
    const size_t bytes = size * sizeof(FastDispatchEntry);
    const u64 hint = (reinterpret_cast<u64>(code.getCode()) + code.GetTotalCodeSize() + 0x10000 + 0xFFFF) & ~u64(0xFFFF);
    void* p = mmap(reinterpret_cast<void*>(hint), bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) {
        p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
    ASSERT(p != MAP_FAILED);
    NameVma(p, bytes, "a64:fastdispatch");
    table = static_cast<FastDispatchEntry*>(p);
}

A64EmitX64::FastDispatchStorage::~FastDispatchStorage() {
    munmap(table, size * sizeof(FastDispatchEntry));
}

A64EmitX64::A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface)
        : EmitX64(code), conf(conf), jit_interface{jit_interface} {
    default_gpr_order = any_gpr;
    if (this->conf.page_table) {
        default_gpr_order.erase(std::find(default_gpr_order.begin(), default_gpr_order.end(), HostLoc::R14));
    }
    if (this->conf.fastmem_pointer && !FastmemUnchecked(this->conf)) {
        default_gpr_order.erase(std::find(default_gpr_order.begin(), default_gpr_order.end(), HostLoc::R13));
    }
    const HostLoc pinned_hosts[4] = {HostLoc::R12, HostLoc::R13, HostLoc::R14, HostLoc::RBP};
    for (size_t i = 0; i < 4; i++) {
        if (this->conf.pinned_regs[i] >= 0) {
            if (auto it = std::find(default_gpr_order.begin(), default_gpr_order.end(), pinned_hosts[i]); it != default_gpr_order.end()) {
                default_gpr_order.erase(it);
            }
        }
    }
    atomic_patch_sites = conf.shared_translations;
    if (conf.external_fast_dispatch_table_ptr) {
        *conf.external_fast_dispatch_table_ptr = fast_dispatch_table.data();
    }
    GenMemory128Accessors();
    GenFastmemFallbacks();
    GenTerminalHandlers();
    code.PreludeComplete();
    ClearFastDispatchTable();

    exception_handler.SetFastmemCallback([this](u64 rip_) {
        std::unique_lock lock{shared_mutex, std::defer_lock};
        if (this->conf.shared_translations) {
            lock.lock();
        }
        OnFastmemFault(rip_);
        return FastmemCallback(rip_);
    });
}

// x86Sim RAM 3: unchecked fastmem faults on an address above 47 bits (Swift's tagged _StringObject pointers,
// Darwin's top-byte tags). A site that keeps faulting (a few hot Swift string accessors) is not worth a signal per
// access: after kCheckAfterFaults its block is invalidated and retranslated with the inline check (checked_blocks).
// Runs in the SIGSEGV handler with the emitter lock held, like dynarmic's recompile_on_fastmem_failure; the faulting
// thread returns into the old code, which stays in the cache (invalidation only unlinks).
void A64EmitX64::OnFastmemFault(u64 rip) {
    fastmem_faults++;
    if (fault_sites.size() >= 65536 && !fault_sites.count(rip)) {
        return;
    }
    if (++fault_sites[rip] != kCheckAfterFaults || !FastmemUnchecked(conf)) {
        return;
    }
    const std::optional<u64> loc = BlockContaining(rip);
    if (!loc || !checked_blocks.insert(*loc).second) {
        return;
    }
    checked_retranslations++;
    if (static const bool log = std::getenv("X86SIM_A64_CHECKLOG") != nullptr; log) {
        std::fprintf(stderr, "dynarmic: fastmem site %#llx faulted %llu times: block %#llx retranslated with the address check\n",
                     (unsigned long long)rip, (unsigned long long)kCheckAfterFaults, (unsigned long long)A64::LocationDescriptor{IR::LocationDescriptor{*loc}}.PC());
    }
    InvalidateBasicBlocks({IR::LocationDescriptor{*loc}});
    if (shared_invalidate_gen) {
        ++*shared_invalidate_gen;
    }
}

std::optional<u64> A64EmitX64::BlockContaining(u64 rip) {
    for (const auto& [l, bd] : block_descriptors) {
        const u64 e = reinterpret_cast<u64>(bd.entrypoint);
        if (rip >= e && rip < e + bd.size) {
            return l.Value();
        }
    }
    if (static_image.active && rip >= reinterpret_cast<u64>(static_image.code_begin)) {
        return StaticImageBlockAt(rip - reinterpret_cast<u64>(static_image.code_begin));
    }
    return std::nullopt;
}

// Perf 1d: see static_groups. Same answer as a scan of every block in order (the first live block containing off,
// in the blocks' order), so groups are visited in order too.
std::optional<u64> A64EmitX64::StaticImageBlockAt(u64 off) {
    const size_t n = static_image.n_blocks;
    if (static_groups.empty() && n) {
        static_groups.reserve((n + kStaticGroup - 1) / kStaticGroup);
        for (size_t g = 0; g < n; g += kStaticGroup) {
            u32 lo = ~0u, hi = 0;
            for (size_t i = g; i < std::min(n, g + kStaticGroup); i++) {
                const auto& b = static_image.blocks[i];
                lo = std::min(lo, b.off);
                hi = std::max(hi, static_cast<u32>(std::min<u64>(u64(b.off) + b.size, 0xFFFFFFFFu)));
            }
            static_groups.push_back({lo, hi});
        }
    }
    for (size_t g = 0; g < static_groups.size(); g++) {
        if (off < static_groups[g].lo || off >= static_groups[g].hi) {
            continue;
        }
        for (size_t i = g * kStaticGroup; i < std::min(n, (g + 1) * kStaticGroup); i++) {
            const auto& b = static_image.blocks[i];
            if (off >= b.off && off < u64(b.off) + b.size && !static_image.Dead(i)) {
                return b.desc;
            }
        }
    }
    return std::nullopt;
}

A64EmitX64::~A64EmitX64() = default;

namespace {
// x86Sim Speed 18: direct successors of a block (static AOT discovery follows them).
void CollectSuccessors(const IR::Terminal& t, std::vector<u64>& out) {
    if (const auto* lb = boost::get<IR::Term::LinkBlock>(&t)) {
        out.push_back(lb->next.Value());
    } else if (const auto* lf = boost::get<IR::Term::LinkBlockFast>(&t)) {
        out.push_back(lf->next.Value());
    } else if (const auto* in = boost::get<IR::Term::Interpret>(&t)) {
        out.push_back(in->next.Value());
    } else if (const auto* i = boost::get<IR::Term::If>(&t)) {
        CollectSuccessors(i->then_, out);
        CollectSuccessors(i->else_, out);
    } else if (const auto* c = boost::get<IR::Term::CheckBit>(&t)) {
        CollectSuccessors(c->then_, out);
        CollectSuccessors(c->else_, out);
    } else if (const auto* h = boost::get<IR::Term::CheckHalt>(&t)) {
        CollectSuccessors(h->else_, out);
    }
}
}  // namespace

// x86Sim (measurement, X86SIM_A64_BLOCKCOUNT=1): every translated block counts its executions (a prologue increment),
// for the histogram of how often translated blocks run (BlockCountHistogram): is translating cold code worth it?
namespace {
constexpr u32 kBcMax = 1u << 23;
const bool g_bc_on = std::getenv("X86SIM_A64_BLOCKCOUNT") != nullptr;
u32* g_bc_counts = nullptr;
u16* g_bc_insns = nullptr;
std::atomic<u32> g_bc_n{0};
}  // namespace

std::string A64EmitX64::BlockCountHistogram() {
    if (!g_bc_on || !g_bc_counts) return {};
    const u32 n = std::min(g_bc_n.load(), kBcMax);
    static const u64 edges[] = {1, 2, 4, 8, 16, 64, 1024, ~0ull};
    u64 blocks[8] = {}, insns[8] = {};
    for (u32 i = 0; i < n; i++) {
        const u64 c = __atomic_load_n(&g_bc_counts[i], __ATOMIC_RELAXED);
        size_t b = 0;
        while (c > edges[b]) b++;
        blocks[b]++;
        insns[b] += g_bc_insns[i];
    }
    std::string s = "blockcount (executions <= N: blocks/guest insns):";
    char buf[64];
    for (size_t b = 0; b < 8; b++) {
        std::snprintf(buf, sizeof buf, " %s%llu: %llu/%llu", b == 7 ? ">" : "<=", (unsigned long long)(b == 7 ? 1024 : edges[b]),
                      (unsigned long long)blocks[b], (unsigned long long)insns[b]);
        s += buf;
    }
    return s;
}

void A64EmitX64::FoldFastmemDisplacements(A64EmitContext& ctx, IR::Block& block) {
    const bool fastmem_ok = FastmemUnchecked(conf) && !ctx.checked_memory && !conf.check_halt_on_memory_access &&
                            !conf.very_verbose_debugging_output && exception_handler.SupportsFastmem();

    auto pinned_slot_of = [&](int guest) -> int {
        if (guest < 0 || guest > 31) {
            return -1;
        }
        for (int i = 0; i < 4; i++) {
            if (conf.pinned_regs[i] == guest) {
                return i;
            }
        }
        return -1;
    };
    auto pinned_host_of = [](int slot) -> Xbyak::Reg64 {
        static const Xbyak::Reg64 hosts[4] = {Xbyak::util::r12, Xbyak::util::r13, Xbyak::util::r14, Xbyak::util::rbp};
        return hosts[slot];
    };

    auto is_foldable_mem = [&](IR::Inst* inst) -> bool {
        if (!fastmem_ok) {
            return false;
        }
        switch (inst->GetOpcode()) {
        case IR::Opcode::A64ReadMemory8:
        case IR::Opcode::A64ReadMemory16:
        case IR::Opcode::A64ReadMemory32:
        case IR::Opcode::A64ReadMemory64:
        case IR::Opcode::A64ReadMemory128:
        case IR::Opcode::A64WriteMemory8:
        case IR::Opcode::A64WriteMemory16:
        case IR::Opcode::A64WriteMemory32:
        case IR::Opcode::A64WriteMemory64:
        case IR::Opcode::A64WriteMemory128:
            break;
        default:
            return false;
        }
        return !inst->GetArg(1).IsImmediate() && ShouldFastmem(ctx, inst).has_value();
    };

    auto match_offset = [](IR::Inst* inst) -> std::optional<std::pair<IR::Inst*, s64>> {
        if (inst->HasAssociatedPseudoOperation()) {
            return std::nullopt;
        }
        const auto op = inst->GetOpcode();
        if (op == IR::Opcode::Add64) {
            if (!inst->GetArg(2).IsImmediate() || inst->GetArg(2).GetU1()) {
                return std::nullopt;
            }
            const auto a0 = inst->GetArg(0);
            const auto a1 = inst->GetArg(1);
            if (!a0.IsImmediate() && a1.IsImmediate()) {
                const s64 d = static_cast<s64>(a1.GetU64());
                if (d >= -0x7FFFFFFFLL && d <= 0x7FFFFFFFLL) {
                    return std::make_pair(a0.GetInst(), d);
                }
            } else if (a0.IsImmediate() && !a1.IsImmediate()) {
                const s64 d = static_cast<s64>(a0.GetU64());
                if (d >= -0x7FFFFFFFLL && d <= 0x7FFFFFFFLL) {
                    return std::make_pair(a1.GetInst(), d);
                }
            }
        } else if (op == IR::Opcode::Sub64) {
            if (!inst->GetArg(2).IsImmediate() || !inst->GetArg(2).GetU1()) {
                return std::nullopt;
            }
            const auto a0 = inst->GetArg(0);
            const auto a1 = inst->GetArg(1);
            if (!a0.IsImmediate() && a1.IsImmediate()) {
                const s64 d = static_cast<s64>(a1.GetU64());
                if (d >= -0x7FFFFFFFLL && d <= 0x7FFFFFFFLL) {
                    return std::make_pair(a0.GetInst(), -d);
                }
            }
        }
        return std::nullopt;
    };

    // Pass 0 (forward): track per-pinned-register write versions for safe direct [rbp/r13/r14 + disp32]
    // addressing and in-place `lea *p, [*p + s32]` on pinned A64SetSP / A64SetX.
    fold_scratch.clear();
    std::array<u32, 4> pinned_ver{0, 0, 0, 0};
    auto& get_info = fold_scratch.get_info;
    auto& get_list = fold_scratch.get_list;
    auto& inst_ver = fold_scratch.inst_ver;
    for (auto& inst_ref : block) {
        IR::Inst* inst = &inst_ref;
        switch (inst->GetOpcode()) {
        case IR::Opcode::A64GetSP:
            if (const int slot = pinned_slot_of(31); slot >= 0) {
                get_info.emplace(inst, PinnedGetInfo{slot, pinned_ver[slot], false});
                get_list.push_back(inst);
            }
            break;
        case IR::Opcode::A64GetX:
            if (const int slot = pinned_slot_of(static_cast<int>(inst->GetArg(0).GetA64RegRef())); slot >= 0) {
                get_info.emplace(inst, PinnedGetInfo{slot, pinned_ver[slot], false});
                get_list.push_back(inst);
            }
            break;
        case IR::Opcode::A64GetW:
            if (const int slot = pinned_slot_of(static_cast<int>(inst->GetArg(0).GetA64RegRef())); slot >= 0) {
                get_info.emplace(inst, PinnedGetInfo{slot, pinned_ver[slot], true});
                get_list.push_back(inst);
            }
            break;
        case IR::Opcode::A64SetSP:
            if (const int slot = pinned_slot_of(31); slot >= 0) {
                inst_ver.emplace(inst, pinned_ver);
                pinned_ver[slot]++;
            }
            break;
        case IR::Opcode::A64SetX:
            if (const int slot = pinned_slot_of(static_cast<int>(inst->GetArg(0).GetA64RegRef())); slot >= 0) {
                inst_ver.emplace(inst, pinned_ver);
                pinned_ver[slot]++;
            }
            break;
        case IR::Opcode::A64SetW:
            if (const int slot = pinned_slot_of(static_cast<int>(inst->GetArg(0).GetA64RegRef())); slot >= 0) {
                pinned_ver[slot]++;
            }
            break;
        case IR::Opcode::A64CallSupervisor:
        case IR::Opcode::A64ExceptionRaised:
        case IR::Opcode::A64DataCacheOperationRaised:
        case IR::Opcode::A64InstructionCacheOperationRaised:
        case IR::Opcode::A64InstructionSynchronizationBarrier:
        case IR::Opcode::CallHostFunction:
            for (u32& v : pinned_ver) {
                v++;
            }
            break;
        case IR::Opcode::IsZero32:
        case IR::Opcode::IsZero64:
        case IR::Opcode::TestBit:
            inst_ver.emplace(inst, pinned_ver);
            break;
        default:
            if (is_foldable_mem(inst)) {
                inst_ver.emplace(inst, pinned_ver);
            }
            break;
        }
    }

    auto try_resolve_pinned_set = [&](IR::Inst* inst) -> std::optional<std::pair<size_t, s32>> {
        int slot = -1;
        size_t val_idx = 0;
        if (inst->GetOpcode() == IR::Opcode::A64SetSP) {
            slot = pinned_slot_of(31);
            val_idx = 0;
        } else if (inst->GetOpcode() == IR::Opcode::A64SetX) {
            slot = pinned_slot_of(static_cast<int>(inst->GetArg(0).GetA64RegRef()));
            val_idx = 1;
        } else {
            return std::nullopt;
        }
        if (slot < 0) {
            return std::nullopt;
        }
        const auto val = inst->GetArg(val_idx);
        if (val.IsImmediate()) {
            return std::nullopt;
        }
        const auto vit = inst_ver.find(inst);
        if (vit == inst_ver.end()) {
            return std::nullopt;
        }
        const u32 cur_ver = vit->second[slot];
        IR::Inst* cur = val.GetInst();
        s64 total_disp = 0;
        while (true) {
            const auto git = get_info.find(cur);
            if (git != get_info.end() && !git->second.is32 && git->second.slot == slot && git->second.ver == cur_ver) {
                return std::make_pair(val_idx, static_cast<s32>(total_disp));
            }
            const auto m = match_offset(cur);
            if (!m.has_value()) {
                return std::nullopt;
            }
            const s64 next_disp = total_disp + m->second;
            if (next_disp < -0x7FFFFFFFLL || next_disp > 0x7FFFFFFFLL) {
                return std::nullopt;
            }
            cur = m->first;
            total_disp = next_disp;
        }
    };

    // Pass 1 (reverse): find Add64/Sub64 immediate-offset nodes AND SIB Add64(base, idx<<s) nodes
    // whose every consumer is a foldable memory op (or pinned SetSP/SetX for immediate offsets).
    auto match_lsl = [](IR::Inst* inst) -> std::optional<std::pair<IR::Inst*, u8>> {
        if (inst->GetOpcode() != IR::Opcode::LogicalShiftLeft64 || inst->HasAssociatedPseudoOperation()) {
            return std::nullopt;
        }
        const auto a0 = inst->GetArg(0);
        const auto a1 = inst->GetArg(1);
        if (a0.IsImmediate() || !a1.IsImmediate()) {
            return std::nullopt;
        }
        const u8 sh = a1.GetU8();
        if (sh < 1 || sh > 3) {
            return std::nullopt;
        }
        return std::make_pair(a0.GetInst(), static_cast<u8>(1u << sh));
    };
    auto match_sib = [&](IR::Inst* inst) -> std::optional<SibCandidate> {
        if (!fastmem_ok || inst->GetOpcode() != IR::Opcode::Add64 || inst->HasAssociatedPseudoOperation()) {
            return std::nullopt;
        }
        if (!inst->GetArg(2).IsImmediate() || inst->GetArg(2).GetU1()) {
            return std::nullopt;
        }
        const auto a0 = inst->GetArg(0);
        const auto a1 = inst->GetArg(1);
        if (a0.IsImmediate() || a1.IsImmediate()) {
            return std::nullopt;
        }
        IR::Inst* i0 = a0.GetInst();
        IR::Inst* i1 = a1.GetInst();
        if (const auto l1 = match_lsl(i1); l1.has_value() && i1->UseCount() == 1) {
            return SibCandidate{i0, l1->first, i1, l1->second};
        }
        if (const auto l0 = match_lsl(i0); l0.has_value() && i0->UseCount() == 1) {
            return SibCandidate{i1, l0->first, i0, l0->second};
        }
        return SibCandidate{i0, i1, nullptr, 1};
    };

    auto& foldable_uses = fold_scratch.foldable_uses;
    auto& mem_only_uses = fold_scratch.mem_only_uses;
    auto& can_erase = fold_scratch.can_erase;
    auto& sib_candidates = fold_scratch.sib_candidates;
    auto& erase_order = fold_scratch.erase_order;
    auto& sib_erase_order = fold_scratch.sib_erase_order;
    auto& lsl_erase_order = fold_scratch.lsl_erase_order;
    for (auto it = block.rbegin(); it != block.rend(); ++it) {
        IR::Inst* inst = &*it;
        if (is_foldable_mem(inst)) {
            IR::Inst* addr = inst->GetArg(1).GetInst();
            if (match_offset(addr).has_value()) {
                foldable_uses[addr]++;
                mem_only_uses[addr]++;
            } else if (match_sib(addr).has_value()) {
                mem_only_uses[addr]++;
            }
        } else if (const auto ps = try_resolve_pinned_set(inst); ps.has_value()) {
            IR::Inst* val = inst->GetArg(ps->first).GetInst();
            if (match_offset(val).has_value()) {
                foldable_uses[val]++;
            }
        } else if (const auto m = match_offset(inst); m.has_value()) {
            const auto fit = foldable_uses.find(inst);
            if (fit != foldable_uses.end() && fit->second == inst->UseCount() && inst->UseCount() > 0) {
                can_erase.insert(inst);
                erase_order.push_back(inst);
                const auto mit = mem_only_uses.find(inst);
                const bool only_mem = mit != mem_only_uses.end() && mit->second == inst->UseCount();
                if (match_offset(m->first).has_value()) {
                    foldable_uses[m->first]++;
                    if (only_mem) {
                        mem_only_uses[m->first]++;
                    }
                } else if (only_mem && match_sib(m->first).has_value()) {
                    mem_only_uses[m->first]++;
                }
            }
        } else if (const auto s = match_sib(inst); s.has_value()) {
            const auto mit = mem_only_uses.find(inst);
            if (mit != mem_only_uses.end() && mit->second == inst->UseCount() &&
                inst->UseCount() >= 1 && inst->UseCount() <= 2) {
                sib_candidates.emplace(inst, *s);
                sib_erase_order.push_back(inst);
                if (s->lsl_inst != nullptr) {
                    lsl_erase_order.push_back(s->lsl_inst);
                }
            }
        }
    }

    // Pass 2 (forward): rewrite foldable memory ops (SIB + disp32 + direct pinned base) and pinned SetSP/SetX.
    for (auto& inst_ref : block) {
        IR::Inst* inst = &inst_ref;
        if (is_foldable_mem(inst)) {
            IR::Inst* cur = inst->GetArg(1).GetInst();
            s64 total_disp = 0;
            while (can_erase.count(cur)) {
                const auto m = match_offset(cur);
                if (!m.has_value()) {
                    break;
                }
                const s64 next_disp = total_disp + m->second;
                if (next_disp < -0x7FFFFFFFLL || next_disp > 0x7FFFFFFFLL) {
                    break;
                }
                cur = m->first;
                total_disp = next_disp;
            }
            const auto vit = inst_ver.find(inst);
            if (const auto sit = sib_candidates.find(cur); sit != sib_candidates.end()) {
                IR::Inst* base = sit->second.base;
                IR::Inst* idx = sit->second.idx;
                const u8 scale = sit->second.scale;
                int base_slot = -1;
                int idx_slot = -1;
                if (vit != inst_ver.end()) {
                    if (const auto gb = get_info.find(base); gb != get_info.end() && !gb->second.is32 && vit->second[gb->second.slot] == gb->second.ver) {
                        base_slot = gb->second.slot;
                    }
                    if (const auto gi = get_info.find(idx); gi != get_info.end() && !gi->second.is32 && vit->second[gi->second.slot] == gi->second.ver) {
                        idx_slot = gi->second.slot;
                    }
                }
                if (scale == 1 && base_slot < 0 && idx_slot >= 0) {
                    std::swap(base, idx);
                    std::swap(base_slot, idx_slot);
                }
                if (base_slot >= 0) {
                    inst->SetArg(1, IR::Value{u64(0)});
                    ctx.SetMemPinnedBase(inst, pinned_host_of(base_slot));
                } else {
                    inst->SetArg(1, IR::Value{base});
                }
                if (idx_slot >= 0) {
                    ctx.SetMemSib(inst, EmitContext::MemSib{pinned_host_of(idx_slot), false, scale});
                } else {
                    inst->SetArg(0, IR::Value{idx});
                    ctx.SetMemSib(inst, EmitContext::MemSib{std::nullopt, true, scale});
                }
                if (total_disp != 0) {
                    ctx.SetMemDisp(inst, static_cast<s32>(total_disp));
                }
            } else {
                const auto git = get_info.find(cur);
                if (git != get_info.end() && !git->second.is32 && vit != inst_ver.end() && vit->second[git->second.slot] == git->second.ver) {
                    inst->SetArg(1, IR::Value{u64(0)});
                    ctx.SetMemPinnedBase(inst, pinned_host_of(git->second.slot));
                    if (total_disp != 0) {
                        ctx.SetMemDisp(inst, static_cast<s32>(total_disp));
                    }
                } else if (cur != inst->GetArg(1).GetInst()) {
                    inst->SetArg(1, IR::Value{cur});
                    ctx.SetMemDisp(inst, static_cast<s32>(total_disp));
                }
            }
            // Inv 174 (J2): direct pinned-value Fastmem stores (`STR X0/W0/X8/W8/SP`) — skips scratch copy.
            const auto is_ordered_acc = [](IR::AccType a) {
                return a == IR::AccType::ORDERED || a == IR::AccType::ORDEREDRW || a == IR::AccType::LIMITEDORDERED;
            };
            const auto mop = inst->GetOpcode();
            if ((mop == IR::Opcode::A64WriteMemory8 || mop == IR::Opcode::A64WriteMemory16 ||
                 mop == IR::Opcode::A64WriteMemory32 || mop == IR::Opcode::A64WriteMemory64) &&
                !is_ordered_acc(inst->GetArg(3).GetAccType()) && !inst->GetArg(2).IsImmediate()) {
                IR::Inst* val = inst->GetArg(2).GetInst();
                const auto gval = get_info.find(val);
                if (gval != get_info.end() && vit != inst_ver.end() && vit->second[gval->second.slot] == gval->second.ver &&
                    (!gval->second.is32 || mop != IR::Opcode::A64WriteMemory64)) {
                    ctx.SetMemPinnedValue(inst, pinned_host_of(gval->second.slot));
                    if (mop == IR::Opcode::A64WriteMemory8) inst->SetArg(2, IR::Value{u8(0)});
                    else if (mop == IR::Opcode::A64WriteMemory16) inst->SetArg(2, IR::Value{u16(0)});
                    else if (mop == IR::Opcode::A64WriteMemory32) inst->SetArg(2, IR::Value{u32(0)});
                    else inst->SetArg(2, IR::Value{u64(0)});
                }
            }
        } else if (const auto ps = try_resolve_pinned_set(inst); ps.has_value()) {
            inst->SetArg(ps->first, IR::Value{u64(0)});
            ctx.SetPinnedAddImm(inst, ps->second);
        }
    }

    // Pass 2a (Inv 174 J2): fuse single-use unordered Fastmem load directly into immediately following
    // pinned A64SetX/A64SetW/A64SetSP (eliminates scratch GPR + extra mov; 100% fault-safe via read_fallbacks).
    if (fastmem_ok) {
        for (auto iter = block.begin(); iter != block.end(); ++iter) {
            IR::Inst* load = &*iter;
            const auto lop = load->GetOpcode();
            if (lop != IR::Opcode::A64ReadMemory8 && lop != IR::Opcode::A64ReadMemory16 &&
                lop != IR::Opcode::A64ReadMemory32 && lop != IR::Opcode::A64ReadMemory64) {
                continue;
            }
            const auto acc = load->GetArg(2).GetAccType();
            const bool load_ordered = acc == IR::AccType::ORDERED || acc == IR::AccType::ORDEREDRW || acc == IR::AccType::LIMITEDORDERED;
            if (load->UseCount() != 1 || load_ordered || !ShouldFastmem(ctx, load).has_value()) {
                continue;
            }
            auto next_iter = std::next(iter);
            if (next_iter == block.end()) {
                continue;
            }
            IR::Inst* next = &*next_iter;
            const auto nop = next->GetOpcode();
            int slot = -1;
            size_t val_idx = 0;
            bool is_set_w = false;
            if (nop == IR::Opcode::A64SetX) {
                slot = pinned_slot_of(static_cast<int>(next->GetArg(0).GetA64RegRef()));
                val_idx = 1;
            } else if (nop == IR::Opcode::A64SetW && lop != IR::Opcode::A64ReadMemory64) {
                slot = pinned_slot_of(static_cast<int>(next->GetArg(0).GetA64RegRef()));
                val_idx = 1;
                is_set_w = true;
            } else if (nop == IR::Opcode::A64SetSP && lop == IR::Opcode::A64ReadMemory64) {
                slot = pinned_slot_of(31);
                val_idx = 0;
            }
            if (slot >= 0 && !next->GetArg(val_idx).IsImmediate() && next->GetArg(val_idx).GetInst() == load) {
                ctx.SetMemPinnedDst(load, pinned_host_of(slot));
                ctx.SetNoopSet(next);
                next->SetArg(val_idx, is_set_w ? IR::Value{u32(0)} : IR::Value{u64(0)});
            }
        }
    }

    // Pass 2b (Inv 171 F1-P0-1 + Inv 172 H2-1): fuse single-use IsZero/TestBit + A64SetCheckBit/A64SideExitIfBit
    // directly to flag-only test/cmp/bt (eliminating sete/setc + movzx + dead [rsp+check_bit] stack write).
    {
        const auto& term = block.TerminalRef();
        const bool term_is_check_bit = boost::get<IR::Term::CheckBit>(&term) != nullptr
            && !conf.enable_cycle_counting && !conf.very_verbose_debugging_output;
        IR::Inst* prev = nullptr;
        for (auto iter = block.begin(); iter != block.end(); ++iter) {
            IR::Inst* inst = &*iter;
            const auto op = inst->GetOpcode();
            const bool is_zero = op == IR::Opcode::IsZero32 || op == IR::Opcode::IsZero64;
            const bool is_test_bit = op == IR::Opcode::TestBit && inst->GetArg(1).IsImmediate();
            if ((is_zero || is_test_bit) && inst->UseCount() == 1) {
                auto next_it = std::next(iter);
                if (next_it != block.end()) {
                    IR::Inst* next = &*next_it;
                    const bool next_is_side_exit = next->GetOpcode() == IR::Opcode::A64SideExitIfBit
                        && !next->GetArg(0).IsImmediate() && next->GetArg(0).GetInst() == inst;
                    const bool next_is_last_check_bit = term_is_check_bit
                        && next->GetOpcode() == IR::Opcode::A64SetCheckBit
                        && !next->GetArg(0).IsImmediate() && next->GetArg(0).GetInst() == inst
                        && std::next(next_it) == block.end();
                    if (next_is_side_exit || next_is_last_check_bit) {
                        EmitContext::IsZeroOpt opt{};
                        opt.kind = EmitContext::IsZeroKind::FlagsOnly;
                        const auto in = inst->GetArg(0);
                        if (!in.IsImmediate()) {
                            IR::Inst* src = in.GetInst();
                            const auto git = get_info.find(src);
                            const auto vit = inst_ver.find(inst);
                            if (git != get_info.end() && vit != inst_ver.end() && vit->second[git->second.slot] == git->second.ver) {
                                opt.kind = EmitContext::IsZeroKind::DirectPinned;
                                opt.pinned_reg = pinned_host_of(git->second.slot);
                                inst->SetArg(0, IR::Value{u64(0)});
                            } else if (src == prev && src->UseCount() == 1) {
                                if ((op == IR::Opcode::IsZero64 || is_test_bit) && src->GetOpcode() == IR::Opcode::A64GetX) {
                                    const int g = static_cast<int>(src->GetArg(0).GetA64RegRef());
                                    if (pinned_slot_of(g) < 0) {
                                        opt.kind = EmitContext::IsZeroKind::DirectGuestReg;
                                        opt.guest_r15_off = JSO(reg) + static_cast<std::ptrdiff_t>(sizeof(u64) * static_cast<size_t>(g));
                                        inst->SetArg(0, IR::Value{u64(0)});
                                        ctx.EraseInstruction(src);
                                    }
                                } else if ((op == IR::Opcode::IsZero32 || is_test_bit) && src->GetOpcode() == IR::Opcode::A64GetW) {
                                    const int g = static_cast<int>(src->GetArg(0).GetA64RegRef());
                                    const int pslot = pinned_slot_of(g);
                                    if (pslot >= 0) {
                                        opt.kind = EmitContext::IsZeroKind::DirectPinned;
                                        opt.pinned_reg = pinned_host_of(pslot);
                                        inst->SetArg(0, IR::Value{u64(0)});
                                        ctx.EraseInstruction(src);
                                    } else {
                                        opt.kind = EmitContext::IsZeroKind::DirectGuestReg;
                                        opt.guest_r15_off = JSO(reg) + static_cast<std::ptrdiff_t>(sizeof(u64) * static_cast<size_t>(g));
                                        inst->SetArg(0, IR::Value{u64(0)});
                                        ctx.EraseInstruction(src);
                                    }
                                }
                            }
                        }
                        EmitContext::CheckBitFlag cbf = EmitContext::CheckBitFlag::ZfIsOne;
                        if (is_test_bit) {
                            const u8 bit = inst->GetArg(1).GetU8();
                            cbf = (opt.kind == EmitContext::IsZeroKind::DirectGuestReg || bit < 32)
                                ? EmitContext::CheckBitFlag::ZfIsZero
                                : EmitContext::CheckBitFlag::CfIsOne;
                        }
                        ctx.SetCheckBitFlag(next, cbf);
                        next->SetArg(0, IR::Value{u64(0)});
                        ctx.SetIsZeroOpt(inst, opt);
                    }
                }
            }
            prev = inst;
        }
    }

    // Pass 3: erase dead folded Add64/Sub64 chains, folded SIB Add64/LSL nodes, then dead pinned A64GetSP/A64GetX reads.
    for (IR::Inst* inst : erase_order) {
        if (!inst->HasUses()) {
            ctx.EraseInstruction(inst);
        }
    }
    for (IR::Inst* inst : sib_erase_order) {
        if (!inst->HasUses()) {
            ctx.EraseInstruction(inst);
        }
    }
    for (IR::Inst* inst : lsl_erase_order) {
        if (!inst->HasUses()) {
            ctx.EraseInstruction(inst);
        }
    }
    for (IR::Inst* inst : get_list) {
        if (!inst->HasUses()) {
            ctx.EraseInstruction(inst);
        }
    }

    // Pass 2c (Inv 171 F1-P1-1): fold pinned registers and single-use r15-relative A64GetX/W/SP
    // directly into 2-op ALU/CMP operands and A64SetX/W/SP register moves.
    {
        struct RegGetInfo {
            int reg;   // 0..30 = X0..X30, 31 = SP
            u32 ver;
            bool is32;
        };
        std::array<u32, 32> reg_ver{};
        tsl::robin_map<IR::Inst*, RegGetInfo> reg_get_info;
        std::vector<IR::Inst*> candidate_gets;

        auto guest_off_of = [](int g) -> std::ptrdiff_t {
            return g == 31
                ? JSO(sp)
                : JSO(reg) + static_cast<std::ptrdiff_t>(sizeof(u64) * static_cast<size_t>(g));
        };

        auto try_direct = [&](IR::Value val, bool want_is32, bool allow_mem) -> EmitContext::DirectOp {
            if (val.IsImmediate()) {
                return {};
            }
            IR::Inst* src = val.GetInst();
            const auto it = reg_get_info.find(src);
            if (it == reg_get_info.end() || it->second.is32 != want_is32) {
                return {};
            }
            if (reg_ver[static_cast<size_t>(it->second.reg)] != it->second.ver) {
                return {};
            }
            if (const int slot = pinned_slot_of(it->second.reg); slot >= 0) {
                return {EmitContext::DirectOpKind::Pinned, pinned_host_of(slot), 0};
            }
            if (allow_mem && src->UseCount() == 1) {
                return {EmitContext::DirectOpKind::GuestMem, Xbyak::Reg64{0}, guest_off_of(it->second.reg)};
            }
            return {};
        };

        auto bump_all_regs = [&] {
            for (u32& v : reg_ver) {
                v++;
            }
        };

        for (auto& inst_ref : block) {
            IR::Inst* inst = &inst_ref;
            const auto op = inst->GetOpcode();
            switch (op) {
            case IR::Opcode::A64GetX: {
                const int g = static_cast<int>(inst->GetArg(0).GetA64RegRef());
                reg_get_info.emplace(inst, RegGetInfo{g, reg_ver[static_cast<size_t>(g)], false});
                candidate_gets.push_back(inst);
                break;
            }
            case IR::Opcode::A64GetW: {
                const int g = static_cast<int>(inst->GetArg(0).GetA64RegRef());
                reg_get_info.emplace(inst, RegGetInfo{g, reg_ver[static_cast<size_t>(g)], true});
                candidate_gets.push_back(inst);
                break;
            }
            case IR::Opcode::A64GetSP: {
                reg_get_info.emplace(inst, RegGetInfo{31, reg_ver[31], false});
                candidate_gets.push_back(inst);
                break;
            }
            case IR::Opcode::A64SetX: {
                const int g = static_cast<int>(inst->GetArg(0).GetA64RegRef());
                if (!ctx.GetPinnedAddImm(inst).has_value()) {
                    const bool dst_pinned = pinned_slot_of(g) >= 0;
                    const auto dop = try_direct(inst->GetArg(1), false, dst_pinned);
                    if (dop.kind != EmitContext::DirectOpKind::None) {
                        inst->SetArg(1, IR::Value{u64(0)});
                        ctx.SetDirectOps(inst, {dop, {}});
                    }
                }
                reg_ver[static_cast<size_t>(g)]++;
                break;
            }
            case IR::Opcode::A64SetW: {
                const int g = static_cast<int>(inst->GetArg(0).GetA64RegRef());
                if (pinned_slot_of(g) >= 0) {
                    const auto dop = try_direct(inst->GetArg(1), true, true);
                    if (dop.kind != EmitContext::DirectOpKind::None) {
                        inst->SetArg(1, IR::Value{u64(0)});
                        ctx.SetDirectOps(inst, {dop, {}});
                    }
                }
                reg_ver[static_cast<size_t>(g)]++;
                break;
            }
            case IR::Opcode::A64SetSP: {
                if (!ctx.GetPinnedAddImm(inst).has_value()) {
                    const bool dst_pinned = pinned_slot_of(31) >= 0;
                    const auto dop = try_direct(inst->GetArg(0), false, dst_pinned);
                    if (dop.kind != EmitContext::DirectOpKind::None) {
                        inst->SetArg(0, IR::Value{u64(0)});
                        ctx.SetDirectOps(inst, {dop, {}});
                    }
                }
                reg_ver[31]++;
                break;
            }
            case IR::Opcode::Add32:
            case IR::Opcode::Add64: {
                const bool is32 = op == IR::Opcode::Add32;
                const bool has_flags = inst->GetAssociatedPseudoOperation(IR::Opcode::GetCarryFromOp)
                    || inst->GetAssociatedPseudoOperation(IR::Opcode::GetOverflowFromOp)
                    || inst->GetAssociatedPseudoOperation(IR::Opcode::GetNZCVFromOp);
                const auto carry_in = inst->GetArg(2);
                const bool lea_eligible = !has_flags && carry_in.IsImmediate() && !carry_in.GetU1();
                EmitContext::DirectOpPair pair{};
                if (lea_eligible) {
                    pair.op0 = try_direct(inst->GetArg(0), is32, false);
                    pair.op1 = try_direct(inst->GetArg(1), is32, pair.op0.kind == EmitContext::DirectOpKind::None);
                } else {
                    pair.op1 = try_direct(inst->GetArg(1), is32, true);
                }
                if (pair.op0.kind != EmitContext::DirectOpKind::None || pair.op1.kind != EmitContext::DirectOpKind::None) {
                    if (pair.op0.kind != EmitContext::DirectOpKind::None) {
                        inst->SetArg(0, IR::Value{u64(0)});
                    }
                    if (pair.op1.kind != EmitContext::DirectOpKind::None) {
                        inst->SetArg(1, IR::Value{u64(0)});
                    }
                    ctx.SetDirectOps(inst, pair);
                }
                break;
            }
            case IR::Opcode::Sub32:
            case IR::Opcode::Sub64: {
                const bool is32 = op == IR::Opcode::Sub32;
                const auto carry_inst = inst->GetAssociatedPseudoOperation(IR::Opcode::GetCarryFromOp);
                const auto overflow_inst = inst->GetAssociatedPseudoOperation(IR::Opcode::GetOverflowFromOp);
                const auto nzcv_inst = inst->GetAssociatedPseudoOperation(IR::Opcode::GetNZCVFromOp);
                const auto carry_in = inst->GetArg(2);
                const bool is_cmp = inst->UseCount() == size_t(!!carry_inst + !!overflow_inst + !!nzcv_inst)
                    && carry_in.IsImmediate() && carry_in.GetU1();
                EmitContext::DirectOpPair pair{};
                if (is_cmp) {
                    pair.op0 = try_direct(inst->GetArg(0), is32, true);
                    // Avoid cmp [mem], [mem]: allow op1 GuestMem only when op0 is not GuestMem.
                    pair.op1 = try_direct(inst->GetArg(1), is32, pair.op0.kind != EmitContext::DirectOpKind::GuestMem);
                } else {
                    const bool has_flags = carry_inst || overflow_inst || nzcv_inst;
                    const bool lea_eligible = !has_flags && carry_in.IsImmediate() && carry_in.GetU1()
                        && inst->GetArg(1).IsImmediate()
                        && [&] {
                            const s64 v = static_cast<s64>(inst->GetArg(1).GetImmediateAsU64());
                            return -s64(0x7FFFFFFF) <= v && v <= s64(0x7FFFFFFF);
                        }();
                    if (lea_eligible) {
                        pair.op0 = try_direct(inst->GetArg(0), is32, false);
                    } else {
                        pair.op1 = try_direct(inst->GetArg(1), is32, true);
                    }
                }
                if (pair.op0.kind != EmitContext::DirectOpKind::None || pair.op1.kind != EmitContext::DirectOpKind::None) {
                    if (pair.op0.kind != EmitContext::DirectOpKind::None) {
                        inst->SetArg(0, IR::Value{u64(0)});
                    }
                    if (pair.op1.kind != EmitContext::DirectOpKind::None) {
                        inst->SetArg(1, IR::Value{u64(0)});
                    }
                    ctx.SetDirectOps(inst, pair);
                }
                break;
            }
            case IR::Opcode::And32:
            case IR::Opcode::And64:
            case IR::Opcode::Or32:
            case IR::Opcode::Or64:
            case IR::Opcode::Eor32:
            case IR::Opcode::Eor64:
            case IR::Opcode::Mul32:
            case IR::Opcode::Mul64:
            case IR::Opcode::ConditionalSelect32:
            case IR::Opcode::ConditionalSelect64: {
                const bool is32 = op == IR::Opcode::And32 || op == IR::Opcode::Or32 || op == IR::Opcode::Eor32 ||
                                  op == IR::Opcode::Mul32 || op == IR::Opcode::ConditionalSelect32;
                const auto dop1 = try_direct(inst->GetArg(1), is32, true);
                if (dop1.kind != EmitContext::DirectOpKind::None) {
                    inst->SetArg(1, is32 ? IR::Value{u32(0)} : IR::Value{u64(0)});
                    ctx.SetDirectOps(inst, {{}, dop1});
                }
                break;
            }
            case IR::Opcode::SignExtendWordToLong:
            case IR::Opcode::ZeroExtendWordToLong: {
                const auto dop0 = try_direct(inst->GetArg(0), true, true);
                if (dop0.kind != EmitContext::DirectOpKind::None) {
                    inst->SetArg(0, IR::Value{u64(0)});
                    ctx.SetDirectOps(inst, {dop0, {}});
                }
                break;
            }
            case IR::Opcode::A64SetPC: {
                const auto dop0 = try_direct(inst->GetArg(0), false, true);
                if (dop0.kind != EmitContext::DirectOpKind::None) {
                    inst->SetArg(0, IR::Value{u64(0)});
                    ctx.SetDirectOps(inst, {dop0, {}});
                }
                break;
            }
            case IR::Opcode::A64CallSupervisor:
            case IR::Opcode::A64ExceptionRaised:
            case IR::Opcode::A64DataCacheOperationRaised:
            case IR::Opcode::A64InstructionCacheOperationRaised:
            case IR::Opcode::A64InstructionSynchronizationBarrier:
            case IR::Opcode::CallHostFunction:
                bump_all_regs();
                break;
            default:
                if (inst->WritesToCoreRegister()) {
                    bump_all_regs();
                }
                break;
            }
        }

        for (IR::Inst* inst : candidate_gets) {
            if (!inst->HasUses()) {
                ctx.EraseInstruction(inst);
            }
        }
    }
}

A64EmitX64::BlockDescriptor A64EmitX64::Emit(IR::Block& block) {
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }
    if (aot_successors) {
        CollectSuccessors(block.TerminalRef(), *aot_successors);
        for (const auto& inst : block) {
            if (inst.GetOpcode() == IR::Opcode::PushRSB && inst.GetArg(0).IsImmediate()) {
                aot_successors->push_back(inst.GetArg(0).GetU64());
            }
            // x86Sim: side exits' targets
            if (inst.GetOpcode() == IR::Opcode::A64SideExitIf) {
                aot_successors->push_back(inst.GetArg(1).GetU64());
            } else if (inst.GetOpcode() == IR::Opcode::A64SideExitIfBit) {
                aot_successors->push_back(inst.GetArg(2).GetU64());
            }
        }
    }

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    RegAlloc reg_alloc{code, default_gpr_order, any_xmm};
    if (const auto p = PinnedHost(32)) {
        nzcv_pinned = p->cvt32();
    }
    A64EmitContext ctx{conf, reg_alloc, block};
    ctx.checked_memory = !checked_blocks.empty() && checked_blocks.count(block.Location().Value());
    code.SetCallFlag(&ctx.has_host_call);
    SCOPE_EXIT {
        code.SetCallFlag(nullptr);
    };

    // Start emitting.
    // x86Sim Load 1: block entries 4-byte aligned (were 16). With the two guard int3s a block's tail padding averaged
    // ~10 bytes: ~10% of the AOT image, whose slab cannot hold the whole hot set, and of every hot code line.
    code.align(4);
    const u8* const entrypoint = code.getCurr();
    if (g_bc_on && !ctx.IsSingleStep()) {
        if (!g_bc_counts) {
            g_bc_counts = static_cast<u32*>(std::calloc(kBcMax, sizeof(u32)));
            g_bc_insns = static_cast<u16*>(std::calloc(kBcMax, sizeof(u16)));
        }
        const u32 i = g_bc_n.fetch_add(1);
        if (i < kBcMax) {
            g_bc_insns[i] = static_cast<u16>(std::min<size_t>(block.CycleCount(), 65535));
            code.push(rax);
            code.mov(rax, reinterpret_cast<u64>(&g_bc_counts[i]));
            code.inc(dword[rax]);
            code.pop(rax);
        }
    }

    ASSERT(block.GetCondition() == IR::Cond::AL);

    // x86Sim Inv 169: fold [base + disp32] into unchecked fastmem loads/stores before emitting.
    FoldFastmemDisplacements(ctx, block);

    host_flags_mode = HostFlagsMode::None;
    host_check_bit_flag = EmitContext::CheckBitFlag::None;
    host_rbx_holds_pc = false;
    set_pc_feeds_terminal = false;
    const auto& term_kind = block.TerminalRef();
    const bool term_uses_pc_rbx = !conf.enable_cycle_counting && !conf.very_verbose_debugging_output
        && (boost::get<IR::Term::PopRSBHint>(&term_kind) != nullptr
            || boost::get<IR::Term::FastDispatchHint>(&term_kind) != nullptr);
    IR::Inst* prev_inst = nullptr;
    IR::Inst* prev_prev_inst = nullptr;
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;
        host_rbx_holds_pc = false;
        set_pc_feeds_terminal = term_uses_pc_rbx
            && inst->GetOpcode() == IR::Opcode::A64SetPC
            && std::next(iter) == block.end();

        // x86Sim Perf 21 + Inv 175 (K2): SetNZCV of GetNZCVFromOp(op) or FPCompare32/64 leaves live host RFLAGS
        HostFlagsMode flags_after = HostFlagsMode::None;
        if (inst->GetOpcode() == IR::Opcode::A64SetNZCV && !inst->GetArg(0).IsImmediate()) {
            IR::Inst* nz = inst->GetArg(0).GetInst();
            if (nz->GetOpcode() == IR::Opcode::GetNZCVFromOp && nz == prev_inst && !nz->GetArg(0).IsImmediate() &&
                nz->GetArg(0).GetInst() == prev_prev_inst) {
                flags_after = HostFlagsMode::IntegerNZCV;
            } else if ((nz->GetOpcode() == IR::Opcode::FPCompare32 || nz->GetOpcode() == IR::Opcode::FPCompare64) &&
                       nz == prev_inst) {
                flags_after = HostFlagsMode::FloatCompare;
            }
        }
        // x86Sim Perf 21 + Inv 171 (F1-P0-1): side exits and ConditionalSelect32/64 after
        // SetNZCV(GetNZCVFromOp/FPCompare) can reuse live host RFLAGS directly without mov+sahf.
        // Guest reg reads (GetX/W/SP) and non-immediate writes (SetX/W) emit only mov/lea/movq
        // and never modify RFLAGS, so CMP/FCMP; CSEL; (CSEL/B.cond) keeps live RFLAGS across them.
        const auto op = inst->GetOpcode();
        const bool is_csel = op == IR::Opcode::ConditionalSelect32 ||
                             op == IR::Opcode::ConditionalSelect64;
        const bool preserves_flags = is_csel ||
                                     op == IR::Opcode::A64GetX ||
                                     op == IR::Opcode::A64GetW ||
                                     op == IR::Opcode::A64GetSP ||
                                     ((op == IR::Opcode::A64SetX || op == IR::Opcode::A64SetW) &&
                                      (!inst->GetArg(1).IsImmediate() ||
                                       ctx.GetDirectOps(inst).op0.kind != EmitContext::DirectOpKind::None));
        const bool is_side_exit_if = op == IR::Opcode::A64SideExitIf;
        if (!(is_side_exit_if || preserves_flags)) {
            host_flags_mode = HostFlagsMode::None;
        }
        // x86Sim Perf 22 + Inv 171/172 (H2-1): live check-bit flag from preceding IsZero or TestBit.
        EmitContext::CheckBitFlag cbf_after = EmitContext::CheckBitFlag::None;
        if (op == IR::Opcode::A64SetCheckBit) {
            cbf_after = ctx.GetCheckBitFlag(inst);
            if (cbf_after == EmitContext::CheckBitFlag::None && !inst->GetArg(0).IsImmediate() &&
                inst->GetArg(0).GetInst() == prev_inst &&
                (prev_inst->GetOpcode() == IR::Opcode::IsZero32 || prev_inst->GetOpcode() == IR::Opcode::IsZero64)) {
                cbf_after = EmitContext::CheckBitFlag::ZfIsOne;
            }
        }
        host_check_bit_flag = EmitContext::CheckBitFlag::None;
        side_exit_bit_flag = EmitContext::CheckBitFlag::None;
        if (op == IR::Opcode::A64SideExitIfBit) {
            side_exit_bit_flag = ctx.GetCheckBitFlag(inst);
            if (side_exit_bit_flag == EmitContext::CheckBitFlag::None && !inst->GetArg(0).IsImmediate() &&
                prev_inst && inst->GetArg(0).GetInst() == prev_inst &&
                (prev_inst->GetOpcode() == IR::Opcode::IsZero32 || prev_inst->GetOpcode() == IR::Opcode::IsZero64)) {
                side_exit_bit_flag = EmitContext::CheckBitFlag::ZfIsOne;
            }
        }

        // Call the relevant Emit* member function.
        switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)            \
    case IR::Opcode::name:                 \
        A64EmitX64::Emit##name(ctx, inst); \
        break;
#define A32OPC(...)
#define A64OPC(name, type, ...)               \
    case IR::Opcode::A64##name:               \
        A64EmitX64::EmitA64##name(ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

        default:
            ASSERT_MSG(false, "Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        ctx.reg_alloc.EndOfAllocScope();
        if (flags_after != HostFlagsMode::None) {
            host_flags_mode = flags_after;
        } else if (!preserves_flags) {
            host_flags_mode = HostFlagsMode::None;
        }
        host_check_bit_flag = cbf_after;
        prev_prev_inst = prev_inst;
        prev_inst = inst;

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(reg_alloc);
            host_flags_mode = HostFlagsMode::None;  // the dump's code changed the host flags
            host_check_bit_flag = EmitContext::CheckBitFlag::None;
            host_rbx_holds_pc = false;
        }
    }

    reg_alloc.AssertNoMoreUses();

    if (conf.enable_cycle_counting) {
        EmitAddCycles(block.CycleCount());
        host_flags_mode = HostFlagsMode::None;  // its sub changed the host flags
        host_check_bit_flag = EmitContext::CheckBitFlag::None;
        host_rbx_holds_pc = false;
    }
    block_sets_fpcr = std::any_of(block.begin(), block.end(), [](const IR::Inst& i) { return i.GetOpcode() == IR::Opcode::A64SetFPCR; });
    EmitX64::EmitTerminal(block.TerminalRef(), ctx.Location().SetSingleStepping(false), ctx.IsSingleStep());
    host_flags_mode = HostFlagsMode::None;
    host_check_bit_flag = EmitContext::CheckBitFlag::None;
    host_rbx_holds_pc = false;
    set_pc_feeds_terminal = false;
    code.int3();

    for (auto& deferred_emit : ctx.deferred_emits) {
        deferred_emit();
    }
    block_sets_fpcr = true;
    if (!ctx.deferred_emits.empty()) {
        code.int3();  // Load 1: the guard after deferred code only when there is some (one int3 already ends the terminal)
    }

    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);

    const A64::LocationDescriptor descriptor{block.Location()};
    const A64::LocationDescriptor end_location{block.EndLocation()};

    const auto range = boost::icl::discrete_interval<u64>::closed(descriptor.PC(), end_location.PC() - 1);
    block_ranges.AddRange(range, descriptor);

    auto bd = RegisterBlock(descriptor, entrypoint, size);
    // Track persistable blocks (no host calls; PC filter applied at save time).
    if (!ctx.has_host_call && !ctx.IsSingleStep()) {
        block_descriptors.find(descriptor).value().persistable = 1;
        bd.persistable = 1;
    }
    return bd;
}

// x86Sim: hand-written objc_msgSend cache probe matching iOS 27.0 sim libobjcMsgSend
// (isa mask 0x7ffffffffffff8, cache at class+0x10, HIGH_16_BIG_ADDRS, bucket {imp^class, sel},
// post-index ldp #-16). One x86 block; hit → FastDispatch to IMP; miss → uncached; nil → LR.
A64EmitX64::BlockDescriptor A64EmitX64::EmitInlineObjCMsgSend(IR::LocationDescriptor location, bool is_super2) {
    ASSERT(conf.inline_objc_msgsend != 0);
    ASSERT(conf.inline_objc_uncached != 0);

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    code.align();
    const u8* const entrypoint = code.getCurr();

    constexpr u64 kCacheOffset = 0x10;

    const auto reg_off = [](size_t i) {
        return JSO(reg) + sizeof(u64) * i;
    };
    const auto vec_off = [](size_t i) {
        // Each V register is 2×u64 in A64JitState::vec.
        return JSO(vec) + sizeof(u64) * 2 * i;
    };

    Xbyak::Label nil_path, tagged_path, miss_path, hit_path, wrap_setup, wrap_loop, probe_loop;
    constexpr auto Near = Xbyak::CodeGenerator::T_NEAR;

    if (is_super2) {
        // objc_msgSendSuper2(struct objc_super *super, SEL op, ...):
        //   ldp x0, x16, [x0]; ldr x16, [x16, #8]; mov x15, x16
        LoadGuestX(rax, 0);
        LoadGuestX(rcx, 1);
        code.and_(rax, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(rdx, qword[rax + 8]);  // cur_cls = super->super_class
        code.mov(rax, qword[rax]);      // receiver = super->receiver
        StoreGuestX(0, rax);
        code.and_(rdx, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(rdx, qword[rdx + 8]);  // super_cls = cur_cls->superclass
    } else {
        // rax = obj (x0), rcx = sel (x1)
        LoadGuestX(rax, 0);
        LoadGuestX(rcx, 1);

        code.test(rax, rax);
        code.jz(nil_path, Near);
        code.js(tagged_path, Near);  // MSB set ⇒ tagged

        // cls = *obj & isa_mask (TBI on the object pointer). Fused L1D mask loads.
        code.mov(rdx, rax);
        code.and_(rdx, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(rdx, qword[rdx]);  // raw isa
        code.and_(rdx, qword[r15 + JSO(const_msgsend_isa_mask)]);  // class
    }

    // cache = *(class+0x10); buckets = cache & mask48; mask = cache >> 48
    code.mov(r8, qword[rdx + kCacheOffset]);
    code.mov(r9, r8);
    code.and_(r9, qword[r15 + JSO(const_buckets_mask)]);  // buckets
    code.shr(r8, 48);                                     // mask in r8d

    // idx = sel & mask; cur = buckets + idx*16; first = cur
    code.mov(r10d, ecx);
    code.and_(r10d, r8d);
    code.shl(r10, 4);
    code.add(r10, r9);  // cur
    code.mov(r11, r10); // first

    code.L(probe_loop);
    code.mov(rbx, qword[r10 + 8]);  // bsel first: see the LDP note in load_store_register_pair.cpp
    code.mov(rax, qword[r10]);      // stored_imp
    code.sub(r10, 16);
    code.cmp(rbx, rcx);
    code.je(hit_path, Near);
    code.test(rbx, rbx);
    code.jz(miss_path, Near);
    code.cmp(r10, r9);
    code.jae(probe_loop);

    // Wrap to last bucket
    code.L(wrap_setup);
    code.mov(r10, r8);
    code.shl(r10, 4);
    code.add(r10, r9);

    code.L(wrap_loop);
    code.mov(rbx, qword[r10 + 8]);  // bsel first: see the LDP note in load_store_register_pair.cpp
    code.mov(rax, qword[r10]);      // stored_imp
    code.sub(r10, 16);
    code.cmp(rbx, rcx);
    code.je(hit_path, Near);
    code.test(rbx, rbx);
    code.jz(miss_path, Near);
    code.cmp(r10, r11);
    code.ja(wrap_loop);
    code.jmp(miss_path, Near);

    const bool populate_site_ic =
        InlineFastDispatch() && conf.shared_translations &&
        A64::LocationDescriptor{location}.FPCR().Value() == 0;

    code.L(hit_path);
    if (populate_site_ic) {
        // Preserve exact probed (cache_word, cls, bucket_ptr, stored_imp) in r8..r11 across
        // the IMP cache / FastDispatchTable probe (which never touches r8..r11) for call-site IC refill.
        code.shl(r8, 48);
        code.or_(r8, r9);             // r8  = exact cache_word = *(cls + 0x10)
        code.mov(r9, rdx);            // r9  = cls
        code.lea(r10, ptr[r10 + 16]); // r10 = exact matching bucket_ptr
        code.mov(r11, rax);           // r11 = stored_imp (imp ^ cls)
    }
    code.xor_(rax, rdx);  // imp ^= class
    // Optional counters (conf.inline_objc_hit_counter non-null).
    if (conf.inline_objc_hit_counter) {
        EmitMovAbs64(rbx, reinterpret_cast<u64>(conf.inline_objc_hit_counter), RelocKind::ObjcHitCounter);
        code.lock();
        code.inc(qword[rbx]);
    }
    code.mov(qword[r15 + JSO(pc)], rax);
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    if (InlineFastDispatch() && conf.shared_translations) {
        // x86Sim Inv 164/165: probe per-thread 128-entry L1D-resident IMP cache first (validated
        // against *invalidate_gen_ptr), falling back to the 2-way shared FastDispatchTable on miss
        // and refilling L1 (+ per-call-site monomorphic IC when entered from a direct BL miss).
        EmitStaticLocationDescriptor(location, rax);
        Xbyak::Label imp_l1_flush, imp_l1_miss, imp_fd_way1, imp_fd_hit, imp_fd_miss, imp_flush_loop;
        Xbyak::Label ic_populate_and_jmp, ic_skip_pop;
        EmitLoadInvalidateGen(rcx);
        code.cmp(rcx, qword[r15 + JSO(objc_imp_gen)]);
        code.jne(imp_l1_flush, Near);

        code.mov(edx, ebx);
        code.shr(edx, 2);
        code.mov(eax, ebx);
        code.shr(eax, 10);
        code.xor_(edx, eax);
        code.and_(edx, u32(A64JitState::ObjcImpCacheSize - 1));
        code.shl(edx, 4);
        code.cmp(rbx, qword[r15 + rdx + JSO(objc_imp_cache)]);
        code.jne(imp_l1_miss, Near);
        if (populate_site_ic) {
            code.mov(rax, qword[r15 + rdx + JSO(objc_imp_cache) + 8]);
            code.jmp(ic_populate_and_jmp, Near);
        } else {
            code.jmp(qword[r15 + rdx + JSO(objc_imp_cache) + 8]);
        }

        code.L(imp_l1_flush);
        code.mov(qword[r15 + JSO(objc_imp_gen)], rcx);
        code.mov(rax, u64(0xFFFFFFFFFFFFFFFFull));
        code.lea(rdi, ptr[r15 + JSO(objc_imp_cache)]);
        code.mov(ecx, u32(A64JitState::ObjcImpCacheSize));
        code.L(imp_flush_loop);
        code.mov(qword[rdi], rax);
        code.add(rdi, 16);
        code.dec(ecx);
        code.jnz(imp_flush_loop);
        // ObjcSiteICEntry carries its own per-entry `gen` field (in existing 24 B padding), so
        // stale call-site entries self-invalidate lazily without a 32 KiB per-thread L1D flush storm.
        code.mov(edx, ebx);
        code.shr(edx, 2);
        code.mov(eax, ebx);
        code.shr(eax, 10);
        code.xor_(edx, eax);
        code.and_(edx, u32(A64JitState::ObjcImpCacheSize - 1));
        code.shl(edx, 4);

        code.L(imp_l1_miss);
        EmitLoadFastDispatchTable(rsi);
        code.mov(rcx, rbx);
        code.crc32(rcx, rsi);
        code.and_(ecx, dword[r15 + JSO(fd_mask)]);
        code.movdqa(xmm0, xword[rsi + rcx]);
        code.movq(rax, xmm0);
        code.not_(rax);
        code.cmp(rbx, rax);
        code.je(imp_fd_hit, Near);
        code.L(imp_fd_way1);
        code.xor_(ecx, 16);
        code.movdqa(xmm0, xword[rsi + rcx]);
        code.movq(rax, xmm0);
        code.not_(rax);
        code.cmp(rbx, rax);
        code.jne(imp_fd_miss, Near);
        code.L(imp_fd_hit);
        code.pextrq(rax, xmm0, 1);
        code.mov(qword[r15 + rdx + JSO(objc_imp_cache)], rbx);
        code.mov(qword[r15 + rdx + JSO(objc_imp_cache) + 8], rax);
        if (populate_site_ic) {
            code.L(ic_populate_and_jmp);
            code.mov(ecx, dword[r15 + JSO(objc_site_miss_idx)]);
            code.test(ecx, ecx);
            code.js(ic_skip_pop, Near);
            code.mov(dword[r15 + JSO(objc_site_miss_idx)], u32(0xFFFFFFFFu));
            code.and_(ecx, u32(A64JitState::ObjcSiteICSize - 1));
            code.shl(rcx, 6);
            code.lea(rdi, ptr[r15 + rcx + JSO(objc_site_ic)]);
            code.mov(qword[rdi + offsetof(A64JitState::ObjcSiteICEntry, cls)], r9);
            code.mov(qword[rdi + offsetof(A64JitState::ObjcSiteICEntry, cache_word)], r8);
            code.mov(qword[rdi + offsetof(A64JitState::ObjcSiteICEntry, bucket_ptr)], r10);
            code.mov(qword[rdi + offsetof(A64JitState::ObjcSiteICEntry, stored_imp)], r11);
            code.mov(qword[rdi + offsetof(A64JitState::ObjcSiteICEntry, host_ep)], rax);
            code.mov(rcx, qword[r15 + JSO(objc_imp_gen)]);
            code.mov(qword[rdi + offsetof(A64JitState::ObjcSiteICEntry, gen)], rcx);
            code.L(ic_skip_pop);
        }
        code.jmp(rax);

        code.L(imp_fd_miss);
        if (populate_site_ic) {
            code.mov(dword[r15 + JSO(objc_site_miss_idx)], u32(0xFFFFFFFFu));
        }
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else if (InlineFastDispatch()) {
        // x86Sim Typing 1: the IMP's fast dispatch probe here (its own indirect jump; FPCR is the block's)
        block_sets_fpcr = false;
        EmitInlineFastDispatch(location, true);
        block_sets_fpcr = true;
    } else if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else {
        code.ReturnFromRunCode();
    }

    code.L(miss_path);
    if (populate_site_ic) {
        code.mov(dword[r15 + JSO(objc_site_miss_idx)], u32(0xFFFFFFFFu));
    }
    if (conf.inline_objc_miss_counter) {
        EmitMovAbs64(rbx, reinterpret_cast<u64>(conf.inline_objc_miss_counter), RelocKind::ObjcMissCounter);
        code.lock();
        code.inc(qword[rbx]);
    }
    // Sink x15/x16 stores out of the hit path: only __objc_msgSend_uncached reads them.
    StoreGuestX(15, rdx);
    StoreGuestX(16, rdx);
    code.mov(rax, conf.inline_objc_uncached);
    code.mov(qword[r15 + JSO(pc)], rax);
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else {
        code.ReturnFromRunCode();
    }

    if (!is_super2) {
        code.L(tagged_path);
        if (populate_site_ic) {
            code.mov(dword[r15 + JSO(objc_site_miss_idx)], u32(0xFFFFFFFFu));
        }
        if (conf.inline_objc_miss_counter) {
            EmitMovAbs64(rbx, reinterpret_cast<u64>(conf.inline_objc_miss_counter), RelocKind::ObjcMissCounter);
            code.lock();
            code.inc(qword[rbx]);
        }
        code.mov(rax, conf.inline_objc_tagged ? conf.inline_objc_tagged : conf.inline_objc_uncached);
        code.mov(qword[r15 + JSO(pc)], rax);
        code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
        if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
            code.jmp(terminal_handler_fast_dispatch_hint);
        } else {
            code.ReturnFromRunCode();
        }

        code.L(nil_path);
        if (populate_site_ic) {
            code.mov(dword[r15 + JSO(objc_site_miss_idx)], u32(0xFFFFFFFFu));
        }
        // Match Apple nil msgSend: x0=0, x1=0, d0–d3=0, return to LR
        code.xor_(eax, eax);
        StoreGuestX(0, rax);
        StoreGuestX(1, rax);
        for (size_t i = 0; i < 4; i++) {
            code.mov(qword[r15 + vec_off(i)], u64(0));
            code.mov(qword[r15 + vec_off(i) + 8], u64(0));
        }
        LoadGuestX(rax, 30);
        code.mov(qword[r15 + JSO(pc)], rax);
        code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
        block_sets_fpcr = false;
        EmitTerminalImpl(IR::Term::PopRSBHint{}, location, false);
        block_sets_fpcr = true;
    }

    code.int3();

    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);
    const A64::LocationDescriptor descriptor{location};
    // Cover a small window so IC IVAU near the entry still finds us.
    const auto range = boost::icl::discrete_interval<u64>::closed(descriptor.PC(), descriptor.PC() + 7);
    block_ranges.AddRange(range, descriptor);
    PerfMapRegister(entrypoint, code.getCurr(), is_super2 ? "a64_inline_objc_msgSendSuper2" : "a64_inline_objc_msgSend");
    auto bd = RegisterBlock(descriptor, entrypoint, size);
    block_descriptors.find(descriptor).value().persistable = 1;
    return bd;
}

A64EmitX64::InlineArcMatch A64EmitX64::MatchInlineArc(u64 pc) const {
    if (pc == 0) return {};
    if (pc == conf.inline_objc_claim_rv) return {InlineArcKind::ClaimRV, 0};
    if (pc == conf.inline_objc_autorelease_rv) return {InlineArcKind::AutoreleaseRV, 0};
    if (pc == conf.inline_objc_retain_autorelease_rv) return {InlineArcKind::RetainAutoreleaseRV, 0};
    if (pc == conf.inline_objc_retain) return {InlineArcKind::RetainX, 0};
    if (pc == conf.inline_objc_release) return {InlineArcKind::ReleaseX, 0};
    if (pc == conf.inline_tlv_get_addr) return {InlineArcKind::TlvGetAddr, 0};
    if (pc == conf.inline_dispatch_once) return {InlineArcKind::DispatchOnce, 0};
    if (pc == conf.inline_dispatch_once_f) return {InlineArcKind::DispatchOnceF, 0};
    if (pc == conf.inline_platform_memmove || pc == conf.inline_platform_memcpy) return {InlineArcKind::PlatformMemmove, 0};
    if (pc == conf.inline_platform_bzero) return {InlineArcKind::PlatformBzero, 0};
    if (pc == conf.inline_pthread_mutex_lock) return {InlineArcKind::PthreadMutexLock, 0};
    if (pc == conf.inline_pthread_mutex_unlock) return {InlineArcKind::PthreadMutexUnlock, 0};
    if (pc == conf.inline_pthread_mutex_trylock) return {InlineArcKind::PthreadMutexTrylock, 0};
    if (conf.inline_hooks && conf.inline_hook_count) {
        const std::size_t n = __atomic_load_n(conf.inline_hook_count, __ATOMIC_ACQUIRE);
        for (std::size_t i = 0; i < n; i++) {
            if (conf.inline_hooks[i].entry_pc == pc) {
                return {InlineArcKind::Hook, 0, conf.inline_hooks[i].kind, conf.inline_hooks[i].slow_pc, conf.inline_hooks[i].aux_w0};
            }
        }
    }
    for (int i = 0; i < 29; i++) {
        if (conf.inline_objc_retain_x[i] == pc) return {InlineArcKind::RetainX, i};
        if (conf.inline_objc_release_x[i] == pc) return {InlineArcKind::ReleaseX, i};
    }
    return {};
}

// x86Sim PR #73: hand-written x86-64 fast paths for iOS 27.2 libobjc.A.dylib ARC entry blocks
// (and optional _tlv_get_addr). Verified against exact iOS 27.2 machine words before arming in objc.cpp.
// Any slow-path bit (raw isa, custom RR, overflow, sidetable underflow, dealloc, non-empty TLS,
// uninitialized class) falls back untouched to guest code at entry+8 (retain/release) or entry+4 (*RV/tlv).
A64EmitX64::BlockDescriptor A64EmitX64::EmitInlineObjCArc(IR::LocationDescriptor location, InlineArcMatch match) {
    ASSERT(match.kind != InlineArcKind::None);

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    code.align();
    const u8* const entrypoint = code.getCurr();
    const A64::LocationDescriptor descriptor{location};
    const u64 entry_pc = descriptor.PC();

    constexpr u64 kIsaMask = 0x00007ffffffffff8ull;
    constexpr u64 kTbi = 0x00ffffffffffffffull;
    constexpr u64 kRcOne = 0x0100000000000000ull;
    constexpr u64 kTlsObjMask = 0x7ffffffffffffffcull;
    constexpr auto Near = Xbyak::CodeGenerator::T_NEAR;

    auto emit_ret = [&]() {
        LoadGuestX(rax, 30);
        code.mov(qword[r15 + JSO(pc)], rax);
        code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
        block_sets_fpcr = false;
        EmitTerminalImpl(IR::Term::PopRSBHint{}, location, false);
        block_sets_fpcr = true;
    };

    auto emit_fallback = [&](u64 target_pc) {
        code.mov(rax, target_pc);
        code.mov(qword[r15 + JSO(pc)], rax);
        code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
        if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
            code.jmp(terminal_handler_fast_dispatch_hint);
        } else {
            code.ReturnFromRunCode();
        }
    };

    auto emit_load_tsd = [&](const Xbyak::Reg64& dst) {
        if (conf.shared_translations) {
            code.mov(dst, qword[r15 + JSO(tpidrro_el0_val)]);
        } else if (conf.tpidrro_el0) {
            code.mov(dst, u64(conf.tpidrro_el0));
            code.mov(dst, qword[dst]);
        } else {
            code.xor_(dst.cvt32(), dst.cvt32());
        }
    };

    // Replay `stp x22, x21, [sp, #-0x30]!` (+0x00 of *ReturnValue) before jumping to entry_pc + 4.
    auto emit_rv_prologue_fallback = [&]() {
        LoadGuestX(rax, 31);
        code.sub(rax, 0x30);
        StoreGuestX(31, rax);
        LoadGuestX(rcx, 22);
        code.mov(qword[rax], rcx);
        LoadGuestX(rcx, 21);
        code.mov(qword[rax + 8], rcx);
        emit_fallback(entry_pc + 4);
    };

    // x86Sim Inv 173 (H3-1): generic verified w[0] prologue replay for fail-closed ObjC inline hooks.
    auto emit_replay_w0_fallback = [&]() {
        const u32 w0 = match.aux_w0;
        if (w0 == 0 || w0 == 0xd503237fu || w0 == 0xd503245fu) {
            // pacibsp / bti c (or pre-skipped)
        } else if ((w0 & 0xffc003ffu) == 0xd10003ffu) {
            // sub sp, sp, #imm12 (sh=0)
            const u32 imm = (w0 >> 10) & 0xfffu;
            LoadGuestX(rax, 31);
            code.sub(rax, imm);
            StoreGuestX(31, rax);
        } else if ((w0 & 0xffc003e0u) == 0xa98003e0u) {
            // stp Xt, Xt2, [sp, #simm7]! (pre-index)
            const int rt = static_cast<int>(w0 & 31u);
            const int rt2 = static_cast<int>((w0 >> 10) & 31u);
            const int32_t simm7 = static_cast<int32_t>((w0 >> 15) << 25) >> 25;
            const int32_t off = simm7 * 8;
            LoadGuestX(rax, 31);
            code.add(rax, off);
            StoreGuestX(31, rax);
            code.and_(rax, qword[r15 + JSO(const_tbi_mask)]);
            if (rt == 31) code.xor_(ecx, ecx);
            else LoadGuestX(rcx, rt);
            code.mov(qword[rax], rcx);
            if (rt2 == 31) code.xor_(edx, edx);
            else LoadGuestX(rdx, rt2);
            code.mov(qword[rax + 8], rdx);
        } else if ((w0 & 0xffc003e0u) == 0xa90003e0u) {
            // stp Xt, Xt2, [sp, #simm7] (signed offset)
            const int rt = static_cast<int>(w0 & 31u);
            const int rt2 = static_cast<int>((w0 >> 10) & 31u);
            const int32_t simm7 = static_cast<int32_t>((w0 >> 15) << 25) >> 25;
            const int32_t off = simm7 * 8;
            LoadGuestX(rax, 31);
            code.add(rax, off);
            code.and_(rax, qword[r15 + JSO(const_tbi_mask)]);
            if (rt == 31) code.xor_(ecx, ecx);
            else LoadGuestX(rcx, rt);
            code.mov(qword[rax], rcx);
            if (rt2 == 31) code.xor_(edx, edx);
            else LoadGuestX(rdx, rt2);
            code.mov(qword[rax + 8], rdx);
        } else if ((w0 & 0xffe0ffe0u) == 0xaa0003e0u) {
            // mov Xd, Xm (orr Xd, xzr, Xm)
            const int rd = static_cast<int>(w0 & 31u);
            const int rm = static_cast<int>((w0 >> 16) & 31u);
            if (rd != 31) {
                if (rm == 31) code.xor_(ecx, ecx);
                else LoadGuestX(rcx, rm);
                StoreGuestX(rd, rcx);
            }
        } else if ((w0 & 0xffc00000u) == 0xf9400000u) {
            // ldr Xt, [Xn, #uimm12*8]
            const int rt = static_cast<int>(w0 & 31u);
            const int rn = static_cast<int>((w0 >> 5) & 31u);
            const u32 off = ((w0 >> 10) & 0xfffu) * 8u;
            LoadGuestX(rax, rn);
            code.and_(rax, qword[r15 + JSO(const_tbi_mask)]);
            code.mov(rcx, qword[rax + off]);
            if (rt != 31) StoreGuestX(rt, rcx);
        } else if ((w0 & 0xfe000000u) == 0xb4000000u) {
            // cbz / cbnz Xt, #simm19
            const bool is_cbnz = ((w0 >> 24) & 1u) != 0;
            const int rt = static_cast<int>(w0 & 31u);
            const int32_t simm19 = static_cast<int32_t>((w0 >> 5) << 13) >> 13;
            const u64 branch_pc = entry_pc + static_cast<s64>(simm19) * 4;
            Xbyak::Label not_taken;
            if (rt == 31) {
                code.xor_(eax, eax);
            } else {
                LoadGuestX(rax, rt);
            }
            code.test(rax, rax);
            if (is_cbnz) code.jz(not_taken, Near);
            else code.jnz(not_taken, Near);
            emit_fallback(branch_pc);
            code.L(not_taken);
        }
        emit_fallback(match.slow_pc);
    };

    // Inv 159: inline AutoreleasePoolPage::moveTLSAutoreleaseToPool fast path.
    // Spills a pending ReturnAutoreleaseInfo in (r9 = TSD[0x2c], r10 = TSD[0x2d]) onto
    // hotPage() = TSD[0x2b] (`AutoreleasePoolPageData`: magic @ +0x00 == 0xa1a1a1a1,
    // next @ +0x10, begin = page + 0x38, end = page + 0x1000 — verified against iOS 27.2 libobjc).
    // Preserves r8 (tsd), rdi, rbx, rcx, rdx; clobbers rax, rsi, r9, r10, r11.
    // On any blocked/sentinel/empty/full/unaligned state, jumps to slow_path with ZERO writes.
    auto emit_spill_tls_to_pool = [&](Xbyak::Label& slow_path) {
        code.test(r9, r9);
        code.jle(slow_path, Near);           // rejects 0, -1 (blockedInfo), and bit-63 tagged
        code.test(r9.cvt8(), 1);
        code.jz(slow_path, Near);            // requires ReturnAutoreleaseInfo::hasValue (bit 0)
        code.mov(rax, kTlsObjMask);
        code.and_(r9, rax);                  // prev_obj = tls0 & 0x7ffffffffffffffc
        code.cmp(r9, 0x10000);
        code.jb(slow_path, Near);            // rejects sentinels 1..3 and invalid low pointers

        code.mov(rax, qword[r8 + 0x158]);    // hotPage = TSD[0x2b]
        code.cmp(rax, 0x10000);
        code.jb(slow_path, Near);            // rejects nullptr (0) and EMPTY_POOL_PLACEHOLDER (1)
        code.test(rax.cvt32(), 0xfffu);
        code.jnz(slow_path, Near);           // AutoreleasePoolPage is 4096-byte aligned
        code.cmp(dword[rax], 0xa1a1a1a1u);   // page->magic.m[0]
        code.jne(slow_path, Near);

        code.mov(rsi, qword[rax + 0x10]);    // next = page->next
        code.lea(r11, ptr[rax + 0x38]);      // begin() = page + sizeof(AutoreleasePoolPageData)
        code.cmp(rsi, r11);
        code.jb(slow_path, Near);
        code.lea(r11, ptr[rax + 0x1000]);    // end() = page + PAGE_MAX_SIZE
        code.cmp(rsi, r11);
        code.jae(slow_path, Near);           // full page -> guest autoreleaseFullPage
        code.test(rsi.cvt8(), 7);
        code.jnz(slow_path, Near);           // 8-byte slot alignment

        // Commit atomically (cannot fail): *next++ = prev_obj; clear TSD[0x2c..0x2d].
        code.mov(qword[rsi], r9);
        code.add(rsi, 8);
        code.mov(qword[rax + 0x10], rsi);
        code.xor_(r10.cvt32(), r10.cvt32());
        code.mov(qword[r8 + 0x160], r10);
        code.mov(qword[r8 + 0x168], r10);
    };

    const char* perf_name = "a64_inline_objc_arc";

    if (match.kind == InlineArcKind::RetainX) {
        perf_name = "a64_inline_objc_retain";
        Xbyak::Label retry, fast_ret, slow_path;
        LoadGuestX(rdi, match.reg);
        code.test(rdi, rdi);
        code.jle(fast_ret, Near);
        code.mov(rsi, rdi);
        code.and_(rsi, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(rax, qword[rsi]);  // old_isa
        code.L(retry);
        code.test(al, 1);
        code.jz(slow_path, Near);  // !nonpointer
        code.mov(rcx, rax);
        code.and_(rcx, qword[r15 + JSO(const_arc_isa_mask)]);
        code.jz(slow_path, Near);  // and sets ZF
        code.mov(rdx, qword[rcx + 0x20]);  // cls->bits
        code.test(dl, 4);
        code.jz(slow_path, Near);  // !FAST_HAS_DEFAULT_RR
        code.mov(rcx, rax);
        code.shr(rcx, 55);
        code.jz(fast_ret, Near);   // shr sets ZF: (isa >> 55) == 0 -> immortal/constant object
        code.mov(rdx, rax);
        code.add(rdx, qword[r15 + JSO(const_rc_one)]);
        code.jc(slow_path, Near);  // extra_rc overflow
        code.lock();
        code.cmpxchg(qword[rsi], rdx);
        code.jne(retry);
        code.L(fast_ret);
        if (match.reg != 0) StoreGuestX(0, rdi);
        emit_ret();
        code.L(slow_path);
        if (match.reg != 0) StoreGuestX(0, rdi);
        emit_fallback(entry_pc + 8);
    } else if (match.kind == InlineArcKind::ReleaseX) {
        perf_name = "a64_inline_objc_release";
        Xbyak::Label retry, fast_ret, slow_path;
        LoadGuestX(rdi, match.reg);
        code.test(rdi, rdi);
        code.jle(fast_ret, Near);
        code.mov(rsi, rdi);
        code.and_(rsi, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(rax, qword[rsi]);  // old_isa
        code.L(retry);
        code.test(al, 1);
        code.jz(slow_path, Near);  // !nonpointer
        code.mov(rcx, rax);
        code.and_(rcx, qword[r15 + JSO(const_arc_isa_mask)]);
        code.jz(slow_path, Near);  // and sets ZF
        code.mov(rdx, qword[rcx + 0x20]);  // cls->bits
        code.test(dl, 4);
        code.jz(slow_path, Near);  // !FAST_HAS_DEFAULT_RR
        code.mov(rcx, rax);
        code.shr(rcx, 55);
        code.jz(fast_ret, Near);   // shr sets ZF: (isa >> 55) == 0 -> immortal/constant object
        code.cmp(rcx, 2);
        code.jbe(slow_path, Near);  // 1 = sidetable underflow, 2 = dealloc -> fallback untouched
        code.mov(rdx, rax);
        code.sub(rdx, qword[r15 + JSO(const_rc_one)]);
        code.lock();
        code.cmpxchg(qword[rsi], rdx);
        code.jne(retry);
        code.L(fast_ret);
        if (match.reg != 0) StoreGuestX(0, rdi);
        emit_ret();
        code.L(slow_path);
        if (match.reg != 0) StoreGuestX(0, rdi);
        emit_fallback(entry_pc + 8);
    } else if (match.kind == InlineArcKind::ClaimRV) {
        perf_name = "a64_inline_objc_claimRV";
        Xbyak::Label have_pending, stale_tls, do_retain, retain_retry, fast_ret, retain_slow, slow_path;
        emit_load_tsd(r8);
        code.test(r8, r8);
        code.jz(slow_path, Near);
        code.mov(r9, qword[r8 + 0x160]);   // TSD[0x2c]
        code.mov(r10, qword[r8 + 0x168]);  // TSD[0x2d]
        code.cmp(r9, -1);
        code.je(do_retain, Near);
        code.cmp(r9, 3);
        code.ja(have_pending, Near);
        code.test(r10, r10);
        code.jz(do_retain, Near);

        code.L(have_pending);
        LoadGuestX(rax, 30);
        code.sub(rax, r10);
        code.cmp(rax, 4);
        code.jne(stale_tls, Near);  // stale TLS -> inline spill to hotPage() + fall into do_retain
        code.test(r9.cvt8(), 1);
        code.jz(slow_path, Near);
        code.xor_(ecx, ecx);
        code.mov(qword[r8 + 0x160], rcx);
        code.mov(qword[r8 + 0x168], rcx);
        emit_ret();

        code.L(stale_tls);
        emit_spill_tls_to_pool(slow_path);

        // Clean unclaimed return: inline objc_retain_x0 directly.
        code.L(do_retain);
        LoadGuestX(rdi, 0);
        code.test(rdi, rdi);
        code.jle(fast_ret, Near);
        code.mov(rsi, rdi);
        code.mov(rbx, kTbi);
        code.and_(rsi, rbx);
        code.mov(rax, qword[rsi]);
        code.L(retain_retry);
        code.test(al, 1);
        code.jz(retain_slow, Near);
        code.mov(rcx, rax);
        code.mov(rbx, kIsaMask);
        code.and_(rcx, rbx);
        code.test(rcx, rcx);
        code.jz(retain_slow, Near);
        code.mov(rdx, qword[rcx + 0x20]);
        code.test(dl, 4);
        code.jz(retain_slow, Near);
        code.mov(rcx, rax);
        code.shr(rcx, 55);
        code.test(rcx, rcx);
        code.jz(fast_ret, Near);
        code.mov(rdx, kRcOne);
        code.add(rdx, rax);
        code.jc(retain_slow, Near);
        code.lock();
        code.cmpxchg(qword[rsi], rdx);
        code.jne(retain_retry);
        code.L(fast_ret);
        emit_ret();

        code.L(retain_slow);
        if (conf.inline_objc_retain_x[0] != 0) {
            // x0 already holds rdi, caller x30 untouched: tail-jump directly to _objc_retain_x0 + 8.
            emit_fallback(conf.inline_objc_retain_x[0] + 8);
        } else {
            code.jmp(slow_path, Near);
        }

        code.L(slow_path);
        emit_rv_prologue_fallback();
    } else if (match.kind == InlineArcKind::AutoreleaseRV || match.kind == InlineArcKind::RetainAutoreleaseRV) {
        const bool do_retain = (match.kind == InlineArcKind::RetainAutoreleaseRV);
        perf_name = do_retain ? "a64_inline_objc_retainAutoreleaseRV" : "a64_inline_objc_autoreleaseRV";
        Xbyak::Label tls_clean, check_init, publish_tls, rarv_cas, rarv_retained, fast_ret, slow_path;
        emit_load_tsd(r8);
        code.test(r8, r8);
        code.jz(slow_path, Near);
        code.mov(r9, qword[r8 + 0x160]);
        code.mov(r10, qword[r8 + 0x168]);
        code.mov(rax, r9);
        code.or_(rax, r10);
        code.jz(tls_clean, Near);
        emit_spill_tls_to_pool(slow_path);
        code.L(tls_clean);

        LoadGuestX(rdi, 0);
        code.test(rdi, rdi);
        code.jle(fast_ret, Near);  // nil/tagged with empty TLS -> return x0 unchanged

        code.mov(rsi, rdi);
        code.mov(rbx, kTbi);
        code.and_(rsi, rbx);
        code.mov(rax, qword[rsi]);  // raw_isa
        code.mov(rbx, kIsaMask);
        code.mov(rcx, rax);
        code.and_(rcx, rbx);  // cls
        code.test(rcx, rcx);
        code.jz(slow_path, Near);
        code.mov(rdx, qword[rcx + 0x20]);  // cls->bits
        if (do_retain) {
            code.test(dl, 4);
            code.jz(slow_path, Near);  // !FAST_HAS_DEFAULT_RR
        }

        // Check RW_INITIALIZED (bit 29 on rw->flags or meta->rw->flags if !(flags & RO_META)).
        code.mov(r9, rdx);
        code.and_(r9, rbx);
        code.test(r9, r9);
        code.jz(slow_path, Near);
        code.mov(r10.cvt32(), dword[r9]);
        code.test(r10.cvt8(), 1);
        code.jnz(check_init, Near);
        code.mov(r9, qword[rcx]);  // cls->ISA()
        code.and_(r9, rbx);
        code.test(r9, r9);
        code.jz(slow_path, Near);
        code.mov(r9, qword[r9 + 0x20]);  // meta->bits
        code.and_(r9, rbx);
        code.test(r9, r9);
        code.jz(slow_path, Near);
        code.mov(r10.cvt32(), dword[r9]);
        code.L(check_init);
        code.test(r10.cvt32(), 0x20000000u);
        code.jz(slow_path, Near);  // !RW_INITIALIZED

        if (do_retain) {
            // Perform inline retain BEFORE writing TLS so any fallback leaves TLS untouched.
            // Fast path: raw_isa (rax), cls (non-null), and FAST_HAS_DEFAULT_RR (dl & 4) are already verified.
            code.L(rarv_cas);
            code.test(al, 1);
            code.jz(slow_path, Near);
            code.mov(rcx, rax);
            code.shr(rcx, 55);
            code.test(rcx, rcx);
            code.jz(rarv_retained, Near);  // immortal object
            code.mov(rdx, kRcOne);
            code.add(rdx, rax);
            code.jc(slow_path, Near);  // overflow -> fallback before writing TLS
            code.lock();
            code.cmpxchg(qword[rsi], rdx);
            code.je(rarv_retained, Near);
            // Contended retry: rax now holds updated raw_isa; re-verify cls & FAST_HAS_DEFAULT_RR.
            code.mov(rcx, rax);
            code.mov(rbx, kIsaMask);
            code.and_(rcx, rbx);
            code.test(rcx, rcx);
            code.jz(slow_path, Near);
            code.mov(rdx, qword[rcx + 0x20]);
            code.test(dl, 4);
            code.jz(slow_path, Near);
            code.jmp(rarv_cas, Near);
            code.L(rarv_retained);
        } else {
            // PR #83 (Inv 143): FAST_HAS_DEFAULT_RR skips the 0xaa1d03fd check (iOS 27.2 +0x84 tbnz #2).
            // Only !FAST_HAS_DEFAULT_RR classes require `mov x29, x29` (0xaa1d03fd) at caller LR.
            code.test(dl, 4);
            code.jnz(publish_tls, Near);
            LoadGuestX(r9, 30);
            code.mov(rbx, kTbi);
            code.and_(r9, rbx);
            code.cmp(r9, 0x10000);
            code.jb(slow_path, Near);
            code.test(r9.cvt8(), 3);
            code.jnz(slow_path, Near);
            code.cmp(dword[r9], 0xaa1d03fdu);
            code.jne(slow_path, Near);
            code.L(publish_tls);
        }

        // Publish 2-slot TLS handshake: TSD[0x2c] = (obj & kTlsObjMask) | 1, TSD[0x2d] = lr.
        code.mov(rcx, rdi);
        code.mov(rbx, kTlsObjMask);
        code.and_(rcx, rbx);
        code.or_(rcx, 1);
        LoadGuestX(r10, 30);
        code.mov(qword[r8 + 0x160], rcx);
        code.mov(qword[r8 + 0x168], r10);

        code.L(fast_ret);
        emit_ret();

        code.L(slow_path);
        emit_rv_prologue_fallback();
    } else if (match.kind == InlineArcKind::TlvGetAddr) {
        perf_name = "a64_inline_tlv_get_addr";
        Xbyak::Label slow_path;
        emit_load_tsd(r8);
        code.test(r8, r8);
        code.jz(slow_path, Near);
        LoadGuestX(rdi, 0);  // tlv_descriptor*
        code.mov(rsi, rdi);
        code.mov(rbx, kTbi);
        code.and_(rsi, rbx);
        // iOS 27.2 arm64 compact TLV descriptor: uint32_t key @ +8, uint32_t offset @ +12.
        const bool compact32 = (conf.inline_tlv_w0 & 0xffffffe0u) == 0xb9400800u;
        if (compact32) {
            code.mov(ecx, dword[rsi + 8]);       // zero-extends uint32_t key -> rcx
            code.mov(rax, qword[r8 + rcx * 8]);  // TSD[key]
            code.test(rax, rax);
            code.jz(slow_path, Near);            // lazy TLS alloc -> guest fallback
            code.mov(edx, dword[rsi + 12]);      // zero-extends uint32_t offset -> rdx
            code.add(rax, rdx);
        } else {
            code.mov(rcx, qword[rsi + 8]);       // 64-bit key
            code.mov(rax, qword[r8 + rcx * 8]);  // TSD[key]
            code.test(rax, rax);
            code.jz(slow_path, Near);            // lazy TLS alloc -> guest fallback
            code.add(rax, qword[rsi + 16]);      // + 64-bit offset
        }
        StoreGuestX(0, rax);
        emit_ret();

        code.L(slow_path);
        // PR #76/#79: replay the verified w[0] opcode of _tlv_get_addr before resuming at entry_pc + 4.
        const u32 w0 = conf.inline_tlv_w0;
        if (w0 == 0xd503237fu || w0 == 0xd503245fu) {
            // pacibsp / bti c: no-op on non-PAC/BTI guest
        } else if ((w0 & 0xffffffe0u) == 0xd53bd060u) {
            // mrs xR, tpidrro_el0
            const int rt = static_cast<int>(w0 & 31u);
            if (rt != 31) {
                emit_load_tsd(rcx);
                StoreGuestX(rt, rcx);
            }
        } else if ((w0 & 0xffffffe0u) == 0xb9400800u) {
            // ldr wR, [x0, #8] (zero-extends to xR)
            const int rt = static_cast<int>(w0 & 31u);
            LoadGuestX(rdi, 0);
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(ecx, dword[rsi + 8]);
            if (rt != 31) StoreGuestX(rt, rcx);
        } else if ((w0 & 0xffffffe0u) == 0xf9400400u) {
            // ldr xR, [x0, #8]
            const int rt = static_cast<int>(w0 & 31u);
            LoadGuestX(rdi, 0);
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rcx, qword[rsi + 8]);
            if (rt != 31) StoreGuestX(rt, rcx);
        } else if ((w0 & 0xffff83e0u) == 0xa9408000u) {
            // ldp xRt, xRt2, [x0, #8]
            const int rt = static_cast<int>(w0 & 31u);
            const int rt2 = static_cast<int>((w0 >> 10) & 31u);
            LoadGuestX(rdi, 0);
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rcx, qword[rsi + 8]);
            code.mov(rdx, qword[rsi + 16]);
            if (rt != 31) StoreGuestX(rt, rcx);
            if (rt2 != 31) StoreGuestX(rt2, rdx);
        }
        emit_fallback(entry_pc + 4);
    } else if (match.kind == InlineArcKind::DispatchOnce || match.kind == InlineArcKind::DispatchOnceF) {
        perf_name = (match.kind == InlineArcKind::DispatchOnce) ? "a64_inline_dispatch_once" : "a64_inline_dispatch_once_f";
        Xbyak::Label slow_path;
        // Fast path: DLOCK_ONCE_DONE == ~0l (-1). Plain x86-64 aligned load has acquire semantics (TSO).
        LoadGuestX(rdi, 0);
        code.mov(rsi, rdi);
        code.mov(rbx, kTbi);
        code.and_(rsi, rbx);
        code.cmp(qword[rsi], -1);
        code.jne(slow_path, Near);
        emit_ret();

        code.L(slow_path);
        const u32 w0 = (match.kind == InlineArcKind::DispatchOnce) ? conf.inline_dispatch_once_w0 : conf.inline_dispatch_once_f_w0;
        if (w0 == 0xd503237fu || w0 == 0xd503245fu) {
            // pacibsp / bti c
        } else if ((w0 & 0xffffffe0u) == 0xc8dffc00u || (w0 & 0xffffffe0u) == 0xf9400000u) {
            // ldar xR, [x0] or ldr xR, [x0]
            const int rt = static_cast<int>(w0 & 31u);
            LoadGuestX(rdi, 0);
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rcx, qword[rsi]);
            if (rt != 31) StoreGuestX(rt, rcx);
        } else if ((w0 & 0xffc003ffu) == 0xd10003ffu) {
            // sub sp, sp, #imm12 (sh=0)
            const u32 imm = (w0 >> 10) & 0xfffu;
            LoadGuestX(rax, 31);
            code.sub(rax, imm);
            StoreGuestX(31, rax);
        } else if ((w0 & 0xffc003e0u) == 0xa98003e0u) {
            // stp xRt, xRt2, [sp, #simm7]! (pre-index)
            const int rt = static_cast<int>(w0 & 31u);
            const int rt2 = static_cast<int>((w0 >> 10) & 31u);
            const int32_t simm7 = static_cast<int32_t>((w0 >> 15) << 25) >> 25;
            const int32_t off = simm7 * 8;
            LoadGuestX(rax, 31);
            code.add(rax, off);
            StoreGuestX(31, rax);
            code.mov(rbx, kTbi);
            code.and_(rax, rbx);
            if (rt == 31) code.xor_(ecx, ecx);
            else LoadGuestX(rcx, rt);
            code.mov(qword[rax], rcx);
            if (rt2 == 31) code.xor_(edx, edx);
            else LoadGuestX(rdx, rt2);
            code.mov(qword[rax + 8], rdx);
        } else if (w0 == 0xf9400822u) {
            // ldr x2, [x1, #16] (_dispatch_once block invoke pointer)
            LoadGuestX(rdi, 1);
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rcx, qword[rsi + 16]);
            StoreGuestX(2, rcx);
        } else if ((w0 & 0xffe0ffe0u) == 0xaa0003e0u) {
            // mov xRd, xRm (orr xRd, xzr, xRm)
            const int rd = static_cast<int>(w0 & 31u);
            const int rm = static_cast<int>((w0 >> 16) & 31u);
            if (rd != 31) {
                if (rm == 31) code.xor_(ecx, ecx);
                else LoadGuestX(rcx, rm);
                StoreGuestX(rd, rcx);
            }
        }
        emit_fallback(entry_pc + 4);
    } else if (match.kind == InlineArcKind::PlatformMemmove) {
        perf_name = "a64_inline_platform_memmove";
        Xbyak::Label done, fwd1, fwd_rep, backward, bw8, bw1;
        LoadGuestX(rcx, 2);
        code.test(rcx, rcx);
        code.jz(done, Near);
        LoadGuestX(rdi, 0);
        LoadGuestX(rsi, 1);
        code.mov(rbx, kTbi);
        code.and_(rdi, rbx);
        code.and_(rsi, rbx);
        code.cmp(rdi, rsi);
        code.je(done, Near);
        // Overlap check: if unsigned (dst - src) < n, copy backwards (DF stays 0!).
        code.mov(rax, rdi);
        code.sub(rax, rsi);
        code.cmp(rax, rcx);
        code.jb(backward, Near);
        // Forward path: 8..16 B branchless overlap-safe pair, >16 B ERMS/FSRM rep movsb, 1..7 B byte loop.
        code.cmp(rcx, 8);
        code.jb(fwd1, Near);
        code.cmp(rcx, 16);
        code.ja(fwd_rep, Near);
        code.mov(rax, qword[rsi]);
        code.mov(rdx, qword[rsi + rcx - 8]);
        code.mov(qword[rdi], rax);
        code.mov(qword[rdi + rcx - 8], rdx);
        code.jmp(done, Near);
        code.L(fwd_rep);
        code.rep();
        code.movsb();
        code.jmp(done, Near);
        code.L(fwd1);
        code.mov(al, code.byte[rsi]);
        code.mov(code.byte[rdi], al);
        code.inc(rsi);
        code.inc(rdi);
        code.dec(rcx);
        code.jnz(fwd1);
        code.jmp(done, Near);
        // Backward overlap path: strictly DF=0 (safe for signal handlers, avoids slow std;rep movsb).
        code.L(backward);
        code.add(rdi, rcx);
        code.add(rsi, rcx);
        code.L(bw8);
        code.cmp(rcx, 8);
        code.jb(bw1, Near);
        code.sub(rsi, 8);
        code.sub(rdi, 8);
        code.mov(rax, qword[rsi]);
        code.mov(qword[rdi], rax);
        code.sub(rcx, 8);
        code.jmp(bw8);
        code.L(bw1);
        code.test(rcx, rcx);
        code.jz(done, Near);
        code.sub(rsi, 1);
        code.sub(rdi, 1);
        code.mov(al, code.byte[rsi]);
        code.mov(code.byte[rdi], al);
        code.sub(rcx, 1);
        code.jnz(bw1);
        code.L(done);
        emit_ret();
    } else if (match.kind == InlineArcKind::PlatformBzero) {
        perf_name = "a64_inline_platform_bzero";
        Xbyak::Label done, bz1, bz_rep;
        LoadGuestX(rcx, 1);
        code.test(rcx, rcx);
        code.jz(done, Near);
        LoadGuestX(rdi, 0);
        code.mov(rbx, kTbi);
        code.and_(rdi, rbx);
        code.xor_(eax, eax);
        code.cmp(rcx, 8);
        code.jb(bz1, Near);
        code.cmp(rcx, 16);
        code.ja(bz_rep, Near);
        code.mov(qword[rdi], rax);
        code.mov(qword[rdi + rcx - 8], rax);
        code.jmp(done, Near);
        code.L(bz_rep);
        code.rep();
        code.stosb();
        code.jmp(done, Near);
        code.L(bz1);
        code.mov(code.byte[rdi], al);
        code.inc(rdi);
        code.dec(rcx);
        code.jnz(bz1);
        code.L(done);
        emit_ret();
    } else if (match.kind == InlineArcKind::PthreadMutexLock || match.kind == InlineArcKind::PthreadMutexTrylock) {
        perf_name = (match.kind == InlineArcKind::PthreadMutexLock) ? "a64_inline_pthread_mutex_lock" : "a64_inline_pthread_mutex_trylock";
        Xbyak::Label slow_path;
        // Bit-exact Darling PTHREAD_MUTEX_NORMAL FIRSTFIT uncontended acquire (Inv 141).
        LoadGuestX(rdi, 0);
        code.mov(rbx, kTbi);
        code.and_(rdi, rbx);
        code.test(rdi, rdi);
        code.jz(slow_path, Near);

        emit_load_tsd(r8);
        code.test(r8, r8);
        code.jz(slow_path, Near);
        code.mov(r9, qword[r8 + 765 * 8]);       // kSelfTidSlot = 765 (pthread_threadid_np)
        code.test(r9, r9);
        code.jz(slow_path, Near);

        code.cmp(qword[rdi], 0x4d55545a);        // _PTHREAD_MUTEX_SIG_fast ('MUTZ')
        code.jne(slow_path, Near);
        code.mov(eax, dword[rdi + 0x0c]);        // mtxopts.value
        code.mov(ecx, eax);
        code.and_(ecx, 0x1c0);                   // policy field (bits 6..8)
        code.cmp(ecx, 0x80);                     // strictly FIRSTFIT (2)
        code.jne(slow_path, Near);
        code.test(eax, 0x4000);                  // !ulock
        code.jnz(slow_path, Near);

        code.lea(rcx, ptr[rdi + 0x27]);          // seqaddr = (mutex + 0x27) & ~7
        code.and_(rcx, -8);
        code.lea(rsi, ptr[rdi + 0x1f]);          // tidaddr = (mutex + 0x1f) & ~7
        code.and_(rsi, -8);

        code.mov(rax, qword[rcx]);               // oldseq = {lgenval, ugenval}
        code.test(al, 0x02);                     // PTH_RWL_EBIT?
        code.jnz(slow_path, Near);
        code.mov(rdx, rax);
        code.or_(rdx, 0x02);
        code.lock();
        code.cmpxchg(qword[rcx], rdx);
        code.jne(slow_path, Near);               // contention -> delegate untouched to Darling

        code.mov(qword[rsi], r9);                // *tidaddr = selfid
        code.xor_(eax, eax);
        StoreGuestX(0, rax);
        emit_ret();

        code.L(slow_path);
        emit_fallback(entry_pc + 4);             // 3-word stub: [nop, svc #slow, ret]
    } else if (match.kind == InlineArcKind::PthreadMutexUnlock) {
        perf_name = "a64_inline_pthread_mutex_unlock";
        Xbyak::Label slow_path;
        // Bit-exact Darling PTHREAD_MUTEX_NORMAL FIRSTFIT uncontended release (Inv 141).
        LoadGuestX(rdi, 0);
        code.mov(rbx, kTbi);
        code.and_(rdi, rbx);
        code.test(rdi, rdi);
        code.jz(slow_path, Near);

        code.cmp(qword[rdi], 0x4d55545a);        // _PTHREAD_MUTEX_SIG_fast ('MUTZ')
        code.jne(slow_path, Near);
        code.mov(eax, dword[rdi + 0x0c]);
        code.mov(ecx, eax);
        code.and_(ecx, 0x1c0);
        code.cmp(ecx, 0x80);                     // strictly FIRSTFIT (2)
        code.jne(slow_path, Near);
        code.test(eax, 0x4000);                  // !ulock
        code.jnz(slow_path, Near);

        code.lea(rcx, ptr[rdi + 0x27]);          // seqaddr
        code.and_(rcx, -8);
        code.lea(rsi, ptr[rdi + 0x1f]);          // tidaddr
        code.and_(rsi, -8);

        code.mov(rax, qword[rcx]);               // oldseq
        code.test(al, 0x02);                     // must hold PTH_RWL_EBIT
        code.jz(slow_path, Near);
        code.mov(r8, rax);
        code.shr(r8, 32);                        // ugenval
        code.xor_(r8.cvt32(), eax);              // lgenval ^ ugenval
        code.test(r8.cvt32(), 0xffffff00u);      // diff_genseq != 0 (waiters)?
        code.jnz(slow_path, Near);

        code.mov(qword[rsi], 0);                 // clear owner while still holding E-bit
        code.mov(rdx, rax);
        code.and_(rdx, -3);                      // clear PTH_RWL_EBIT (~2)
        code.lock();
        code.cmpxchg(qword[rcx], rdx);
        code.jne(slow_path, Near);               // waiter arrived -> still holds E-bit, Darling wakes it

        code.xor_(eax, eax);
        StoreGuestX(0, rax);
        emit_ret();

        code.L(slow_path);
        emit_fallback(entry_pc + 4);             // 3-word stub: [nop, svc #slow, ret]
    } else if (match.kind == InlineArcKind::Hook) {
        using HK = A64::UserConfig::InlineHookKind;
        constexpr u64 kGheapLo = 0x300000000ull;
        constexpr u64 kGheapNumChunks = 0xCC00ull;
        constexpr u64 kGheapFreeMagic = 0x5f2c8e1d0a7b4f63ull;
        constexpr u32 kGheapMaxSmall = 32768u;
        constexpr u32 kGheapFastFreeMaxZero = 1024u;
        constexpr int kHeapTsdOff = 767 * 8;     // kHeapTsdSlot = 767 (+6136)
        constexpr int kMachSelfTsdOff = 3 * 8;   // TSD[3] (+24): mach_thread_self (bit 0 == 1)

        // Helper: check rdi (zone) == *tc->default_zone || (zone != 0 && zone->malloc == default_zone->malloc)
        // Clobbers r10, r11; preserves r8 (tc), rdi (zone).
        auto emit_check_zone = [&](Xbyak::Label& slow_path, bool allow_null) {
            Xbyak::Label zone_ok;
            code.mov(r10, qword[r8 + 512]);      // &g_default_zone
            code.mov(r10, qword[r10]);           // default_zone
            code.cmp(rdi, r10);
            code.je(zone_ok, Near);
            code.test(rdi, rdi);
            if (allow_null) {
                code.jz(zone_ok, Near);
            } else {
                code.jz(slow_path, Near);
            }
            code.mov(r11, qword[rdi + 24]);      // zone->malloc (Z_MALLOC = 3)
            code.cmp(r11, qword[r10 + 24]);      // default_zone->malloc
            code.jne(slow_path, Near);
            code.L(zone_ok);
        };

        // Helper: pop a zeroed small block of size `rcx` from `r8` (Cache*). Clobbers rax, rdx, rsi, rcx.
        auto emit_gheap_pop = [&](Xbyak::Label& slow_path) {
            code.cmp(rcx, kGheapMaxSmall);
            code.ja(slow_path, Near);
            code.lea(rax, ptr[rcx + 15]);
            code.shr(rax, 4);                    // q = (size + 15) >> 4
            code.mov(rdx, qword[r8 + 480]);      // g_class_of
            code.movzx(edx, code.byte[rdx + rax]); // c = class_of[q]
            code.mov(rax, qword[r8 + rdx * 8]);  // b = tc->head[c]
            code.test(rax, rax);
            code.jz(slow_path, Near);
            code.mov(rsi, qword[rax]);           // b->next
            code.mov(qword[r8 + rdx * 8], rsi);  // tc->head[c] = b->next
            code.dec(dword[r8 + 320 + rdx * 4]); // tc->count[c]--
            code.xor_(ecx, ecx);
            code.mov(qword[rax], rcx);           // clear FreeBlock.next
            code.mov(qword[rax + 8], rcx);       // clear FreeBlock.magic
            StoreGuestX(0, rax);
            emit_ret();
        };

        // Helper: push small block `rdi` (already TBI-masked, non-null) to `r8` (Cache*) with rep stosq zeroing.
        auto emit_gheap_free = [&](Xbyak::Label& slow_path) {
            code.mov(rax, kGheapLo);
            code.mov(rcx, rdi);
            code.sub(rcx, rax);
            code.jb(slow_path, Near);            // p < kLo
            code.shr(rcx, 20);                   // chunk index
            code.cmp(rcx, kGheapNumChunks);
            code.jae(slow_path, Near);           // p >= kHi
            code.mov(rdx, qword[r8 + 488]);      // g_chunk_class
            code.movzx(edx, code.byte[rdx + rcx]);
            code.test(edx, edx);
            code.jz(slow_path, Near);            // not a small chunk
            code.dec(edx);                       // c = class
            code.mov(r9, kGheapFreeMagic);
            code.cmp(qword[rdi + 8], r9);
            code.je(slow_path, Near);            // double-free -> native diagnostic
            code.mov(rax, qword[r8 + 504]);      // g_limit
            code.mov(esi, dword[r8 + 320 + rdx * 4]); // tc->count[c]
            code.cmp(esi, dword[rax + rdx * 4]);
            code.jae(slow_path, Near);           // cache full -> native flush
            code.mov(rax, qword[r8 + 496]);      // g_class_size
            code.mov(ecx, dword[rax + rdx * 4]); // sz = class_size[c]
            code.cmp(ecx, kGheapFastFreeMaxZero);
            code.ja(slow_path, Near);            // keep MADV_DONTNEED path for large classes
            code.mov(r10, rdi);                  // preserve p
            code.shr(ecx, 3);                    // qwords = sz / 8
            code.xor_(eax, eax);
            code.rep();
            code.stosq();
            code.mov(qword[r10 + 8], r9);        // b->magic = kFreeMagic
            code.mov(rax, qword[r8 + rdx * 8]);  // old head
            code.mov(qword[r10], rax);           // b->next = old head
            code.mov(qword[r8 + rdx * 8], r10);  // tc->head[c] = b
            code.inc(esi);
            code.mov(dword[r8 + 320 + rdx * 4], esi);
            emit_ret();
        };

        switch (match.hook_kind) {
        case HK::Malloc:
        case HK::ZoneMalloc:
        case HK::ZoneMallocOpt: {
            perf_name = (match.hook_kind == HK::Malloc) ? "a64_inline_gheap_malloc"
                      : (match.hook_kind == HK::ZoneMalloc) ? "a64_inline_gheap_zone_malloc"
                      : "a64_inline_gheap_zone_malloc_opt";
            Xbyak::Label slow_path;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            if (match.hook_kind == HK::Malloc) {
                LoadGuestX(rcx, 0);
            } else if (match.hook_kind == HK::ZoneMalloc) {
                LoadGuestX(rdi, 0);
                code.mov(rbx, kTbi);
                code.and_(rdi, rbx);
                emit_check_zone(slow_path, false);
                LoadGuestX(rcx, 1);
            } else {
                LoadGuestX(rax, 1);              // align
                code.cmp(rax, 16);
                code.ja(slow_path, Near);
                LoadGuestX(rdi, 0);              // zone
                code.mov(rbx, kTbi);
                code.and_(rdi, rbx);
                emit_check_zone(slow_path, true);
                LoadGuestX(rcx, 2);              // size
            }
            emit_gheap_pop(slow_path);
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::Calloc:
        case HK::ZoneCalloc: {
            perf_name = (match.hook_kind == HK::Calloc) ? "a64_inline_gheap_calloc" : "a64_inline_gheap_zone_calloc";
            Xbyak::Label slow_path;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            if (match.hook_kind == HK::ZoneCalloc) {
                LoadGuestX(rdi, 0);
                code.mov(rbx, kTbi);
                code.and_(rdi, rbx);
                emit_check_zone(slow_path, false);
                LoadGuestX(rax, 1);              // n
                LoadGuestX(rcx, 2);              // s
            } else {
                LoadGuestX(rax, 0);              // n
                LoadGuestX(rcx, 1);              // s
            }
            code.mul(rcx);                       // rdx:rax = n * s
            code.jo(slow_path, Near);
            code.mov(rcx, rax);
            emit_gheap_pop(slow_path);
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::Free:
        case HK::ZoneFree: {
            perf_name = (match.hook_kind == HK::Free) ? "a64_inline_gheap_free" : "a64_inline_gheap_zone_free";
            Xbyak::Label fast_ret, slow_path;
            if (match.hook_kind == HK::Free) {
                LoadGuestX(rdi, 0);
                code.mov(rbx, kTbi);
                code.and_(rdi, rbx);
                code.test(rdi, rdi);
                code.jz(fast_ret, Near);
                emit_load_tsd(r8);
                code.test(r8, r8);
                code.jz(slow_path, Near);
                code.mov(r8, qword[r8 + kHeapTsdOff]);
                code.test(r8, r8);
                code.jz(slow_path, Near);
            } else {
                emit_load_tsd(r8);
                code.test(r8, r8);
                code.jz(slow_path, Near);
                code.mov(r8, qword[r8 + kHeapTsdOff]);
                code.test(r8, r8);
                code.jz(slow_path, Near);
                LoadGuestX(rdi, 0);              // zone
                code.mov(rbx, kTbi);
                code.and_(rdi, rbx);
                emit_check_zone(slow_path, false);
                LoadGuestX(rdi, 1);              // p
                code.and_(rdi, rbx);
                code.test(rdi, rdi);
                code.jz(fast_ret, Near);
            }
            emit_gheap_free(slow_path);
            code.L(fast_ret);
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::Realloc:
        case HK::ZoneRealloc: {
            perf_name = (match.hook_kind == HK::Realloc) ? "a64_inline_gheap_realloc" : "a64_inline_gheap_zone_realloc";
            Xbyak::Label slow_path, grow_path, null_alloc;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(rbx, kTbi);
            if (match.hook_kind == HK::ZoneRealloc) {
                LoadGuestX(rdi, 0);              // zone
                code.and_(rdi, rbx);
                emit_check_zone(slow_path, false);
                LoadGuestX(rdi, 1);              // p
                code.and_(rdi, rbx);
                LoadGuestX(rcx, 2);              // size
            } else {
                LoadGuestX(rdi, 0);              // p
                code.and_(rdi, rbx);
                LoadGuestX(rcx, 1);              // size
            }
            code.test(rdi, rdi);
            code.jz(null_alloc, Near);           // realloc(NULL, size) -> malloc(size)
            code.mov(rax, kGheapLo);
            code.mov(rsi, rdi);
            code.sub(rsi, rax);
            code.jb(slow_path, Near);
            code.shr(rsi, 20);
            code.cmp(rsi, kGheapNumChunks);
            code.jae(slow_path, Near);
            code.mov(rdx, qword[r8 + 488]);      // g_chunk_class
            code.movzx(edx, code.byte[rdx + rsi]);
            code.test(edx, edx);
            code.jz(slow_path, Near);
            code.dec(edx);
            code.mov(rax, qword[r8 + 496]);      // g_class_size
            code.mov(eax, dword[rax + rdx * 4]); // old = class_size[c] (zero-extended)
            code.cmp(rax, rcx);
            code.jb(grow_path, Near);            // old < size -> inline small-class grow path
            code.lea(rdx, ptr[rcx + 4096]);      // size + 4096
            code.shr(rax, 1);                    // old / 2
            code.cmp(rdx, rax);
            code.jbe(slow_path, Near);           // size + 4096 <= old / 2 -> shrink natively
            if (match.hook_kind == HK::ZoneRealloc) {
                LoadGuestX(rax, 1);              // preserve original pointer (including TBI)
                StoreGuestX(0, rax);
            }
            emit_ret();
            // Inv 148 Rank 2: inline small-class grow path (old < size <= kGheapMaxSmall, old <= kGheapFastFreeMaxZero).
            // Fails closed to slow_path BEFORE mutating TSD if target freelist is empty or old freelist is full.
            code.L(grow_path);
            code.cmp(rcx, kGheapMaxSmall);
            code.ja(slow_path, Near);
            code.cmp(eax, kGheapFastFreeMaxZero);
            code.ja(slow_path, Near);
            code.mov(r9, kGheapFreeMagic);
            code.cmp(qword[rdi + 8], r9);
            code.je(slow_path, Near);            // double-free -> native diagnostic
            code.mov(r10, qword[r8 + 504]);      // g_limit
            code.mov(esi, dword[r8 + 320 + rdx * 4]); // tc->count[old_class]
            code.cmp(esi, dword[r10 + rdx * 4]);
            code.jae(slow_path, Near);           // old class cache full -> native flush
            code.lea(r10, ptr[rcx + 15]);
            code.shr(r10, 4);                    // q = (size + 15) >> 4
            code.mov(r11, qword[r8 + 480]);      // g_class_of
            code.movzx(r11d, code.byte[r11 + r10]); // nc = class_of[q]
            code.mov(r10, qword[r8 + r11 * 8]);  // new_ptr = tc->head[nc]
            code.test(r10, r10);
            code.jz(slow_path, Near);            // target class cache empty -> native refill
            code.mov(rbx, qword[r10]);           // new_ptr->next
            code.mov(qword[r8 + r11 * 8], rbx);  // tc->head[nc] = new_ptr->next
            code.dec(dword[r8 + 320 + r11 * 4]); // tc->count[nc]--
            code.xor_(ebx, ebx);
            code.mov(qword[r10], rbx);           // clear FreeBlock.next
            code.mov(qword[r10 + 8], rbx);       // clear FreeBlock.magic
            code.mov(r11, rdi);                  // r11 = old_ptr
            code.mov(rbx, r10);                  // rbx = new_ptr
            code.mov(r9d, eax);                  // r9d = old_size
            code.mov(rsi, rdi);                  // src = old_ptr
            code.mov(rdi, r10);                  // dst = new_ptr
            code.mov(ecx, r9d);                  // count = old_size bytes
            code.rep();
            code.movsb();
            code.mov(rdi, r11);                  // dst = old_ptr
            code.mov(ecx, r9d);
            code.shr(ecx, 3);                    // qwords = old_size / 8
            code.xor_(eax, eax);
            code.rep();
            code.stosq();
            code.mov(r9, kGheapFreeMagic);
            code.mov(qword[r11 + 8], r9);        // old->magic = kFreeMagic
            code.mov(rax, qword[r8 + rdx * 8]);  // old head
            code.mov(qword[r11], rax);           // old->next = old head
            code.mov(qword[r8 + rdx * 8], r11);  // tc->head[old_class] = old
            code.inc(dword[r8 + 320 + rdx * 4]); // tc->count[old_class]++
            StoreGuestX(0, rbx);                 // return new_ptr
            emit_ret();
            code.L(null_alloc);
            emit_gheap_pop(slow_path);
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::AlignedAlloc:
        case HK::ZoneMemalign: {
            perf_name = (match.hook_kind == HK::AlignedAlloc) ? "a64_inline_gheap_aligned_alloc" : "a64_inline_gheap_zone_memalign";
            Xbyak::Label slow_path, do_pop;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            if (match.hook_kind == HK::ZoneMemalign) {
                LoadGuestX(rdi, 0);              // zone
                code.mov(rbx, kTbi);
                code.and_(rdi, rbx);
                emit_check_zone(slow_path, false);
                LoadGuestX(rax, 1);              // align
                LoadGuestX(rcx, 2);              // size
            } else {
                LoadGuestX(rax, 0);              // align
                LoadGuestX(rcx, 1);              // size
            }
            code.cmp(rax, 16);
            code.jbe(do_pop, Near);              // align <= 16: gheap slabs are 16B-aligned
            code.cmp(rax, 4096);
            code.ja(slow_path, Near);            // align > 4096 -> native gh_memalign
            code.lea(rdx, ptr[rax - 1]);
            code.test(rax, rdx);
            code.jnz(slow_path, Near);           // non-power-of-two -> native
            code.cmp(rcx, rax);
            code.ja(slow_path, Near);            // size > align -> native next-pow2 class
            code.mov(rcx, rax);                  // power-of-two class of size `align` is `align`-aligned
            code.L(do_pop);
            emit_gheap_pop(slow_path);
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::PosixMemalign: {
            perf_name = "a64_inline_gheap_posix_memalign";
            Xbyak::Label slow_path, do_pop;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            LoadGuestX(r9, 0);                   // void **memptr
            code.mov(rbx, kTbi);
            code.and_(r9, rbx);
            code.test(r9, r9);
            code.jz(slow_path, Near);            // NULL memptr -> native
            LoadGuestX(rax, 1);                  // align
            code.cmp(rax, 8);
            code.jb(slow_path, Near);            // align < 8 -> EINVAL natively
            code.lea(rdx, ptr[rax - 1]);
            code.test(rax, rdx);
            code.jnz(slow_path, Near);           // non-power-of-two -> EINVAL natively
            LoadGuestX(rcx, 2);                  // size
            code.cmp(rax, 16);
            code.jbe(do_pop, Near);              // align in {8, 16}
            code.cmp(rax, 4096);
            code.ja(slow_path, Near);
            code.cmp(rcx, rax);
            code.ja(slow_path, Near);
            code.mov(rcx, rax);
            code.L(do_pop);
            code.cmp(rcx, kGheapMaxSmall);
            code.ja(slow_path, Near);
            code.lea(rax, ptr[rcx + 15]);
            code.shr(rax, 4);
            code.mov(rdx, qword[r8 + 480]);      // g_class_of
            code.movzx(edx, code.byte[rdx + rax]);
            code.mov(rax, qword[r8 + rdx * 8]);  // b = tc->head[c]
            code.test(rax, rax);
            code.jz(slow_path, Near);
            code.mov(rsi, qword[rax]);           // b->next
            code.mov(qword[r8 + rdx * 8], rsi);  // tc->head[c] = b->next
            code.dec(dword[r8 + 320 + rdx * 4]); // tc->count[c]--
            code.xor_(ecx, ecx);
            code.mov(qword[rax], rcx);           // clear FreeBlock.next
            code.mov(qword[rax + 8], rcx);       // clear FreeBlock.magic
            code.mov(qword[r9], rax);            // *memptr = b
            StoreGuestX(0, rcx);                 // return 0 (success)
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::DefaultZone: {
            perf_name = "a64_inline_gheap_default_zone";
            Xbyak::Label slow_path;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(rax, qword[r8 + 512]);
            code.mov(rax, qword[rax]);
            StoreGuestX(0, rax);
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::GoodSize: {
            perf_name = "a64_inline_gheap_good_size";
            Xbyak::Label slow_path;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            LoadGuestX(rcx, 0);
            code.cmp(rcx, kGheapMaxSmall);
            code.ja(slow_path, Near);
            code.lea(rax, ptr[rcx + 15]);
            code.shr(rax, 4);
            code.mov(rdx, qword[r8 + 480]);
            code.movzx(edx, code.byte[rdx + rax]);
            code.mov(rax, qword[r8 + 496]);
            code.mov(eax, dword[rax + rdx * 4]);
            StoreGuestX(0, rax);
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::MallocSize:
        case HK::ZoneFromPtr: {
            perf_name = (match.hook_kind == HK::MallocSize) ? "a64_inline_gheap_malloc_size" : "a64_inline_gheap_zone_from_ptr";
            Xbyak::Label slow_path;
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r8, qword[r8 + kHeapTsdOff]);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            LoadGuestX(rdi, 0);
            code.mov(rbx, kTbi);
            code.and_(rdi, rbx);
            code.mov(rax, kGheapLo);
            code.mov(rcx, rdi);
            code.sub(rcx, rax);
            code.jb(slow_path, Near);
            code.shr(rcx, 20);
            code.cmp(rcx, kGheapNumChunks);
            code.jae(slow_path, Near);
            code.mov(rdx, qword[r8 + 488]);
            code.movzx(edx, code.byte[rdx + rcx]);
            code.test(edx, edx);
            code.jz(slow_path, Near);
            if (match.hook_kind == HK::MallocSize) {
                code.dec(edx);
                code.mov(rax, qword[r8 + 496]);
                code.mov(eax, dword[rax + rdx * 4]);
            } else {
                code.mov(rax, qword[r8 + 512]);
                code.mov(rax, qword[rax]);
            }
            StoreGuestX(0, rax);
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::UnfairLock:
        case HK::UnfairTrylock:
        case HK::UnfairUnlock:
        case HK::UnfairAssertOwner:
        case HK::RecLock:
        case HK::RecTrylock:
        case HK::RecUnlock:
        case HK::RecTryUnlock4Objc: {
            Xbyak::Label slow_path;
            LoadGuestX(rdi, 0);
            code.mov(rbx, kTbi);
            code.and_(rdi, rbx);
            code.test(rdi, rdi);
            code.jz(slow_path, Near);
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(ecx, dword[r8 + kMachSelfTsdOff]); // self = TSD[3] (bit 0 == 1)
            code.test(ecx, ecx);
            code.jz(slow_path, Near);

            if (match.hook_kind == HK::UnfairLock) {
                perf_name = "a64_inline_os_unfair_lock";
                code.xor_(eax, eax);
                code.lock();
                code.cmpxchg(dword[rdi], ecx);
                code.jne(slow_path, Near);
                emit_ret();
            } else if (match.hook_kind == HK::UnfairTrylock) {
                perf_name = "a64_inline_os_unfair_trylock";
                code.xor_(eax, eax);
                code.lock();
                code.cmpxchg(dword[rdi], ecx);
                code.sete(al);
                code.movzx(eax, al);
                StoreGuestX(0, rax);
                emit_ret();
            } else if (match.hook_kind == HK::UnfairUnlock) {
                perf_name = "a64_inline_os_unfair_unlock";
                code.mov(eax, ecx);              // expected = self (owned && no waiters)
                code.xor_(edx, edx);
                code.lock();
                code.cmpxchg(dword[rdi], edx);
                code.jne(slow_path, Near);       // waiters or unowned -> untouched slow_path
                emit_ret();
            } else if (match.hook_kind == HK::UnfairAssertOwner) {
                perf_name = "a64_inline_os_unfair_assert_owner";
                code.mov(eax, dword[rdi]);
                code.or_(eax, 1);
                code.cmp(eax, ecx);
                code.jne(slow_path, Near);
                emit_ret();
            } else if (match.hook_kind == HK::RecLock) {
                perf_name = "a64_inline_os_unfair_rec_lock";
                Xbyak::Label fast_ret;
                code.xor_(eax, eax);
                code.lock();
                code.cmpxchg(dword[rdi], ecx);
                code.je(fast_ret, Near);
                code.or_(eax, 1);
                code.cmp(eax, ecx);
                code.jne(slow_path, Near);
                code.inc(dword[rdi + 4]);
                code.L(fast_ret);
                emit_ret();
            } else if (match.hook_kind == HK::RecTrylock) {
                perf_name = "a64_inline_os_unfair_rec_trylock";
                Xbyak::Label ret_one, ret_zero;
                code.xor_(eax, eax);
                code.lock();
                code.cmpxchg(dword[rdi], ecx);
                code.je(ret_one, Near);
                code.or_(eax, 1);
                code.cmp(eax, ecx);
                code.jne(ret_zero, Near);
                code.inc(dword[rdi + 4]);
                code.L(ret_one);
                code.mov(eax, 1);
                StoreGuestX(0, rax);
                emit_ret();
                code.L(ret_zero);
                code.xor_(eax, eax);
                StoreGuestX(0, rax);
                emit_ret();
            } else {
                const bool is_try_objc = (match.hook_kind == HK::RecTryUnlock4Objc);
                perf_name = is_try_objc ? "a64_inline_os_unfair_rec_tryunlock4objc" : "a64_inline_os_unfair_rec_unlock";
                Xbyak::Label release_outer, done_ret;
                code.mov(edx, dword[rdi + 4]);   // ourl_count
                code.test(edx, edx);
                code.jz(release_outer, Near);
                code.mov(eax, dword[rdi]);
                code.or_(eax, 1);
                code.cmp(eax, ecx);
                code.jne(slow_path, Near);
                code.dec(edx);
                code.mov(dword[rdi + 4], edx);
                code.jmp(done_ret, Near);
                code.L(release_outer);
                code.mov(eax, ecx);
                code.xor_(edx, edx);
                code.lock();
                code.cmpxchg(dword[rdi], edx);
                code.jne(slow_path, Near);
                code.L(done_ret);
                if (is_try_objc) {
                    code.mov(eax, 1);
                    StoreGuestX(0, rax);
                }
                emit_ret();
            }
            code.L(slow_path);
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::ObjcAutorelease:
        case HK::ObjcRootAutorelease: {
            const bool is_root = (match.hook_kind == HK::ObjcRootAutorelease);
            perf_name = is_root ? "a64_inline_objc_root_autorelease" : "a64_inline_objc_autorelease";
            Xbyak::Label tls_clean, check_init, fast_ret, slow_path;
            // 1. Nil / tagged pointer: return x0 untouched BEFORE touching TLS.
            LoadGuestX(rdi, 0);
            code.test(rdi, rdi);
            code.jle(fast_ret, Near);

            // 2. Load raw_isa, cls, cls->bits; require FAST_HAS_DEFAULT_RR & nonpointer isa.
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rax, qword[rsi]);          // raw_isa
            code.mov(rbx, kIsaMask);
            code.mov(rcx, rax);
            code.and_(rcx, rbx);                // cls
            code.test(rcx, rcx);
            code.jz(slow_path, Near);
            code.mov(rdx, qword[rcx + 0x20]);   // cls->bits
            code.test(dl, 4);
            code.jz(slow_path, Near);           // !FAST_HAS_DEFAULT_RR
            code.test(al, 1);
            code.jz(slow_path, Near);           // raw isa -> guest checks hasCustomDeallocInitiation

            // 3. Immortal / constant object: (raw_isa >> 55) == 0 -> return x0 BEFORE touching TLS.
            code.mov(r9, rax);
            code.shr(r9, 55);
            code.test(r9, r9);
            code.jz(fast_ret, Near);

            // 4. Spill any pending TLS ReturnAutoreleaseInfo into hotPage() (matches libobjc order:
            //    after nil/tagged/immortal early returns, before RW_INITIALIZED and new TLS publish).
            //    emit_spill_tls_to_pool preserves r8, rdi, rbx, rcx, rdx.
            emit_load_tsd(r8);
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.mov(r9, qword[r8 + 0x160]);
            code.mov(r10, qword[r8 + 0x168]);
            code.mov(rax, r9);
            code.or_(rax, r10);
            code.jz(tls_clean, Near);
            emit_spill_tls_to_pool(slow_path);
            code.L(tls_clean);

            // 5. Check RW_INITIALIZED (bit 29 on rw->flags or meta->rw->flags; rbx still holds kIsaMask).
            code.mov(r9, rdx);
            code.and_(r9, rbx);
            code.test(r9, r9);
            code.jz(slow_path, Near);
            code.mov(r10.cvt32(), dword[r9]);
            code.test(r10.cvt8(), 1);
            code.jnz(check_init, Near);
            code.mov(r9, qword[rcx]);           // cls->ISA()
            code.and_(r9, rbx);
            code.test(r9, r9);
            code.jz(slow_path, Near);
            code.mov(r9, qword[r9 + 0x20]);     // meta->bits
            code.and_(r9, rbx);
            code.test(r9, r9);
            code.jz(slow_path, Near);
            code.mov(r10.cvt32(), dword[r9]);
            code.L(check_init);
            code.test(r10.cvt32(), 0x20000000u);
            code.jz(slow_path, Near);           // !RW_INITIALIZED

            // 6. Publish TLS deferred autorelease with cameFromRootAutorelease=1 (| 3).
            code.mov(rcx, rdi);
            code.mov(rbx, kTlsObjMask);
            code.and_(rcx, rbx);
            code.or_(rcx, 3);
            LoadGuestX(r10, 30);
            code.mov(qword[r8 + 0x160], rcx);
            code.mov(qword[r8 + 0x168], r10);

            code.L(fast_ret);
            emit_ret();

            code.L(slow_path);
            if (is_root) {
                emit_replay_w0_fallback();
            } else {
                emit_rv_prologue_fallback();
            }
            break;
        }
        case HK::ObjcOptClass: {
            perf_name = "a64_inline_objc_opt_class";
            Xbyak::Label fast_ret, slow_path;
            LoadGuestX(rdi, 0);
            code.test(rdi, rdi);
            code.jz(fast_ret, Near);            // nil -> return 0 (x0 already 0)
            code.js(slow_path, Near);           // tagged pointer -> entry_pc + 4
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rax, qword[rsi]);          // raw_isa
            code.mov(rbx, kIsaMask);
            code.and_(rax, rbx);                // cls
            code.test(rax, rax);
            code.jz(slow_path, Near);
            code.movsx(ecx, code.word[rax + 0x1e]);  // ldrsh w9, [cls, #0x1e]
            code.test(ecx, ecx);
            code.jns(slow_path, Near);          // bit 15 == 0 -> custom +class/-class
            code.test(cl, 4);                   // bit 2 = metaclass/class-object
            code.jnz(fast_ret, Near);           // class object returns self (x0 unchanged)
            StoreGuestX(0, rax);                // instance returns cls
            code.L(fast_ret);
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);       // w[0] was `cbz x0` and x0 != 0 -> zero replay
            break;
        }
        case HK::ObjcOptIsKindOfClass: {
            perf_name = "a64_inline_objc_opt_isKindOfClass";
            Xbyak::Label loop, ret_false, ret_true, slow_path;
            LoadGuestX(rdi, 0);                 // obj
            code.test(rdi, rdi);
            code.jz(ret_false, Near);           // nil -> return 0
            code.js(slow_path, Near);           // tagged pointer -> entry_pc + 4 (`mov x2, x1`)
            LoadGuestX(rdx, 1);                 // target cls (x1)
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rax, qword[rsi]);          // raw_isa
            code.mov(rbx, kIsaMask);
            code.and_(rax, rbx);                // cls
            code.test(rax, rax);
            code.jz(slow_path, Near);
            code.movsx(ecx, code.word[rax + 0x1e]);  // ldrsh w9, [cls, #0x1e]
            code.test(ecx, ecx);
            code.jns(slow_path, Near);          // bit 15 == 0 -> custom -isKindOfClass:
            code.L(loop);
            code.cmp(rax, rdx);
            code.je(ret_true, Near);
            code.mov(rax, qword[rax + 8]);      // cls = cls->superclass
            code.test(rax, rax);
            code.jnz(loop);
            code.L(ret_false);
            code.xor_(eax, eax);
            StoreGuestX(0, rax);
            emit_ret();
            code.L(ret_true);
            code.mov(eax, 1);
            StoreGuestX(0, rax);
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);       // w[0] was `cbz x0` and x0 != 0 -> zero replay
            break;
        }
        case HK::ObjcOptSelf: {
            perf_name = "a64_inline_objc_opt_self";
            Xbyak::Label fast_ret, slow_path;
            LoadGuestX(rdi, 0);
            code.test(rdi, rdi);
            code.jle(fast_ret, Near);               // nil (0) or tagged pointer (<0) -> return x0 unchanged
            code.mov(rsi, rdi);
            code.mov(rbx, kTbi);
            code.and_(rsi, rbx);
            code.mov(rax, qword[rsi]);              // raw_isa
            code.mov(rbx, kIsaMask);
            code.and_(rax, rbx);                    // cls
            code.test(rax, rax);
            code.jz(slow_path, Near);
            code.movsx(ecx, code.word[rax + 0x1e]); // ldrsh w8, [cls, #0x1e]
            code.test(ecx, ecx);
            code.jns(slow_path, Near);              // bit 15 == 0 -> custom -self/+self
            code.L(fast_ret);
            emit_ret();
            code.L(slow_path);
            emit_fallback(match.slow_pc);           // entry_pc + 28 (slow path takes x0 untouched)
            break;
        }
        case HK::PlatformMemset: {
            perf_name = "a64_inline_platform_memset";
            Xbyak::Label done, ms1, ms_rep;
            LoadGuestX(rcx, 2);                     // len (x2)
            code.test(rcx, rcx);
            code.jz(done, Near);
            LoadGuestX(rdi, 0);                     // dst (x0; guest x0 kept untouched as return value)
            code.mov(rbx, kTbi);
            code.and_(rdi, rbx);
            LoadGuestX(rax, 1);                     // fill byte (w1 -> al)
            code.movzx(eax, al);
            code.cmp(rcx, 8);
            code.jb(ms1, Near);
            code.cmp(rcx, 16);
            code.ja(ms_rep, Near);
            code.mov(rdx, u64(0x0101010101010101ull));
            code.imul(rax, rdx);
            code.mov(qword[rdi], rax);
            code.mov(qword[rdi + rcx - 8], rax);
            code.jmp(done, Near);
            code.L(ms_rep);
            code.rep();
            code.stosb();
            code.jmp(done, Near);
            code.L(ms1);
            code.mov(code.byte[rdi], al);
            code.inc(rdi);
            code.dec(rcx);
            code.jnz(ms1);
            code.L(done);
            emit_ret();
            break;
        }
        case HK::PlatformStrlen: {
            perf_name = "a64_inline_platform_strlen";
            Xbyak::Label loop, done;
            LoadGuestX(rdi, 0);                     // s (x0)
            code.mov(rbx, kTbi);
            code.and_(rdi, rbx);                    // TBI-masked start ptr
            code.mov(rsi, rdi);                     // save start ptr
            code.mov(ecx, edi);
            code.and_(ecx, 15);                     // misalign = start & 15 (0..15)
            code.and_(rdi, -16);                    // aligned = start & ~15 (same page, never crosses guard)
            code.pxor(xmm0, xmm0);
            code.movdqa(xmm1, xword[rdi]);
            code.pcmpeqb(xmm1, xmm0);
            code.pmovmskb(eax, xmm1);
            code.shr(eax, cl);                      // discard bytes before start
            code.test(eax, eax);
            code.jnz(done, Near);
            code.L(loop);
            code.add(rdi, 16);
            code.movdqa(xmm1, xword[rdi]);
            code.pcmpeqb(xmm1, xmm0);
            code.pmovmskb(eax, xmm1);
            code.test(eax, eax);
            code.jz(loop);
            code.bsf(eax, eax);
            code.sub(rdi, rsi);
            code.add(rax, rdi);
            StoreGuestX(0, rax);
            emit_ret();
            code.L(done);
            code.bsf(eax, eax);
            StoreGuestX(0, rax);
            emit_ret();
            break;
        }
        case HK::DyldProgSdkAtLeast: {
            perf_name = "a64_inline_dyld_prog_sdk_at_least";
            Xbyak::Label slow_path, check_sdk, map_slow, p8, p9, p12, ret_zero, ret_done;
            code.mov(rsi, qword[r15 + JSO(dyld_main_sdk_ptr)]);
            code.test(rsi, rsi);
            code.jz(slow_path, Near);
            code.mov(rsi, qword[rsi]);              // packed = (u64(sdk) << 32) | base_platform
            code.test(rsi, rsi);
            code.jz(slow_path, Near);               // uninitialized / invalid / zippered -> CallSVC
            LoadGuestX(rax, 0);                     // x0 = (u64(in_version) << 32) | in_platform
            code.mov(ecx, eax);                     // in_platform
            code.shr(rax, 32);                      // in_version in eax
            // 99.9% fast case: iOS(2) or iOSSimulator(7) -> base 2
            code.cmp(ecx, 2);
            code.je(check_sdk, Near);
            code.cmp(ecx, 7);
            code.jne(map_slow, Near);
            code.mov(ecx, 2);
            code.jmp(check_sdk, Near);
            code.L(map_slow);
            code.cmp(ecx, 1);
            code.je(check_sdk, Near);
            code.cmp(ecx, 3);
            code.je(check_sdk, Near);
            code.cmp(ecx, 4);
            code.je(check_sdk, Near);
            code.cmp(ecx, 11);
            code.je(check_sdk, Near);
            code.cmp(ecx, 8);
            code.je(p8, Near);
            code.cmp(ecx, 9);
            code.je(p9, Near);
            code.cmp(ecx, 12);
            code.je(p12, Near);
            code.jmp(slow_path, Near);
            code.L(p8);
            code.mov(ecx, 3);
            code.jmp(check_sdk, Near);
            code.L(p9);
            code.mov(ecx, 4);
            code.jmp(check_sdk, Near);
            code.L(p12);
            code.mov(ecx, 11);

            code.L(check_sdk);
            code.cmp(ecx, esi);                     // in_base == sdk.base_platform?
            code.jne(ret_zero, Near);
            code.shr(rsi, 32);                      // esi = sdk.sdk
            code.cmp(esi, eax);                     // sdk.sdk >= in_version?
            code.setae(al);
            code.movzx(eax, al);
            code.jmp(ret_done, Near);
            code.L(ret_zero);
            code.xor_(eax, eax);
            code.L(ret_done);
            StoreGuestX(0, rax);
            emit_ret();

            code.L(slow_path);
            // Persistable virtual CallSVC(u32(match.slow_pc)), then dispatch to jit_state.pc.
            struct MemberFunctionPointer {
                u64 ptr;
                u64 adj;
            };
            const auto mfp = mcl::bit_cast<MemberFunctionPointer>(&A64::UserCallbacks::CallSVC);
            ASSERT((mfp.ptr & 1) && mfp.adj == 0);
            code.mov(rax, entry_pc + 4);
            code.mov(qword[r15 + JSO(pc)], rax);
            EmitPinnedStore();
            EmitMovAbs64(code.ABI_PARAM1, reinterpret_cast<u64>(conf.callbacks), RelocKind::CallbackThis);
            code.mov(code.ABI_PARAM2.cvt32(), static_cast<u32>(match.slow_pc));
            code.mov(rax, qword[code.ABI_PARAM1]);
            code.call(qword[rax + static_cast<u32>(mfp.ptr - 1)]);
            EmitPinnedLoad();
            code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
            if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
                code.jmp(terminal_handler_fast_dispatch_hint);
            } else {
                code.ReturnFromRunCode();
            }
            break;
        }
        case HK::ObjcLoadWeakRetained: {
            // x86Sim Inv 167: iOS 27.2 _objc_loadWeakRetained nil/tagged fast path.
            // Verified prologue w[0] = `sub sp, sp, #0x60` (0xd10183ff); avoids saving/restoring
            // 12 callee-saved registers when *location is nil (0) or tagged (< 0).
            perf_name = "a64_inline_objc_load_weak_retained";
            Xbyak::Label ret_zero, slow_path;
            LoadGuestX(rdi, 0);
            code.test(rdi, rdi);
            code.jz(ret_zero, Near);
            code.and_(rdi, qword[r15 + JSO(const_tbi_mask)]);
            code.mov(rax, qword[rdi]);  // TSO-atomic 8-byte load of *location
            code.test(rax, rax);
            code.jg(slow_path, Near);   // non-nil, non-tagged object -> guest SideTable path
            StoreGuestX(0, rax);        // nil (0) or tagged pointer (< 0)
            emit_ret();
            code.L(ret_zero);
            code.xor_(eax, eax);
            StoreGuestX(0, rax);
            emit_ret();
            code.L(slow_path);
            if (const auto p = PinnedHost(31)) {
                code.sub(*p, u32(0x60));
            } else {
                code.sub(qword[r15 + JSO(sp)], u32(0x60));
            }
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::ObjcGetAssociatedObject: {
            // x86Sim Inv 167: fail-closed nil-receiver fast path for _objc_getAssociatedObject.
            // Verified prologue w[0] = `sub sp, sp, #0x30` (0xd100c3ff). (Never reads isa.has_assoc
            // lock-free: objc4 sets has_assoc outside AssociationsManagerLock after map insert.)
            perf_name = "a64_inline_objc_get_associated_object";
            Xbyak::Label slow_path;
            LoadGuestX(rdi, 0);
            code.test(rdi, rdi);
            code.jnz(slow_path, Near);
            emit_ret();  // x0 is already 0
            code.L(slow_path);
            if (const auto p = PinnedHost(31)) {
                code.sub(*p, u32(0x30));
            } else {
                code.sub(qword[r15 + JSO(sp)], u32(0x30));
            }
            emit_fallback(match.slow_pc);
            break;
        }
        case HK::ObjcStoreStrong: {
            // x86Sim Inv 173 (H3-1): inline objc_storeStrong(id *location, id obj).
            // 1) prev == obj -> instant return; 2) retain obj inline before touching *location
            // (fallback untouched on slow retain); 3) *location = obj; 4) release prev inline
            // or tail-call verified conf.inline_objc_release(prev).
            perf_name = "a64_inline_objc_store_strong";
            Xbyak::Label retain_retry, store_now, release_retry, fast_ret, tail_release, slow_path;
            LoadGuestX(r8, 0);          // location
            code.test(r8, r8);
            code.jz(slow_path, Near);
            code.and_(r8, qword[r15 + JSO(const_tbi_mask)]);
            code.mov(r9, qword[r8]);    // prev = *location
            LoadGuestX(rdi, 1);         // obj
            code.cmp(r9, rdi);
            code.je(fast_ret, Near);

            // Retain obj (rdi) if non-nil, non-tagged.
            code.test(rdi, rdi);
            code.jle(store_now, Near);
            code.mov(rsi, rdi);
            code.and_(rsi, qword[r15 + JSO(const_tbi_mask)]);
            code.mov(rax, qword[rsi]);  // old_isa
            code.L(retain_retry);
            code.test(al, 1);
            code.jz(slow_path, Near);   // !nonpointer -> fallback before writing *location
            code.mov(rcx, rax);
            code.and_(rcx, qword[r15 + JSO(const_arc_isa_mask)]);
            code.jz(slow_path, Near);
            code.mov(rdx, qword[rcx + 0x20]);
            code.test(dl, 4);
            code.jz(slow_path, Near);   // !FAST_HAS_DEFAULT_RR
            code.mov(rcx, rax);
            code.shr(rcx, 55);
            code.jz(store_now, Near);   // immortal
            code.mov(rdx, rax);
            code.add(rdx, qword[r15 + JSO(const_rc_one)]);
            code.jc(slow_path, Near);   // extra_rc overflow
            code.lock();
            code.cmpxchg(qword[rsi], rdx);
            code.jne(retain_retry);

            // Commit *location = obj.
            code.L(store_now);
            code.mov(qword[r8], rdi);

            // Release prev (r9) inline if nil/tagged/immortal or extra_rc > 2; else tail-call objc_release(prev).
            code.test(r9, r9);
            code.jle(fast_ret, Near);
            code.mov(rsi, r9);
            code.and_(rsi, qword[r15 + JSO(const_tbi_mask)]);
            code.mov(rax, qword[rsi]);
            code.L(release_retry);
            code.test(al, 1);
            code.jz(tail_release, Near);
            code.mov(rcx, rax);
            code.and_(rcx, qword[r15 + JSO(const_arc_isa_mask)]);
            code.jz(tail_release, Near);
            code.mov(rdx, qword[rcx + 0x20]);
            code.test(dl, 4);
            code.jz(tail_release, Near);
            code.mov(rcx, rax);
            code.shr(rcx, 55);
            code.jz(fast_ret, Near);    // immortal
            code.cmp(rcx, 2);
            code.jbe(tail_release, Near);  // sidetable underflow or dealloc
            code.mov(rdx, rax);
            code.sub(rdx, qword[r15 + JSO(const_rc_one)]);
            code.lock();
            code.cmpxchg(qword[rsi], rdx);
            code.jne(release_retry);

            code.L(fast_ret);
            emit_ret();

            code.L(tail_release);
            ASSERT(conf.inline_objc_release != 0);
            StoreGuestX(0, r9);
            emit_fallback(conf.inline_objc_release);

            code.L(slow_path);
            emit_replay_w0_fallback();
            break;
        }
        case HK::CacheGetImp: {
            // x86Sim Inv 173 (H3-1): inline cache_getImp(Class cls, SEL sel).
            perf_name = "a64_inline_cache_get_imp";
            Xbyak::Label probe_loop, wrap_loop, hit_path, ret_zero, slow_path;
            LoadGuestX(rdx, 0);         // cls
            code.test(rdx, rdx);
            code.jz(ret_zero, Near);
            LoadGuestX(rcx, 1);         // sel
            code.test(rcx, rcx);
            code.jz(ret_zero, Near);
            code.and_(rdx, qword[r15 + JSO(const_tbi_mask)]);
            code.mov(r8, qword[rdx + 0x10]);  // cache_word
            code.mov(r9, r8);
            code.and_(r9, qword[r15 + JSO(const_buckets_mask)]);  // buckets
            code.test(r9, r9);
            code.jz(ret_zero, Near);
            code.test(r9.cvt8(), 1);
            code.jnz(slow_path, Near);        // preopt shared-cache table -> fail-closed
            code.shr(r8, 48);                 // mask in r8d
            code.mov(r10.cvt32(), ecx);
            code.and_(r10.cvt32(), r8.cvt32());
            code.shl(r10, 4);
            code.add(r10, r9);                // cur
            code.mov(r11, r10);               // first

            code.L(probe_loop);
            code.mov(rbx, qword[r10 + 8]);    // bsel
            code.mov(rax, qword[r10]);        // stored_imp
            code.sub(r10, 16);
            code.cmp(rbx, rcx);
            code.je(hit_path, Near);
            code.test(rbx, rbx);
            code.jz(ret_zero, Near);
            code.cmp(r10, r9);
            code.jae(probe_loop);

            code.mov(r10, r8);
            code.shl(r10, 4);
            code.add(r10, r9);
            code.L(wrap_loop);
            code.mov(rbx, qword[r10 + 8]);
            code.mov(rax, qword[r10]);
            code.sub(r10, 16);
            code.cmp(rbx, rcx);
            code.je(hit_path, Near);
            code.test(rbx, rbx);
            code.jz(ret_zero, Near);
            code.cmp(r10, r11);
            code.ja(wrap_loop);

            code.L(ret_zero);
            code.xor_(eax, eax);
            StoreGuestX(0, rax);
            emit_ret();

            code.L(hit_path);
            code.xor_(rax, rdx);              // imp = stored_imp ^ cls
            StoreGuestX(0, rax);
            emit_ret();

            code.L(slow_path);
            emit_replay_w0_fallback();
            break;
        }
        case HK::ObjcOptRespondsToSelector: {
            // x86Sim Inv 173 (H3-1): fail-closed fast path for objc_opt_respondsToSelector(id obj, SEL sel).
            // nil -> 0; non-tagged + FAST_HAS_DEFAULT_CORE + dynamic cache hit (imp != _objc_msgForward_impcache) -> 1;
            // all misses / tagged / custom-core / preopt / forwarding cache hits fall back to guest untouched.
            perf_name = "a64_inline_objc_opt_responds_to_selector";
            Xbyak::Label probe_loop, wrap_loop, hit_path, ret_zero, slow_path;
            LoadGuestX(rdi, 0);         // obj
            code.test(rdi, rdi);
            code.jz(ret_zero, Near);    // nil -> NO (0)
            code.js(slow_path, Near);   // tagged -> guest
            LoadGuestX(rcx, 1);         // sel
            code.test(rcx, rcx);
            code.jz(slow_path, Near);
            code.mov(rsi, rdi);
            code.and_(rsi, qword[r15 + JSO(const_tbi_mask)]);
            code.mov(rdx, qword[rsi]);  // raw_isa
            code.and_(rdx, qword[r15 + JSO(const_msgsend_isa_mask)]);  // cls
            code.test(rdx, rdx);
            code.jz(slow_path, Near);
            code.movsx(eax, code.word[rdx + 0x1e]);
            code.test(eax, eax);
            code.jns(slow_path, Near);  // !FAST_HAS_DEFAULT_CORE -> guest
            code.mov(r8, qword[rdx + 0x10]);
            code.mov(r9, r8);
            code.and_(r9, qword[r15 + JSO(const_buckets_mask)]);
            code.test(r9, r9);
            code.jz(slow_path, Near);
            code.test(r9.cvt8(), 1);
            code.jnz(slow_path, Near);
            code.shr(r8, 48);
            code.mov(r10.cvt32(), ecx);
            code.and_(r10.cvt32(), r8.cvt32());
            code.shl(r10, 4);
            code.add(r10, r9);
            code.mov(r11, r10);

            code.L(probe_loop);
            code.mov(rbx, qword[r10 + 8]);
            code.mov(rax, qword[r10]);
            code.sub(r10, 16);
            code.cmp(rbx, rcx);
            code.je(hit_path, Near);
            code.test(rbx, rbx);
            code.jz(slow_path, Near);
            code.cmp(r10, r9);
            code.jae(probe_loop);

            code.mov(r10, r8);
            code.shl(r10, 4);
            code.add(r10, r9);
            code.L(wrap_loop);
            code.mov(rbx, qword[r10 + 8]);
            code.mov(rax, qword[r10]);
            code.sub(r10, 16);
            code.cmp(rbx, rcx);
            code.je(hit_path, Near);
            code.test(rbx, rbx);
            code.jz(slow_path, Near);
            code.cmp(r10, r11);
            code.ja(wrap_loop);
            code.jmp(slow_path, Near);

            code.L(hit_path);
            ASSERT(conf.inline_objc_msg_forward_impcache != 0);
            code.xor_(rax, rdx);        // imp = stored_imp ^ cls
            code.mov(r11, conf.inline_objc_msg_forward_impcache);
            code.cmp(rax, r11);
            code.je(slow_path, Near);   // cached forwarding trampoline -> guest decides
            code.mov(eax, 1);
            StoreGuestX(0, rax);
            emit_ret();

            code.L(ret_zero);
            code.xor_(eax, eax);
            StoreGuestX(0, rax);
            emit_ret();

            code.L(slow_path);
            emit_replay_w0_fallback();
            break;
        }
        case HK::None:
            emit_fallback(match.slow_pc);
            break;
        }
    }

    code.int3();

    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);
    // Cover only entry_pc..entry_pc+3 so fallback blocks at entry_pc+4 and entry_pc+8 do not collide.
    const auto range = boost::icl::discrete_interval<u64>::closed(entry_pc, entry_pc + 3);
    block_ranges.AddRange(range, descriptor);
    PerfMapRegister(entrypoint, code.getCurr(), perf_name);
    auto bd = RegisterBlock(descriptor, entrypoint, size);
    block_descriptors.find(descriptor).value().persistable = 1;
    return bd;
}

namespace {

// A64JC04: reloc table + fastmem sites with callback rebound by fallback key (not absolute prelude addr).
// A64JC05: also persist the x86 constant pool (RIP targets from movi/FP immediates).
// A64JC06: block link sites (target, site offset, kind) so loaded blocks are linked, not dispatched (Speed 5).
constexpr char kPersistMagic[8] = {'A', '6', '4', 'J', 'C', '0', '6', '\0'};
// x86Sim Speed 18: one chunk (library / executable) of a chunked AOT image, see SaveChunk / AssembleChunks.
constexpr char kChunkMagic[8] = {'A', '6', '4', 'C', 'K', '0', '1', '\0'};
constexpr u64 kWholeSlab = ~0ull;

struct PersistHeader {
    char magic[8];
    u8 uuid[16];
    u64 build_id;
    u64 code_size;
    u64 n_blocks;
    u64 prelude_size;  // GetCodeBegin() - allocation base; must match on load
    u64 n_relocs;
    u64 n_fastmem;
    u64 old_bases[static_cast<size_t>(A64EmitX64::RelocKind::Count)];
    u64 const_pool_used;  // bytes of ConstantPool to restore after the code slab
    u64 n_links;          // LinkPersist records after the fastmem records
};

struct LinkPersist {
    u64 target;  // LocationDescriptor of the linked-to block
    u32 site_off;
    u8 kind;     // PatchInformation::Kind (JG/JZ/JMP, and MOV_RCX since Speed 25)
    u8 pad[3]{};
};

// fault/resume are code_begin-relative; callback is rebound on load via the live fallback table
// (prelude layout can differ across ASLR near/far call choices even when prelude_size matches).
struct FastmemPersist {
    s64 fault_off;
    s64 resume_off;
    u8 kind;       // 0=read 1=write 2=exclusive_write
    u8 ordered;    // 0/1
    u16 bitsize;   // 8/16/32/64/128
    u8 vaddr_idx;
    u8 value_idx;
    u8 pad[2]{};
};

}  // namespace

void A64EmitX64::EmitMovAbs64(const Xbyak::Reg64& reg, u64 value, RelocKind kind) {
    const u8* begin = static_cast<const u8*>(code.GetCodeBegin());
    const u8* at = code.getCurr<const u8*>();
    // mov r64, imm64 is 10 bytes: REX.W + B8+r + imm64. Imm starts at +2.
    // Skip recording while patching an existing site (Unpatch/Patch); the original emit already has an entry.
    if (!patching && begin && at >= begin) {
        const u32 imm_off = static_cast<u32>(at - begin) + 2;
        reloc_entries.push_back({imm_off, kind});
    }
    code.mov(reg, value);
}

void A64EmitX64::EmitLoadInvalidateGen(const Xbyak::Reg64& dst) {
    if (conf.external_invalidate_gen && dst.getIdx() < 8) {
        const s64 rel = static_cast<s64>(reinterpret_cast<u64>(conf.external_invalidate_gen)) -
                        static_cast<s64>(reinterpret_cast<u64>(code.getCurr()) + 7);
        if (rel >= std::numeric_limits<s32>::min() && rel <= std::numeric_limits<s32>::max()) {
            // 7-byte RIP-relative load: mov r64, qword [rip + disp32]
            code.db(0x48);
            code.db(0x8B);
            code.db(static_cast<u8>((dst.getIdx() << 3) | 0x05));
            code.dd(static_cast<u32>(static_cast<s32>(rel)));
            return;
        }
    }
    code.mov(dst, qword[r15 + JSO(invalidate_gen_ptr)]);
    code.mov(dst, qword[dst]);
}

void A64EmitX64::EmitLoadFastDispatchTable(const Xbyak::Reg64& dst) {
    if (conf.external_fast_dispatch_table_ptr && dst.getIdx() < 8) {
        const s64 rel = static_cast<s64>(reinterpret_cast<u64>(conf.external_fast_dispatch_table_ptr)) -
                        static_cast<s64>(reinterpret_cast<u64>(code.getCurr()) + 7);
        if (rel >= std::numeric_limits<s32>::min() && rel <= std::numeric_limits<s32>::max()) {
            // 7-byte RIP-relative load: mov r64, qword [rip + disp32]
            code.db(0x48);
            code.db(0x8B);
            code.db(static_cast<u8>((dst.getIdx() << 3) | 0x05));
            code.dd(static_cast<u32>(static_cast<s32>(rel)));
            return;
        }
    }
    EmitMovAbs64(dst, reinterpret_cast<u64>(fast_dispatch_table.data()), RelocKind::FastDispatchTable);
}

std::vector<u64> A64EmitX64::DynamicDescriptors(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    std::vector<u64> v;
    for (const auto& [loc, bd] : block_descriptors) {  // static (image) blocks never go in here
        const u64 pc = A64::LocationDescriptor{loc}.PC();
        if (bd.persistable && pc >= lo && pc < hi) v.push_back(loc.Value());
    }
    return v;
}

std::vector<u64> A64EmitX64::UsedImageDescriptors(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    std::vector<u64> v;
    for (size_t w = 0; static_image.active && w < static_image.live.size(); w++) {
        for (u64 bits = static_image.live[w]; bits; bits &= bits - 1) {
            const size_t i = w * 64 + static_cast<size_t>(__builtin_ctzll(bits));
            if (i >= static_image.n_blocks || static_image.Dead(i)) continue;
            const u64 d = static_image.blocks[i].desc;
            const u64 pc = StaticImage::Pc(d);
            if (pc >= lo && pc < hi) v.push_back(d);
        }
    }
    return v;
}

size_t A64EmitX64::SavePersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                                       u64 cache_lo, u64 cache_hi) {
    return SaveChunk(path, cache_uuid, build_id, cache_lo, cache_hi, kWholeSlab);
}

// x86Sim Speed 18: code_off == kWholeSlab saves the whole slab (A64JC06); otherwise only blocks from code_off on, as
// an A64CK01 chunk (header, then u64 code_off, then the same sections; the code section holds [code_off, code_size)).
size_t A64EmitX64::SaveChunk(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                             u64 cache_lo, u64 cache_hi, u64 code_off) {
    const bool chunk = code_off != kWholeSlab;
    const u64 base_off = chunk ? code_off : 0;
    // Speed 5: snapshot under the shared lock, write the file after it (periodic saves from a live process must
    // not stall guest threads for the file write nor unlink their code).
    std::unique_lock lock{shared_mutex};
    // Every link site goes to the file in its unlinked form. Linked jumps may target HostCall blocks (excluded from
    // the descriptor list but still present in the slab); those bake ASLR-sensitive absolute addresses and crash on
    // reload. With atomic patch sites (shared translations) the unlinked heads are written into the copy below and
    // the live code stays linked; otherwise every block is unlinked in place first (old behaviour).
    if (!atomic_patch_sites) {
        code.EnableWriting();
        for (const auto& [desc, _] : block_descriptors) {
            Unpatch(desc);
        }
        code.DisableWriting();
    }

    const u8* begin = static_cast<const u8*>(code.GetCodeBegin());
    const u8* end = code.MainCodeEnd();  // x86Sim: blocks in the overflow region are not saved
    if (!begin || end < begin) {
        return 0;
    }
    const u64 code_size = static_cast<u64>(end - begin);
    if (base_off >= code_size) {
        return 0;
    }

    const u64 begin_u = reinterpret_cast<u64>(begin);
    const u64 end_u = begin_u + code_size;
    const u64 alloc_u = reinterpret_cast<u64>(code.getCode());

    // Persist every non-HostCall block in the dyld-cache range, including those with fastmem
    // sites. HostCall blocks stay out of the descriptor list (absolute CallFunction embeds) but
    // their bytes remain in the slab — scrub those gaps to int3 below so a stray rel32 cannot
    // execute stale absolute Imm64s (warm MAPERR root cause).
    std::vector<PersistEntry> entries;
    entries.reserve(block_descriptors.size());
    std::vector<std::pair<u64, u64>> persisted_ranges;
    persisted_ranges.reserve(block_descriptors.size());
    // Speed 7: registered static blocks live only in lf_map + the live bitset
    std::vector<std::pair<IR::LocationDescriptor, BlockDescriptor>> all_blocks(block_descriptors.begin(), block_descriptors.end());
    for (size_t i = 0; static_image.active && i < static_image.n_blocks; i++) {
        if (static_image.Live(i) && !static_image.Dead(i)) {
            const auto& b = static_image.blocks[i];
            all_blocks.push_back({IR::LocationDescriptor{b.desc}, BlockDescriptor{static_image.code_begin + b.off, b.size, 1}});
        }
    }
    for (const auto& [loc, bd] : all_blocks) {
        if (!bd.persistable) {
            continue;
        }
        const PersistEntry e{loc.Value(), bd.entrypoint, bd.size};
        const A64::LocationDescriptor desc{IR::LocationDescriptor{e.location_descriptor}};
        const u64 pc = desc.PC();
        if (pc < cache_lo || pc >= cache_hi) {
            continue;
        }
        const u8* ep = static_cast<const u8*>(e.entrypoint);
        if (ep < begin || ep >= end) {
            continue;
        }
        const u64 eoff = reinterpret_cast<u64>(ep) - begin_u;
        if (eoff >= code_size || eoff < base_off) {
            continue;
        }
        const u64 eend = std::min(eoff + static_cast<u64>(e.size), code_size);
        if (eoff < eend) {
            persisted_ranges.emplace_back(eoff, eend);
        }
        entries.push_back(e);
    }
    if (entries.empty()) {
        return 0;
    }
    std::sort(persisted_ranges.begin(), persisted_ranges.end());
    {
        size_t out = 0;
        for (const auto& r : persisted_ranges) {
            if (out == 0 || r.first > persisted_ranges[out - 1].second) {
                persisted_ranges[out++] = r;
            } else if (r.second > persisted_ranges[out - 1].second) {
                persisted_ranges[out - 1].second = r.second;
            }
        }
        persisted_ranges.resize(out);
    }
    const auto is_persisted = [&](u64 off) -> bool {
        const auto it = std::upper_bound(persisted_ranges.begin(), persisted_ranges.end(), off,
                                         [](u64 v, const std::pair<u64, u64>& r) { return v < r.first; });
        return it != persisted_ranges.begin() && off < std::prev(it)->second;
    };

    // Drop reloc entries whose Imm64 sits outside the saved slab (prelude / truncated).
    std::vector<RelocEntry> relocs;
    relocs.reserve(reloc_entries.size());
    for (const auto& r : reloc_entries) {
        if (static_cast<u64>(r.offset) + 8 <= code_size && r.offset >= base_off) {
            relocs.push_back(r);
        }
    }

    // Fastmem fault sites that sit inside a persisted block. Rebind callbacks by fallback-table
    // key on load (not absolute prelude addr). Sites in HostCall gaps are dropped with the scrub.
    std::unordered_map<u64, FastmemPersist> cb_to_key;
    auto index_fb = [&](u8 kind, const auto& map) {
        for (const auto& [tup, fn] : map) {
            FastmemPersist k{};
            k.kind = kind;
            k.ordered = static_cast<u8>(std::get<0>(tup));
            k.bitsize = static_cast<u16>(std::get<1>(tup));
            k.vaddr_idx = static_cast<u8>(std::get<2>(tup));
            k.value_idx = static_cast<u8>(std::get<3>(tup));
            cb_to_key.emplace(reinterpret_cast<u64>(fn), k);
        }
    };
    index_fb(0, read_fallbacks);
    index_fb(1, write_fallbacks);
    index_fb(2, exclusive_write_fallbacks);
    std::vector<FastmemPersist> fm_entries;
    fm_entries.reserve(fastmem_patch_info.size());
    const auto save_fm = [&](u64 fault_rip, const FastmemPatchInfo& info) {
        if (fault_rip < begin_u || fault_rip >= end_u) {
            return;
        }
        const u64 fault_off = fault_rip - begin_u;
        if (fault_off < base_off || !is_persisted(fault_off)) {
            return;
        }
        if (info.resume_rip < begin_u || info.resume_rip > end_u + 64) {
            return;
        }
        const auto it = cb_to_key.find(info.callback);
        if (it == cb_to_key.end()) {
            return;  // unknown trampoline (e.g. exclusive-read path); skip site
        }
        FastmemPersist e = it->second;
        e.fault_off = static_cast<s64>(fault_off);
        e.resume_off = static_cast<s64>(info.resume_rip - begin_u);
        fm_entries.push_back(e);
    };
    fastmem_patch_info.ForEach(save_fm);
    fastmem_patch_info.ForEachStatic(save_fm);  // Speed 7: sites of the static image (in persisted = registered blocks)
    // Speed 7: link sites of the static image, with the dynamic ones
    const auto for_each_site = [&](auto&& f) {
        patch_information.ForEach(f);
        for (size_t i = 0; static_image.active && i < static_image.n_links; i++) {
            const auto& l = static_image.links[i];
            f(l.target, static_cast<PatchInformation::Kind>(l.kind), static_cast<CodePtr>(static_image.code_begin + l.site_off));
        }
    };

    // Scrub HostCall / unlisted gaps so a mid-block rel32 into them cannot run ASLR-stale code.
    // Deferred abort stubs live inside block.size (Emit runs deferred_emits before sizing).
    std::vector<u8> slab(code_size - base_off, 0xCC);
    for (const auto& e : entries) {
        const u64 off = static_cast<u64>(static_cast<const u8*>(e.entrypoint) - begin);
        const u64 sz = std::min(static_cast<u64>(e.size), code_size - off);
        std::memcpy(slab.data() + (off - base_off), begin + off, static_cast<size_t>(sz));
    }
    if (atomic_patch_sites) {
        for_each_site([&](u64 target, PatchInformation::Kind kind, CodePtr site) {
            const u64 site_addr = reinterpret_cast<u64>(site);
            if (kind != PatchInformation::MOV_RCX && site_addr >= begin_u + base_off && site_addr + 8 <= end_u && is_persisted(site_addr - begin_u)) {
                const u64 head = UnlinkedHead(IR::LocationDescriptor{target});
                std::memcpy(slab.data() + (site_addr - begin_u - base_off), &head, 8);
            }
        });
    }
    // x86Sim Speed 25: PushRSB's `mov rcx, imm64` sites. The live imm64 may hold a patched block pointer while its
    // reloc entry still has the emit-time kind, and the target block may not be persisted at all (the slab is int3
    // filler there): a loading process pushed that pointer and its return jumped into int3 (SIGTRAP in launchd_sim
    // once RSB was on). Save every site in its unlinked form (ReturnFromRun, with that reloc kind) and as a link, so
    // the loader patches it to the loaded block or leaves it going through the dispatcher.
    {
        std::unordered_map<u32, size_t> reloc_at;
        for (size_t i = 0; i < relocs.size(); i++) reloc_at[relocs[i].offset] = i;
        // Perf 1: the unlinked form is the fast dispatch handler (UnlinkedRsbTarget), not ReturnFromRun
        const u64 ret = reinterpret_cast<u64>(UnlinkedRsbTarget());
        const RelocKind ret_kind = UnlinkedRsbTarget() == terminal_handler_fast_dispatch_hint ? RelocKind::TermFastDispatch : RelocKind::ReturnFromRun;
        for_each_site([&](u64, PatchInformation::Kind kind, CodePtr site) {
            const u64 sa = reinterpret_cast<u64>(site);
            if (kind != PatchInformation::MOV_RCX || sa < begin_u + base_off || sa + 10 > end_u || !is_persisted(sa - begin_u)) {
                return;
            }
            std::memcpy(slab.data() + (sa + 2 - begin_u - base_off), &ret, 8);
            const u32 off = static_cast<u32>(sa + 2 - begin_u);
            if (auto it = reloc_at.find(off); it != reloc_at.end()) {
                relocs[it->second].kind = ret_kind;
            } else {
                relocs.push_back(RelocEntry{off, ret_kind});
            }
        });
    }
    std::vector<u8> pool(static_cast<size_t>(code.GetConstantPoolUsedBytes()));
    if (!pool.empty() && pool.size() <= code.GetConstantPoolTotalBytes()) {
        std::memcpy(pool.data(), code.GetConstantPoolData(), pool.size());
    }

    std::vector<LinkPersist> links;
    for_each_site([&](u64 target, PatchInformation::Kind kind, CodePtr site) {
        const u64 sa = reinterpret_cast<u64>(site);
        if (sa < begin_u + base_off || sa + (kind == PatchInformation::MOV_RCX ? 10 : 8) > end_u || !is_persisted(sa - begin_u)) {
            return;
        }
        LinkPersist l{};
        l.target = target;
        l.site_off = static_cast<u32>(sa - begin_u);
        l.kind = static_cast<u8>(kind);
        links.push_back(l);
    });

    // header bases (live addresses) are taken under the lock too
    PersistHeader hdr{};
    hdr.n_links = links.size();
    std::memcpy(hdr.magic, chunk ? kChunkMagic : kPersistMagic, 8);
    std::memcpy(hdr.uuid, cache_uuid, 16);
    hdr.build_id = build_id;
    hdr.code_size = code_size;
    hdr.n_blocks = entries.size();
    hdr.prelude_size = begin_u - alloc_u;
    hdr.n_relocs = relocs.size();
    hdr.n_fastmem = fm_entries.size();
    hdr.old_bases[static_cast<size_t>(RelocKind::CodeBegin)] = begin_u;
    hdr.old_bases[static_cast<size_t>(RelocKind::ReturnFromRun)] =
        reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress());
    hdr.old_bases[static_cast<size_t>(RelocKind::ForceReturn)] =
        reinterpret_cast<u64>(code.GetForceReturnFromRunCodeAddress());
    hdr.old_bases[static_cast<size_t>(RelocKind::TermFastDispatch)] =
        reinterpret_cast<u64>(terminal_handler_fast_dispatch_hint);
    hdr.old_bases[static_cast<size_t>(RelocKind::TermPopRSB)] =
        reinterpret_cast<u64>(terminal_handler_pop_rsb_hint);
    hdr.old_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] =
        reinterpret_cast<u64>(fast_dispatch_table.data());
    hdr.old_bases[static_cast<size_t>(RelocKind::ObjcHitCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_hit_counter);
    hdr.old_bases[static_cast<size_t>(RelocKind::ObjcMissCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_miss_counter);
    hdr.old_bases[static_cast<size_t>(RelocKind::CallbackThis)] =
        reinterpret_cast<u64>(conf.callbacks);
    hdr.old_bases[static_cast<size_t>(RelocKind::ExternalInvalidateGen)] =
        reinterpret_cast<u64>(conf.external_invalidate_gen);
    // Emitted blocks RIP-load FP/vector immediates from BlockOfCode's ConstantPool (prelude).
    // A warm process only populates pool slots touched by GenRunCode; Emit slots stay zero and
    // movi-derived stores (e.g. dyld hash-table mask=1) write 0 → classic warm MAPERR.
    hdr.const_pool_used = pool.size();
    lock.unlock();

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        return 0;
    }
    if (std::fwrite(&hdr, sizeof hdr, 1, f) != 1 || (chunk && std::fwrite(&base_off, 8, 1, f) != 1)) {
        std::fclose(f);
        return 0;
    }
    for (const auto& e : entries) {
        const u64 off = static_cast<u64>(static_cast<const u8*>(e.entrypoint) - begin);
        const u64 sz = e.size;
        const u64 desc = e.location_descriptor;
        if (std::fwrite(&desc, 8, 1, f) != 1 || std::fwrite(&off, 8, 1, f) != 1 || std::fwrite(&sz, 8, 1, f) != 1) {
            std::fclose(f);
            return 0;
        }
    }
    for (const auto& r : relocs) {
        const u32 off = r.offset;
        const u8 kind = static_cast<u8>(r.kind);
        if (std::fwrite(&off, 4, 1, f) != 1 || std::fwrite(&kind, 1, 1, f) != 1 ||
            std::fwrite("\0\0\0", 1, 3, f) != 3) {
            std::fclose(f);
            return 0;
        }
    }
    for (const auto& fm : fm_entries) {
        if (std::fwrite(&fm, sizeof fm, 1, f) != 1) {
            std::fclose(f);
            return 0;
        }
    }
    if (!links.empty() && std::fwrite(links.data(), sizeof(LinkPersist), links.size(), f) != links.size()) {
        std::fclose(f);
        return 0;
    }
    if (std::fwrite(slab.data(), 1, slab.size(), f) != slab.size()) {
        std::fclose(f);
        return 0;
    }
    if (hdr.const_pool_used) {
        if (std::fwrite(pool.data(), 1, pool.size(), f) != pool.size()) {
            std::fclose(f);
            return 0;
        }
    }
    std::fclose(f);
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        size_t covered = 0;
        for (const auto& r : persisted_ranges) {
            covered += static_cast<size_t>(r.second - r.first);
        }
        const size_t gap = static_cast<size_t>(code_size - base_off) - covered;
        std::fprintf(stderr,
                     "a64jitcache: save blocks=%zu fm=%zu relocs=%zu scrubbed_gap=%zu/%llu const_pool=%llu\n",
                     entries.size(), fm_entries.size(), relocs.size(), gap,
                     static_cast<unsigned long long>(code_size),
                     static_cast<unsigned long long>(hdr.const_pool_used));
    }
    return static_cast<size_t>(sizeof(PersistHeader) + entries.size() * 24 + relocs.size() * 8 +
                               fm_entries.size() * sizeof(FastmemPersist) + links.size() * sizeof(LinkPersist) + slab.size() +
                               hdr.const_pool_used);
}

std::vector<u64> A64EmitX64::ReadPersistentDescriptors(const std::string& path, const u8 cache_uuid[16], u64 build_id) {
    std::vector<u64> out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return out;
    }
    PersistHeader hdr{};
    // Hot sets outlive the format: A64JC05 files have the same layout up to n_links (8 bytes shorter header).
    const bool ok = std::fread(&hdr, sizeof hdr, 1, f) == 1;
    const bool v5 = ok && std::memcmp(hdr.magic, "A64JC05", 8) == 0;
    if (v5) {
        std::fseek(f, static_cast<long>(sizeof hdr - sizeof hdr.n_links), SEEK_SET);
    }
    if (ok && (v5 || std::memcmp(hdr.magic, kPersistMagic, 8) == 0) &&
        (build_id == 0 || hdr.build_id == build_id) && std::memcmp(hdr.uuid, cache_uuid, 16) == 0) {
        out.reserve(hdr.n_blocks);
        for (u64 i = 0; i < hdr.n_blocks; i++) {
            u64 e[3];
            if (std::fread(e, 8, 3, f) != 3) {
                out.clear();
                break;
            }
            out.push_back(e[0]);
        }
    }
    std::fclose(f);
    return out;
}

void A64EmitX64::BeginChunk(u64 code_off) {
    std::unique_lock lock{shared_mutex};
    ClearCache();
    code.SetCodePtr(static_cast<const u8*>(code.GetCodeBegin()) + code_off);
}

void A64EmitX64::SetConstantPoolRegion(const std::vector<u8>& pool, size_t region_off) {
    std::unique_lock lock{shared_mutex};
    code.EnableWriting();
    const size_t n = std::min(pool.size(), code.GetConstantPoolTotalBytes()) & ~size_t{15};
    if (n) {
        // keep the slots this process's prelude already filled (GenRunCode): the union only adds to them
        std::vector<u8> merged(pool.begin(), pool.begin() + n);
        const u8* live = code.GetConstantPoolData();
        const size_t live_n = std::min(code.GetConstantPoolUsedBytes(), n);
        for (size_t i = 0; i < live_n; i += 16) {
            static const u8 zero[16]{};
            if (std::memcmp(live + i, zero, 16) != 0) {
                std::memcpy(merged.data() + i, live + i, 16);
            }
        }
        code.RestoreConstantPool(merged.data(), n);
    }
    code.SetConstantPoolInsertionOffset(region_off);
    code.DisableWriting();
}

namespace {
struct FileView {
    PersistHeader hdr{};
    u64 code_off = 0;  // chunk files
    bool chunk = false;
    long data_off = 0;  // after the header (and code_off)
    u64 SlabLen() const { return hdr.code_size - code_off; }
    long PoolOff() const {
        return data_off + static_cast<long>(hdr.n_blocks * 24 + hdr.n_relocs * 8 + hdr.n_fastmem * sizeof(FastmemPersist) +
                                            hdr.n_links * sizeof(LinkPersist) + SlabLen());
    }
};
bool ReadView(FILE* f, FileView& v) {
    if (std::fread(&v.hdr, sizeof v.hdr, 1, f) != 1) {
        return false;
    }
    v.chunk = std::memcmp(v.hdr.magic, kChunkMagic, 8) == 0;
    if (!v.chunk && std::memcmp(v.hdr.magic, kPersistMagic, 8) != 0) {
        return false;
    }
    if (v.chunk && (std::fread(&v.code_off, 8, 1, f) != 1 || v.code_off > v.hdr.code_size)) {
        return false;
    }
    v.data_off = std::ftell(f);
    return true;
}
}  // namespace

std::vector<u8> A64EmitX64::ReadPersistentPool(const std::string& path) {
    std::vector<u8> out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return out;
    }
    FileView v;
    if (ReadView(f, v) && v.hdr.const_pool_used && std::fseek(f, v.PoolOff(), SEEK_SET) == 0) {
        out.resize(v.hdr.const_pool_used);
        if (std::fread(out.data(), 1, out.size(), f) != out.size()) {
            out.clear();
        }
    }
    std::fclose(f);
    return out;
}

namespace {
// x86Sim Speed 9: the prelude (dispatcher, terminal handlers, ~7,700 fastmem fallback thunks: ~3.8 MB, ~1.8 MB of it
// written) is byte-identical in every process with the same layout, yet each kept a private copy (~46 MB over one sim's
// ~26 image processes). Content-addressed <aot>.prelude.<hash>: the first process publishes its bytes, the others map
// the file MAP_PRIVATE over their identical copy (a page written later becomes private again). Layout differences (the
// FastDispatch mask of apps vs daemons, a table that missed its fixed address) just give another file or no sharing.
// X86SIM_A64_PRELUDE_SHARE=0 turns it off.
void SharePrelude(const std::string& aot_path, u64 lo, u64 hi) {
    if (hi <= lo || (std::getenv("X86SIM_A64_PRELUDE_SHARE") && std::atoi(std::getenv("X86SIM_A64_PRELUDE_SHARE")) == 0)) {
        return;
    }
    const u64 len = hi - lo;
    const u8* const p = reinterpret_cast<const u8*>(lo);
    u64 h = 0xcbf29ce484222325ull;
    for (u64 i = 0; i + 8 <= len; i += 8) {
        u64 w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
    }
    char hex[40];
    std::snprintf(hex, sizeof hex, ".prelude.%016llx", static_cast<unsigned long long>(h));
    const std::string file = aot_path + hex;
    int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const std::string tmp = file + ".tmp." + std::to_string(getpid());
        const int w = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (w < 0) {
            return;
        }
        u64 done = 0;
        while (done < len) {
            const ssize_t n = write(w, p + done, len - done);
            if (n <= 0) {
                break;
            }
            done += static_cast<u64>(n);
        }
        close(w);
        if (done != len || (link(tmp.c_str(), file.c_str()) != 0 && errno != EEXIST)) {
            unlink(tmp.c_str());
            return;
        }
        unlink(tmp.c_str());
        fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return;
        }
    }
    struct stat st {};
    bool same = fstat(fd, &st) == 0 && static_cast<u64>(st.st_size) == len;
    if (same) {
        void* chk = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        same = chk != MAP_FAILED && std::memcmp(chk, p, len) == 0;
        if (chk != MAP_FAILED) {
            munmap(chk, len);
        }
    }
    if (same) {
        mmap(reinterpret_cast<void*>(lo), len, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_FIXED, fd, 0);
    }
    close(fd);
}

// Speed 28: the shared relocated image (.map) on huge pages. A copy on tmpfs (X86SIM_A64_AOT_HUGE_DIR, default
// /tmp/x86sim-a64-img: RAM; the container's /dev/shm is noexec) is filled through a MADV_HUGEPAGE mapping, so its
// page-cache folios are 2 MB (the mounts are huge=advise); every process maps it MAP_PRIVATE with MADV_HUGEPAGE and
// read faults map whole PMDs (the code region base is 2 MB aligned, so addresses and file offsets agree mod 2 MB).
// One copy per layout name; others in the directory are dropped when a new one is built (mapped ones stay alive
// until their processes exit). X86SIM_A64_AOT_HUGE=0: map the .map file itself as before.
// Speed 34: fills hp (huge-page tmpfs copy of the .map) from mfd; false when it failed or got small pages.
bool BuildHugeCopy(const std::string& map_path, int mfd, const std::string& hp, u64 len) {
    const std::string tmp = hp + ".tmp." + std::to_string(getpid());
    // O_EXCL: callers may not hold the layout lock (#447), and phones' pid namespaces can repeat a pid
    const int w = open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (w < 0) {
        return false;
    }
    bool ok = ftruncate(w, static_cast<off_t>(len)) == 0;
    void* m = ok ? mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, w, 0) : MAP_FAILED;
    ok = m != MAP_FAILED;
    if (ok) {
        madvise(m, len, MADV_HUGEPAGE);
        u64 done = 0;
        while (done < len) {
            const ssize_t n = pread(mfd, static_cast<u8*>(m) + done, std::min<u64>(len - done, 64ull << 20), static_cast<off_t>(done));
            if (n <= 0) {
                break;
            }
            done += static_cast<u64>(n);
        }
        ok = done == len;
#ifdef MADV_COLLAPSE
        if (ok) {
            madvise(m, len, MADV_COLLAPSE);  // best effort: folios the fault path left small
        }
#endif
        // keep the copy only when most of it is huge folios (PMD-mapped through this mapping); a 4 KB copy would just
        // double the image's RAM
        u64 pmd_kb = 0;
        if (ok) {
            if (FILE* sm = std::fopen("/proc/self/smaps", "r")) {
                char line[512];
                bool in = false;
                while (std::fgets(line, sizeof line, sm)) {
                    unsigned long a, b;
                    if (std::sscanf(line, "%lx-%lx ", &a, &b) == 2) {
                        in = a == reinterpret_cast<u64>(m);
                    } else if (in && std::sscanf(line, "ShmemPmdMapped: %lu", &a) == 1) {
                        pmd_kb = a;
                    }
                }
                std::fclose(sm);
            }
            if (pmd_kb * 1024 * 2 < len) {
                std::fprintf(stderr, "a64jitcache: huge image copy got %llu of %llu MB on 2 MB pages; mapping %s\n",
                             static_cast<unsigned long long>(pmd_kb >> 10), static_cast<unsigned long long>(len >> 20), map_path.c_str());
                ok = false;
                if (const int mk = open((hp + ".small").c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644); mk >= 0) {
                    close(mk);
                }
            }
        }
        munmap(m, len);
    }
    close(w);
    if (!ok || (link(tmp.c_str(), hp.c_str()) != 0 && errno != EEXIST)) {
        unlink(tmp.c_str());
        return false;
    }
    unlink(tmp.c_str());
    return true;
}


// Speed 35: starts a64hugecopy MAP HP unless a fresh HP.building marker says one runs. A raw clone without CLONE_VM
// and with no exit signal: the guest gets no SIGCHLD and its wait4(-1) never sees the child (only __WCLONE does);
// a64hugecopy forks the copy away at once, so the wait here is short.
void SpawnHugeCopy(const std::string& map_path, const std::string& hp, u64 pad) {
    struct stat ks {};
    if (stat((hp + ".building").c_str(), &ks) == 0 && time(nullptr) - ks.st_mtime < 300) {
        return;
    }
    Dl_info di{};
    if (!dladdr(reinterpret_cast<void*>(&SpawnHugeCopy), &di) || !di.dli_fname) {
        return;
    }
    std::string helper = di.dli_fname;
    helper = helper.substr(0, helper.rfind('/') + 1) + "a64hugecopy";
    if (access(helper.c_str(), X_OK) != 0) {
        return;
    }
    const std::string pad_s = std::to_string(pad);
    const char* argv[] = {helper.c_str(), map_path.c_str(), hp.c_str(), pad_s.c_str(), nullptr};
    const char* envp[] = {nullptr};
    const long pid = syscall(SYS_clone, CLONE_VFORK, 0, 0, 0, 0);
    if (pid == 0) {
        syscall(SYS_close_range, 3, ~0u, 0);
        syscall(SYS_execve, argv[0], argv, envp);
        syscall(SYS_exit, 127);
    }
    if (pid > 0) {
        int st = 0;
        while (waitpid(static_cast<pid_t>(pid), &st, __WCLONE) < 0 && errno == EINTR) {
        }
    }
}

// Perf 12: pad = (image address - file offset) mod 2 MB. The copy holds that many bytes before the .map's, so the copy's
// offsets line up with addresses modulo 2 MB and the kernel can map it with 2 MB pages (with offset 0x1000 at a page
// that is not 2 MB-aligned it never could: the 2026-11-03 A/B ran entirely on 4 KB mappings of the copy).
int HugeImageFd(const std::string& map_path, int mfd, u64 pad) {
    // Off by default (2026-11-03 defaults A/B, 3 fresh boots each): no measurable speed win over the file mapping
    // (Settings cold 4.34-4.51 vs 4.26-4.32 s, boot and taps equal), and the tmpfs copy pins the whole image in RAM
    // (1216 MB) where the page cache holds only touched, reclaimable pages. X86SIM_A64_AOT_HUGE=1 turns it on.
    if (const char* e = std::getenv("X86SIM_A64_AOT_HUGE"); !(e && std::atoi(e) == 1)) {
        return -1;
    }
    struct stat ms {};
    if (mfd < 0 || fstat(mfd, &ms) != 0 || ms.st_size <= 0) {
        return -1;
    }
    const u64 len = static_cast<u64>(ms.st_size) + pad;
    const char* d = std::getenv("X86SIM_A64_AOT_HUGE_DIR");
    const std::string dir = d ? d : "/tmp/x86sim-a64-img";
    mkdir(dir.c_str(), 0755);
    const std::string base = map_path.substr(map_path.rfind('/') + 1);
    const std::string hp = dir + "/" + base;
    int fd = open(hp.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st {};
    if (fd >= 0 && fstat(fd, &st) == 0 && static_cast<u64>(st.st_size) == len) {
        return fd;
    }
    if (fd >= 0) {
        close(fd);
    }
    // this boot's earlier attempt got mostly small pages (fragmented host memory): no copy, map the .map itself
    if (access((hp + ".small").c_str(), F_OK) == 0) {
        return -1;
    }
    // Speed 35: the copy no longer runs in a guest. The first process that finds no copy (and no fresh build marker)
    // starts linux/arm64jit's a64hugecopy next to libarm64jit.so (its own Linux process, detached) and maps the .map
    // itself, like every process until the copy is linked in. Speed 34's foreground copy (2-5 s in the first open after
    // an image change, under the layout lock) is opt-in: X86SIM_A64_AOT_HUGE_FG=1.
    static const bool fg = [] { const char* e = std::getenv("X86SIM_A64_AOT_HUGE_FG"); return e && std::atoi(e) == 1; }();
    if (!fg || pad) {  // the foreground copy has no pad
        SpawnHugeCopy(map_path, hp, pad);
        return -1;
    }
    if (DIR* dp = opendir(dir.c_str())) {
        while (dirent* de = readdir(dp)) {
            const std::string n = de->d_name;
            if (n != "." && n != ".." && n.compare(0, base.size(), base) != 0 && n.find(".map") != std::string::npos) {
                unlinkat(dirfd(dp), n.c_str(), 0);
            }
        }
        closedir(dp);
    }
    if (!BuildHugeCopy(map_path, mfd, hp, len)) {
        return -1;
    }
    return open(hp.c_str(), O_RDONLY | O_CLOEXEC);
}

// Maps [lo, hi) of the image from the huge copy when there is one (else from mfd) at file offset off.
// x86Sim RAM 13: the shared image's file mappings stay out of core dumps (X86SIM_A64_IMAGE_DUMP=1 keeps them): a
// dump reads every mapped page, so each crashing image process faulted the whole 1.3 GB image into the page cache
// (WebKit's helpers abort on Safari's teardown: one dump pass showed 870 MB of image pages). The code is in the file.
static void ImageDontDump(void* m, size_t len) {
    static const bool keep = [] { const char* e = std::getenv("X86SIM_A64_IMAGE_DUMP"); return e && std::atoi(e) == 1; }();
    if (m != MAP_FAILED && !keep) {
        madvise(m, len, MADV_DONTDUMP);
    }
}

void* MapImageRange(const std::string& map_path, int mfd, u64 lo, u64 hi, off_t off) {
    const u64 pad = (lo - static_cast<u64>(off)) & ((u64(1) << 21) - 1);
    const int hfd = HugeImageFd(map_path, mfd, pad);
    void* m = mmap(reinterpret_cast<void*>(lo), hi - lo, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_FIXED,
                   hfd >= 0 ? hfd : mfd, hfd >= 0 ? off + static_cast<off_t>(pad) : off);
    ImageDontDump(m, hi - lo);
    if (hfd >= 0) {
        if (m != MAP_FAILED) {
            madvise(m, hi - lo, MADV_HUGEPAGE);
        }
        close(hfd);
    }
    return m;
}
}  // namespace

size_t A64EmitX64::LoadPersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                                       u64 cache_lo, u64 cache_hi, bool shared_image) {
    int lock_fd = -1;
    SCOPE_EXIT {
        if (lock_fd >= 0) {
            close(lock_fd);  // releases the flock
        }
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return 0;
    }
    PersistHeader hdr{};
    if (std::fread(&hdr, sizeof hdr, 1, f) != 1) {
        std::fclose(f);
        return 0;
    }
    if (std::memcmp(hdr.magic, kPersistMagic, 8) != 0 || hdr.build_id != build_id ||
        std::memcmp(hdr.uuid, cache_uuid, 16) != 0) {
        std::fclose(f);
        return 0;
    }
    u8* begin = const_cast<u8*>(static_cast<const u8*>(code.GetCodeBegin()));
    const u64 prelude_size = reinterpret_cast<u64>(begin) - reinterpret_cast<u64>(code.getCode());
    if (hdr.prelude_size != prelude_size) {
        std::fprintf(stderr,
                     "a64jitcache: prelude_size mismatch saved=%llu live=%llu (near/far call layout?)\n",
                     static_cast<unsigned long long>(hdr.prelude_size),
                     static_cast<unsigned long long>(prelude_size));
        std::fclose(f);
        return 0;
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr,
                     "a64jitcache: load begin old=%#llx new=%#llx ret old=%#llx new=%#llx prelude=%llu relocs=%llu fastmem=%llu\n",
                     static_cast<unsigned long long>(hdr.old_bases[static_cast<size_t>(RelocKind::CodeBegin)]),
                     static_cast<unsigned long long>(reinterpret_cast<u64>(begin)),
                     static_cast<unsigned long long>(hdr.old_bases[static_cast<size_t>(RelocKind::ReturnFromRun)]),
                     static_cast<unsigned long long>(reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress())),
                     static_cast<unsigned long long>(prelude_size),
                     static_cast<unsigned long long>(hdr.n_relocs),
                     static_cast<unsigned long long>(hdr.n_fastmem));
    }
    if (hdr.code_size == 0 || hdr.code_size > code.SpaceRemaining()) {
        std::fclose(f);
        return 0;
    }

    const long data_off = std::ftell(f);

    u64 new_bases[static_cast<size_t>(RelocKind::Count)]{};
    new_bases[static_cast<size_t>(RelocKind::CodeBegin)] = reinterpret_cast<u64>(begin);
    new_bases[static_cast<size_t>(RelocKind::ReturnFromRun)] =
        reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress());
    new_bases[static_cast<size_t>(RelocKind::ForceReturn)] =
        reinterpret_cast<u64>(code.GetForceReturnFromRunCodeAddress());
    new_bases[static_cast<size_t>(RelocKind::TermFastDispatch)] =
        reinterpret_cast<u64>(terminal_handler_fast_dispatch_hint);
    new_bases[static_cast<size_t>(RelocKind::TermPopRSB)] =
        reinterpret_cast<u64>(terminal_handler_pop_rsb_hint);
    new_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] =
        reinterpret_cast<u64>(fast_dispatch_table.data());
    new_bases[static_cast<size_t>(RelocKind::ObjcHitCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_hit_counter);
    new_bases[static_cast<size_t>(RelocKind::ObjcMissCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_miss_counter);
    new_bases[static_cast<size_t>(RelocKind::CallbackThis)] =
        reinterpret_cast<u64>(conf.callbacks);
    new_bases[static_cast<size_t>(RelocKind::ExternalInvalidateGen)] =
        reinterpret_cast<u64>(conf.external_invalidate_gen);

    // Refuse kinds we cannot relocate (old base was set, new base is null, or vice versa for counters/callback).
    for (size_t k = 0; k < static_cast<size_t>(RelocKind::Count); k++) {
        const bool old_set = hdr.old_bases[k] != 0;
        const bool new_set = new_bases[k] != 0;
        if (old_set != new_set) {
            // Terminal handlers / FD table / code begin must always be present when used.
            if (k <= static_cast<size_t>(RelocKind::FastDispatchTable) ||
                k == static_cast<size_t>(RelocKind::CallbackThis)) {
                std::fclose(f);
                return 0;
            }
            // Objc counters / external_invalidate_gen: allow both-null; if only one side has them, refuse.
            std::fclose(f);
            return 0;
        }
    }
    // Inv 170 (E2): RIP-relative invalidate_gen embeds fixed (external_invalidate_gen - CodeBegin) delta.
    if (new_bases[static_cast<size_t>(RelocKind::ExternalInvalidateGen)] != 0) {
        const s64 old_delta = static_cast<s64>(hdr.old_bases[static_cast<size_t>(RelocKind::ExternalInvalidateGen)]) -
                              static_cast<s64>(hdr.old_bases[static_cast<size_t>(RelocKind::CodeBegin)]);
        const s64 new_delta = static_cast<s64>(new_bases[static_cast<size_t>(RelocKind::ExternalInvalidateGen)]) -
                              static_cast<s64>(new_bases[static_cast<size_t>(RelocKind::CodeBegin)]);
        if (old_delta != new_delta) {
            std::fclose(f);
            return 0;
        }
    }

    // Stage 4 step 2: the code bytes after relocation, fastmem rebinding and linking depend only on this layout (the
    // bases below, the prelude's fallback thunks, the file). Processes with the same layout (ASLR off, fixed code cache
    // address) map one relocated copy MAP_PRIVATE: its pages stay shared until a process writes one (a later
    // link/unlink or invalidation copies just that page).
    const u64 page = 4096;
    const u64 begin_u64 = reinterpret_cast<u64>(begin);
    const u64 floor_u = begin_u64 & ~(page - 1);
    const u64 ceil_u = (begin_u64 + page - 1) & ~(page - 1);
    const u64 end_u64 = begin_u64 + hdr.code_size;
    const u64 end_ceil = (end_u64 + page - 1) & ~(page - 1);
    std::string map_path;
    bool mapped = false;
    const auto lock = [&] {
        if (lock_fd < 0 && !map_path.empty() && (lock_fd = open((map_path + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644)) >= 0) {
            flock(lock_fd, LOCK_EX);
        }
    };
    if (shared_image && !std::getenv("X86SIM_A64_JITCACHE_NOLINK") && !std::getenv("X86SIM_A64_JITCACHE_SKIP_RANGE")) {
        u64 h = 0xcbf29ce484222325ull;
        const auto mix = [&h](u64 v) {
            for (int i = 0; i < 8; i++) {
                h = (h ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ull;
            }
        };
        struct stat st {};
        if (fstat(fileno(f), &st) == 0) {
            mix(static_cast<u64>(st.st_size));
            mix(static_cast<u64>(st.st_mtim.tv_sec) * 1000000000ull + static_cast<u64>(st.st_mtim.tv_nsec));
            mix(static_cast<u64>(st.st_ino));
        }
        for (u64 b : new_bases) {
            mix(b);
        }
        mix(prelude_size);
        mix(cache_lo);
        mix(cache_hi);
        for (const auto* m : {&read_fallbacks, &write_fallbacks, &exclusive_write_fallbacks}) {
            u64 x = 0;
            for (const auto& [k, fn] : *m) {
                x += reinterpret_cast<u64>(fn) * 0x9E3779B97F4A7C15ull;
            }
            mix(x);
        }
        char hex[24];
        std::snprintf(hex, sizeof hex, ".%016llx.map", static_cast<unsigned long long>(h));
        map_path = path + hex;
        // Speed 7: one process at a time builds and publishes the .map/.idx; the others wait here and map them
        // (with every daemon on the image, ~25 processes start together and each built a private copy).
        // x86Sim (#447): only a process that may write takes it. The .idx is published after the .map and neither changes
        // once published, so with the .idx there a process maps both without the lock (one process stalled under it, in
        // swap for minutes, held up every process starting with this layout, on every phone).
        if (access((map_path + ".idx").c_str(), F_OK) != 0) {
            lock();
        }
        const int mfd = open(map_path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat mst {};
        if (mfd >= 0 && fstat(mfd, &mst) == 0 && static_cast<u64>(mst.st_size) == end_u64 - floor_u) {
            const u64 head = std::min(ceil_u, end_u64) - begin_u64;
            bool ok = pread(mfd, begin, head, static_cast<off_t>(begin_u64 - floor_u)) == static_cast<ssize_t>(head);
            if (ok && end_ceil > ceil_u) {
                void* m = MapImageRange(map_path, mfd, ceil_u, end_ceil, static_cast<off_t>(ceil_u - floor_u));
                ok = m != MAP_FAILED;
            }
            mapped = ok;
        }
        if (mfd >= 0) {
            close(mfd);
        }
    }
    // Speed 7: static image metadata (see EmitX64::StaticImage); X86SIM_A64_AOT_LAZY=0 registers every block as before.
    const bool lazy = !map_path.empty() && !(std::getenv("X86SIM_A64_AOT_LAZY") && std::atoi(std::getenv("X86SIM_A64_AOT_LAZY")) == 0);
    // Speed 10: a published .map + complete .idx for this layout is all a process needs (sorted blocks, links and
    // fastmem sites; the layout hash in the name pins the fallbacks the index refers to). Every process on the image
    // used to parse ~1.2M entries, sort them and compare the result with the .idx (~300 ms each, 25+ per boot).
    // Training (AOT_BUILD / AOT_AUTOSAVE=1) keeps the full parse: a later save needs the reloc table.
    const bool training = std::getenv("X86SIM_A64_AOT_BUILD") ||
                          (std::getenv("X86SIM_A64_AOT_AUTOSAVE") && std::atoi(std::getenv("X86SIM_A64_AOT_AUTOSAVE")) == 1);
    if (mapped && lazy && !training && !(std::getenv("X86SIM_A64_AOT_FASTLOAD") && std::atoi(std::getenv("X86SIM_A64_AOT_FASTLOAD")) == 0)) {
        fastmem_patch_info.clear();
        if (MapStaticIndex(map_path + ".idx", begin)) {
            const u64 skip = hdr.n_blocks * 24 + hdr.n_relocs * 8 + hdr.n_fastmem * sizeof(FastmemPersist) +
                             hdr.n_links * sizeof(LinkPersist) + hdr.code_size;
            bool ok = std::fseek(f, data_off + static_cast<long>(skip), SEEK_SET) == 0;
            if (ok && hdr.const_pool_used) {
                std::vector<u8> pool_bytes(static_cast<size_t>(hdr.const_pool_used));
                ok = hdr.const_pool_used <= code.GetConstantPoolTotalBytes() &&
                     std::fread(pool_bytes.data(), 1, hdr.const_pool_used, f) == hdr.const_pool_used;
                if (ok) {
                    code.EnableWriting();
                    code.RestoreConstantPool(pool_bytes.data(), static_cast<size_t>(hdr.const_pool_used));
                    code.DisableWriting();
                }
            }
            if (ok) {
                code.SetCodePtr(begin + hdr.code_size);
                std::fclose(f);
                patch_information.clear();
                ClearFastDispatchTable();
                SharePrelude(path, reinterpret_cast<u64>(code.getCode()), floor_u);
                return static_image.n_blocks;
            }
            static_image.Reset();
            static_groups.clear();  // Perf 1d  // fall through to the full parse
            fastmem_patch_info.clear();
        }
        std::fseek(f, data_off, SEEK_SET);
    }
    lock();  // the full parse may publish the .map and .idx

    // one fread per section (it was three per block entry: ~4M calls per process)
    std::vector<std::tuple<u64, u64, u64>> entries;
    {
        std::vector<u64> raw(hdr.n_blocks * 3);
        if (std::fread(raw.data(), 8, raw.size(), f) != raw.size()) {
            std::fclose(f);
            return 0;
        }
        entries.resize(hdr.n_blocks);
        for (u64 i = 0; i < hdr.n_blocks; i++) {
            entries[i] = {raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]};
        }
    }

    std::vector<RelocEntry> relocs;
    {
        struct Raw {
            u32 off;
            u8 kind, pad[3];
        };
        static_assert(sizeof(Raw) == 8);
        std::vector<Raw> raw(hdr.n_relocs);
        if (std::fread(raw.data(), sizeof(Raw), raw.size(), f) != raw.size()) {
            std::fclose(f);
            return 0;
        }
        relocs.resize(hdr.n_relocs);
        for (u64 i = 0; i < hdr.n_relocs; i++) {
            if (raw[i].kind >= static_cast<u8>(RelocKind::Count) || static_cast<u64>(raw[i].off) + 8 > hdr.code_size) {
                std::fclose(f);
                return 0;
            }
            relocs[i] = {raw[i].off, static_cast<RelocKind>(raw[i].kind)};
        }
    }

    std::vector<FastmemPersist> fm_entries(hdr.n_fastmem);
    if (hdr.n_fastmem && std::fread(fm_entries.data(), sizeof(FastmemPersist), hdr.n_fastmem, f) != hdr.n_fastmem) {
        std::fclose(f);
        return 0;
    }

    std::vector<LinkPersist> links(hdr.n_links);
    if (hdr.n_links && std::fread(links.data(), sizeof(LinkPersist), hdr.n_links, f) != hdr.n_links) {
        std::fclose(f);
        return 0;
    }

    std::vector<FastmemTable::StaticEntry> static_fm;
    std::vector<u64> static_cbs;
    code.EnableWriting();
    if (mapped) {
        std::fseek(f, static_cast<long>(hdr.code_size), SEEK_CUR);
    } else if (std::fread(begin, 1, hdr.code_size, f) != hdr.code_size) {
        code.DisableWriting();
        std::fclose(f);
        return 0;
    }
    // Restore ConstantPool bytes that persisted blocks RIP-reference (see save comment).
    if (hdr.const_pool_used) {
        if (hdr.const_pool_used > code.GetConstantPoolTotalBytes()) {
            code.DisableWriting();
            std::fclose(f);
            return 0;
        }
        std::vector<u8> pool_bytes(static_cast<size_t>(hdr.const_pool_used));
        if (std::fread(pool_bytes.data(), 1, hdr.const_pool_used, f) != hdr.const_pool_used) {
            code.DisableWriting();
            std::fclose(f);
            return 0;
        }
        // Pool lives in the writable prelude (allocated before PreludeComplete); safe to fill now.
        code.RestoreConstantPool(pool_bytes.data(), static_cast<size_t>(hdr.const_pool_used));
        if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
            std::fprintf(stderr, "a64jitcache: restored const_pool %llu bytes\n",
                         static_cast<unsigned long long>(hdr.const_pool_used));
        }
    }
    // Apply emitter-recorded relocations against the new bases (already applied in a mapped copy).
    for (const auto& r : (mapped ? std::vector<RelocEntry>{} : relocs)) {
        const size_t ki = static_cast<size_t>(r.kind);
        const u64 old_base = hdr.old_bases[ki];
        const u64 new_base = new_bases[ki];
        if (old_base == 0 && new_base == 0) {
            continue;
        }
        u64* slot = reinterpret_cast<u64*>(begin + r.offset);
        const u64 old_val = *slot;
        *slot = old_val - old_base + new_base;
    }
    // Restore fastmem fault→fallback map; rebind callbacks to this process's prelude trampolines.
    // Also rewrite the deferred abort stub's `call rel32` (E8) so the TBI/high-bits slow path
    // hits the live trampoline even if prelude near/far layout drifted within the same size.
    const u64 new_begin = reinterpret_cast<u64>(begin);
    fastmem_patch_info.clear();
    size_t fm_bound = 0;
    size_t fm_call_patched = 0;
    size_t fm_outside = 0;  // sites not in the static table (the .idx alone is then incomplete)
    for (const auto& fm : fm_entries) {
        if (fm.fault_off < 0 || static_cast<u64>(fm.fault_off) >= hdr.code_size) {
            continue;
        }
        const u64 fault = static_cast<u64>(static_cast<s64>(new_begin) + fm.fault_off);
        const u64 resume = static_cast<u64>(static_cast<s64>(new_begin) + fm.resume_off);
        const auto key = std::make_tuple(fm.ordered != 0, static_cast<size_t>(fm.bitsize),
                                         static_cast<int>(fm.vaddr_idx), static_cast<int>(fm.value_idx));
        void (*fn)() = nullptr;
        if (fm.kind == 0) {
            const auto it = read_fallbacks.find(key);
            if (it != read_fallbacks.end()) fn = it->second;
        } else if (fm.kind == 1) {
            const auto it = write_fallbacks.find(key);
            if (it != write_fallbacks.end()) fn = it->second;
        } else if (fm.kind == 2) {
            const auto it = exclusive_write_fallbacks.find(key);
            if (it != exclusive_write_fallbacks.end()) fn = it->second;
        }
        if (!fn) {
            continue;
        }
        const u64 delta = resume - fault;
        if (lazy && delta <= 0xFFFF && static_cast<u64>(fm.fault_off) <= 0xFFFFFFFFu) {
            const size_t ci = static_cast<size_t>(std::find(static_cbs.begin(), static_cbs.end(), reinterpret_cast<u64>(fn)) - static_cbs.begin());
            if (ci == static_cbs.size()) {
                static_cbs.push_back(reinterpret_cast<u64>(fn));
            }
            static_fm.push_back({static_cast<u32>(fm.fault_off), static_cast<u16>(delta), static_cast<u16>(ci)});
        } else {
            fastmem_patch_info.emplace(fault, FastmemPatchInfo{resume, reinterpret_cast<u64>(fn)});
            fm_outside++;
        }
        fm_bound++;
        // Abort stub shape: call wrapped_fn; <resume>. Patch E8 rel32 immediately before resume.
        // x86Sim RAM 3: only for a site with an out-of-line stub. An unchecked site (no stub) resumes right after its
        // own load/store, so the 5 bytes before resume are that instruction (a 0xE8 there is e.g. the disp8 of
        // [rax-0x18]): never patch inside it. A stub lies after the block body: resume - fault > 15 (the longest x86
        // instruction), and the old call target is a fallback in the prelude.
        const u64 prelude_begin = reinterpret_cast<u64>(code.getCode());
        if (fm.resume_off >= 5 && fm.resume_off - fm.fault_off > 15) {
            u8* call_site = begin + static_cast<size_t>(fm.resume_off) - 5;
            s32 old_rel;
            std::memcpy(&old_rel, call_site + 1, sizeof(old_rel));
            // rel32 moves with the code: the prelude sits right before begin in both processes
            const u64 old_target = static_cast<u64>(static_cast<s64>(reinterpret_cast<u64>(call_site) + 5) + old_rel);
            const bool to_prelude = old_target >= prelude_begin && old_target < new_begin;
            if (call_site[0] == 0xE8 && to_prelude) {
                const u64 next = reinterpret_cast<u64>(call_site) + 5;
                const s32 rel = static_cast<s32>(static_cast<s64>(reinterpret_cast<u64>(fn) - next));
                if (std::memcmp(call_site + 1, &rel, sizeof(rel)) != 0) {  // no write (page copy) when unchanged
                    std::memcpy(call_site + 1, &rel, sizeof(rel));
                    fm_call_patched++;
                }
            }
        }
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr, "a64jitcache: rebound %zu/%zu fastmem sites (abort-call patched %zu)\n",
                     fm_bound, fm_entries.size(), fm_call_patched);
    }
    code.SetCodePtr(begin + hdr.code_size);
    code.DisableWriting();
    std::fclose(f);

    size_t loaded = 0;
    reloc_entries.assign(relocs.begin(), relocs.end());  // keep for a later re-save under the new bases
    // Optional diagnostic: X86SIM_A64_JITCACHE_SKIP_RANGE=lo-hi skips registering blocks in
    // [lo, hi) so they retranslate fresh (e.g. to bisect a bad translation).
    u64 skip_lo = 0, skip_hi = 0;
    if (const char* sk = std::getenv("X86SIM_A64_JITCACHE_SKIP_RANGE")) {
        std::sscanf(sk, "%llx-%llx", &skip_lo, &skip_hi);
    }
    // block_ranges is for IC invalidation only; cover a single guest insn (4 bytes). Using host
    // size as a guest PC span (the old bug) made ranges hundreds of bytes wide and could
    // invalidate / confuse overlapping blocks after IVAU.
    size_t linked = 0;
    if (lazy) {
        std::vector<StaticImage::Block> sb;
        sb.reserve(entries.size());
        for (const auto& [desc_v, off, sz] : entries) {
            const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{desc_v}}.PC();
            if (pc >= cache_lo && pc < cache_hi && off + sz <= hdr.code_size) {
                sb.push_back({desc_v, static_cast<u32>(off), static_cast<u32>(sz)});
            }
        }
        std::stable_sort(sb.begin(), sb.end(), StaticImage::BlockLess);
        sb.erase(std::unique(sb.begin(), sb.end(), [](const auto& a, const auto& b) { return a.desc == b.desc; }), sb.end());
        std::vector<StaticImage::Link> sl;
        sl.reserve(links.size());
        // x86Sim Perf 1c: PushRSB's `mov rcx, imm64` sites (MOV_RCX, 10 bytes) too. They were left out here (the
        // non-lazy path below keeps them), so no RSB push site of the image was ever linked, even to a block of the
        // image: every return in image code reached its return site through the dispatcher (cold Settings: tens of
        // millions of C++ lookups; since Perf 1b through the fast dispatch handler's table probe).
        for (const auto& l : links) {
            const u64 len = l.kind == PatchInformation::MOV_RCX ? 10 : 8;
            if (static_cast<u64>(l.site_off) + len <= hdr.code_size && l.kind <= PatchInformation::MOV_RCX) {
                sl.push_back({l.target, l.site_off, l.kind});
            }
        }
        std::stable_sort(sl.begin(), sl.end(), [](const auto& a, const auto& b) { return a.target < b.target; });
        std::sort(static_fm.begin(), static_fm.end(), [](const auto& a, const auto& b) { return a.off < b.off; });
        static_image.Reset();
        static_groups.clear();  // Perf 1d
        static_image.code_begin = begin;
        static_image.own_blocks = std::move(sb);
        static_image.own_links = std::move(sl);
        static_image.blocks = static_image.own_blocks.data();
        static_image.n_blocks = static_image.own_blocks.size();
        static_image.links = static_image.own_links.data();
        static_image.n_links = static_image.own_links.size();
        if (!mapped) {
            // image-internal sites are linked in the code (a mapped copy has them already)
            const CodePtr save_code_ptr = code.getCurr();
            patching = true;
            code.EnableWriting();
            // Links are sorted by target, blocks by (PC, descriptor). For the unflagged targets
            // these orders agree, and an exact match is the first block at that PC. Walk them
            // together once. The high bits can reorder flagged targets, so look those up as before.
            size_t next = 0;
            for (size_t i = 0; i < static_image.n_links; i++) {
                const auto& l = static_image.links[i];
                size_t t;
                if (l.target == StaticImage::Pc(l.target)) {
                    while (next < static_image.n_blocks && StaticImage::Pc(static_image.blocks[next].desc) < l.target) {
                        ++next;
                    }
                    t = next;
                } else {
                    t = static_image.Index(l.target);
                }
                if (t < static_image.n_blocks && static_image.blocks[t].desc == l.target) {
                    PatchSite(static_cast<PatchInformation::Kind>(l.kind), begin + l.site_off, IR::LocationDescriptor{l.target}, begin + static_image.blocks[t].off);
                    linked++;
                }
            }
            code.DisableWriting();
            patching = false;
            code.SetCodePtr(save_code_ptr);
        }
        patch_information.clear();
        loaded = static_image.n_blocks;
    }
    for (const auto& [desc_v, off, sz] : (lazy ? decltype(entries){} : entries)) {
        const A64::LocationDescriptor desc{IR::LocationDescriptor{desc_v}};
        const u64 pc = desc.PC();
        if (pc < cache_lo || pc >= cache_hi) {
            continue;
        }
        if (skip_hi && pc >= skip_lo && pc < skip_hi) {
            continue;
        }
        if (off + sz > hdr.code_size) {
            continue;
        }
        CodePtr ep = begin + off;
        BlockDescriptor bd{ep, static_cast<u32>(sz), 1};
        if (block_descriptors.insert({IR::LocationDescriptor{desc_v}, bd}).second) {
            lf_map.Set(desc_v, ep);
        }
        // the file keeps no guest length: the block is taken to reach kCachedBlockReach bytes (see there)
        const auto range = boost::icl::discrete_interval<u64>::closed(pc, pc + kCachedBlockReach - 1);
        block_ranges.AddRange(range, desc);
        loaded++;
    }
    // Rebuild link sites (the slab holds every site in its unlinked form) and link callers to loaded blocks.
    if (!lazy) {
        patch_information.clear();
    }
    for (const auto& l : (lazy ? decltype(links){} : links)) {
        if (static_cast<u64>(l.site_off) + 10 > hdr.code_size || l.kind > PatchInformation::MOV_RCX) {
            continue;
        }
        CodePtr site = begin + l.site_off;
        patch_information.Add(IR::LocationDescriptor{l.target}, static_cast<PatchInformation::Kind>(l.kind), site);
    }
    if (!lazy && !std::getenv("X86SIM_A64_JITCACHE_NOLINK")) {
        code.EnableWriting();
        for (const auto& [desc, bd] : block_descriptors) {
            if (patch_information.count(desc)) {
                Patch(desc, bd.entrypoint);
                linked++;
            }
        }
        code.DisableWriting();
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr, "a64jitcache: %zu link sites, %zu target blocks linked, %s, fm calls patched %zu\n", links.size(),
                     linked, mapped ? "mapped" : "copied", fm_call_patched);
    }
    // First process with this layout: write the relocated, linked code for the next ones (ASLR off only; with ASLR
    // every process has its own layout), then map it over our private copy so this process shares it too.
    if (!mapped && !map_path.empty() && (personality(0xffffffff) & ADDR_NO_RANDOMIZE) && end_u64 > floor_u) {
        const std::string tmp = map_path + ".tmp." + std::to_string(getpid());
        const int wfd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (wfd >= 0) {
            const u64 len = end_u64 - floor_u;
            u64 done = 0;
            // x86Sim Speed 19: all-zero 64 KB pieces (slot headroom, ~40% of the image) become holes: a sparse file
            // that reads back the same
            constexpr u64 kPiece = 64 * 1024;
            static const u8 kZero[kPiece] = {};
            bool tail_hole = false;
            while (done < len) {
                const u64 want = std::min(kPiece, len - done);
                const u8* src = reinterpret_cast<const u8*>(floor_u) + done;
                if (want == kPiece && std::memcmp(src, kZero, kPiece) == 0) {
                    if (lseek(wfd, static_cast<off_t>(kPiece), SEEK_CUR) < 0) {
                        break;
                    }
                    done += kPiece;
                    tail_hole = true;
                    continue;
                }
                const ssize_t n = write(wfd, src, want);
                if (n <= 0) {
                    break;
                }
                done += static_cast<u64>(n);
                tail_hole = false;
            }
            if (done == len && tail_hole && ftruncate(wfd, static_cast<off_t>(len)) != 0) {
                done = 0;
            }
            close(wfd);
            // link, not rename: when processes with this layout start together, the first file stays and every one
            // maps it (a rename would leave the earlier ones on a deleted copy). The contents are identical.
            const bool published = done == len && (link(tmp.c_str(), map_path.c_str()) == 0 || errno == EEXIST);
            unlink(tmp.c_str());
            if (published) {
                const int mfd = open(map_path.c_str(), O_RDONLY | O_CLOEXEC);
                struct stat mst {};
                bool same = mfd >= 0 && end_ceil > ceil_u && fstat(mfd, &mst) == 0 && static_cast<u64>(mst.st_size) == len;
                if (same) {
                    // another process's file: it must hold exactly our bytes (the layout hash should guarantee it)
                    void* chk = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, mfd, 0);
                    same = chk != MAP_FAILED && std::memcmp(static_cast<const u8*>(chk) + (begin_u64 - floor_u), begin, hdr.code_size) == 0;
                    if (chk != MAP_FAILED) {
                        munmap(chk, len);
                    }
                    if (!same) {
                        std::fprintf(stderr, "a64jitcache: %s differs from this process's relocated code; not mapped\n", map_path.c_str());
                    }
                }
                if (same) {
                    // identical bytes: swapping the private pages for the file's is invisible to the code
                    MapImageRange(map_path, mfd, ceil_u, end_ceil, static_cast<off_t>(ceil_u - floor_u));
                }
                if (mfd >= 0) {
                    close(mfd);
                }
            }
        }
    }
    if (lazy) {
        PublishStaticIndex(map_path + ".idx", std::move(static_fm), std::move(static_cbs), fm_outside == 0);
    }
    ClearFastDispatchTable();
    if (!map_path.empty()) {
        SharePrelude(path, reinterpret_cast<u64>(code.getCode()), floor_u);
    }
    return loaded;
}

namespace {
constexpr char kIndexMagic[8] = {'A', '6', '4', 'I', 'D', 'X', '0', '2'};
struct IndexHeader {
    char magic[8];
    u64 n_blocks, n_links, n_fm, n_cbs;
    u64 complete;  // Speed 10: every fastmem site is in the static table (MapStaticIndex may skip the image parse)
};
}  // namespace

// Speed 7: the first process with a layout writes the static arrays to <map>.idx (published with link(), like the
// .map); every process maps the file shared and drops its private arrays when the contents match.
void A64EmitX64::PublishStaticIndex(const std::string& idx_path, std::vector<FastmemTable::StaticEntry> fm, std::vector<u64> cbs, bool complete) {
    static_image.dead.assign((static_image.n_blocks + 63) / 64, 0);
    static_image.live.assign((static_image.n_blocks + 63) / 64, 0);
    static_image.active = true;
    const u8* begin = static_image.code_begin;
    IndexHeader h{};
    std::memcpy(h.magic, kIndexMagic, 8);
    h.n_blocks = static_image.n_blocks;
    h.n_links = static_image.n_links;
    h.n_fm = fm.size();
    h.n_cbs = cbs.size();
    h.complete = complete;
    const size_t o_cbs = sizeof h, o_blocks = o_cbs + cbs.size() * 8, o_links = o_blocks + h.n_blocks * sizeof(StaticImage::Block),
                 o_fm = o_links + h.n_links * sizeof(StaticImage::Link), len = o_fm + fm.size() * sizeof(FastmemTable::StaticEntry);
    const auto same = [&](const u8* m) {
        return std::memcmp(m, &h, sizeof h) == 0 && std::memcmp(m + o_cbs, cbs.data(), cbs.size() * 8) == 0 &&
               std::memcmp(m + o_blocks, static_image.blocks, h.n_blocks * sizeof(StaticImage::Block)) == 0 &&
               std::memcmp(m + o_links, static_image.links, h.n_links * sizeof(StaticImage::Link)) == 0 &&
               std::memcmp(m + o_fm, fm.data(), fm.size() * sizeof(FastmemTable::StaticEntry)) == 0;
    };
    int fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0 && (personality(0xffffffff) & ADDR_NO_RANDOMIZE)) {
        const std::string tmp = idx_path + ".tmp." + std::to_string(getpid());
        if (FILE* w = std::fopen(tmp.c_str(), "wb")) {
            bool ok = std::fwrite(&h, sizeof h, 1, w) == 1;
            ok = ok && std::fwrite(cbs.data(), 8, cbs.size(), w) == cbs.size();
            ok = ok && std::fwrite(static_image.blocks, sizeof(StaticImage::Block), h.n_blocks, w) == h.n_blocks;
            ok = ok && std::fwrite(static_image.links, sizeof(StaticImage::Link), h.n_links, w) == h.n_links;
            ok = ok && std::fwrite(fm.data(), sizeof(FastmemTable::StaticEntry), fm.size(), w) == fm.size();
            ok = std::fclose(w) == 0 && ok;
            if (ok) {
                (void)link(tmp.c_str(), idx_path.c_str());
            }
            unlink(tmp.c_str());
        }
        fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    struct stat st {};
    void* m = MAP_FAILED;
    if (fd >= 0 && fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) == len) {
        m = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        ImageDontDump(m, len);
        if (m != MAP_FAILED && !same(static_cast<const u8*>(m))) {
            const u8* mm = static_cast<const u8*>(m);
            std::fprintf(stderr, "a64jitcache: %s differs from this process's index (hdr %d cbs %d blocks %d links %d fm %d); not mapped\n", idx_path.c_str(),
                         std::memcmp(mm, &h, sizeof h) != 0, std::memcmp(mm + o_cbs, cbs.data(), cbs.size() * 8) != 0,
                         std::memcmp(mm + o_blocks, static_image.blocks, h.n_blocks * sizeof(StaticImage::Block)) != 0,
                         std::memcmp(mm + o_links, static_image.links, h.n_links * sizeof(StaticImage::Link)) != 0,
                         std::memcmp(mm + o_fm, fm.data(), fm.size() * sizeof(FastmemTable::StaticEntry)) != 0);
            if (const char* d = std::getenv("X86SIM_A64_IDX_DUMP")) {
                if (FILE* w = std::fopen((std::string(d) + "/idx." + std::to_string(getpid())).c_str(), "wb")) {
                    std::fwrite(&h, sizeof h, 1, w);
                    std::fwrite(cbs.data(), 8, cbs.size(), w);
                    std::fwrite(static_image.blocks, sizeof(StaticImage::Block), h.n_blocks, w);
                    std::fwrite(static_image.links, sizeof(StaticImage::Link), h.n_links, w);
                    std::fwrite(fm.data(), sizeof(FastmemTable::StaticEntry), fm.size(), w);
                    std::fclose(w);
                }
            }
            munmap(m, len);
            m = MAP_FAILED;
        }
    }
    if (fd >= 0) {
        close(fd);
    }
    if (m != MAP_FAILED) {
        const u8* mb = static_cast<const u8*>(m);
        static_image.map = m;
        static_image.map_len = len;
        static_image.blocks = reinterpret_cast<const StaticImage::Block*>(mb + o_blocks);
        static_image.links = reinterpret_cast<const StaticImage::Link*>(mb + o_links);
        // (x = {} keeps the capacity)
        std::vector<StaticImage::Block>().swap(static_image.own_blocks);
        std::vector<StaticImage::Link>().swap(static_image.own_links);
        std::vector<FastmemTable::StaticEntry>().swap(static_fm_own);
        fastmem_patch_info.SetStatic(reinterpret_cast<u64>(begin), reinterpret_cast<const FastmemTable::StaticEntry*>(mb + o_fm), fm.size(), std::move(cbs));
    } else {
        static_fm_own = std::move(fm);
        fastmem_patch_info.SetStatic(reinterpret_cast<u64>(begin), static_fm_own.data(), static_fm_own.size(), std::move(cbs));
    }
    malloc_trim(0);
}

// Speed 10: adopt a published, complete .idx without the image parse (see LoadPersistentCache). The file was written
// by a process with this layout (the name's hash), so its callbacks and offsets hold here.
bool A64EmitX64::MapStaticIndex(const std::string& idx_path, u8* begin) {
    const int fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    IndexHeader h{};
    bool ok = fstat(fd, &st) == 0 && pread(fd, &h, sizeof h, 0) == static_cast<ssize_t>(sizeof h) &&
              std::memcmp(h.magic, kIndexMagic, 8) == 0 && h.complete == 1;
    const size_t o_cbs = sizeof h, o_blocks = o_cbs + h.n_cbs * 8, o_links = o_blocks + h.n_blocks * sizeof(StaticImage::Block),
                 o_fm = o_links + h.n_links * sizeof(StaticImage::Link), len = o_fm + h.n_fm * sizeof(FastmemTable::StaticEntry);
    ok = ok && static_cast<size_t>(st.st_size) == len;
    void* m = ok ? mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (m == MAP_FAILED) {
        return false;
    }
    ImageDontDump(m, len);
    const u8* mb = static_cast<const u8*>(m);
    static_image.Reset();
    static_groups.clear();  // Perf 1d
    static_image.code_begin = begin;
    static_image.map = m;
    static_image.map_len = len;
    static_image.blocks = reinterpret_cast<const StaticImage::Block*>(mb + o_blocks);
    static_image.n_blocks = h.n_blocks;
    static_image.links = reinterpret_cast<const StaticImage::Link*>(mb + o_links);
    static_image.n_links = h.n_links;
    static_image.dead.assign((h.n_blocks + 63) / 64, 0);
    static_image.live.assign((h.n_blocks + 63) / 64, 0);
    static_image.active = true;
    std::vector<u64> cbs(h.n_cbs);
    std::memcpy(cbs.data(), mb + o_cbs, h.n_cbs * 8);
    fastmem_patch_info.SetStatic(reinterpret_cast<u64>(begin), reinterpret_cast<const FastmemTable::StaticEntry*>(mb + o_fm), h.n_fm, std::move(cbs));
    return true;
}

std::string A64EmitX64::MemoryReport() const {
    const auto mb = [](double b) { return b / 1048576.0; };
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "block_descriptors %.1f (%zu) patch_information %.1f (%zu) block_ranges %.1f fastmem %.1f (%zu) "
                  "relocs %.1f lf_map %.1f sl_map %.1f static %zu blocks (%zu registered, %zu dead bits) %zu links %zu fm %s",
                  mb(block_descriptors.bucket_count() * (sizeof(IR::LocationDescriptor) + sizeof(BlockDescriptor) + 8)), block_descriptors.size(),
                  mb(patch_information.MemoryBytes()), patch_information.size(),
                  mb(block_ranges.MemoryBytes()),
                  mb(fastmem_patch_info.MemoryBytes()), fastmem_patch_info.size(),
                  mb(reloc_entries.capacity() * sizeof(RelocEntry)), mb(lf_map.MemoryBytes()), mb(sl_map.MemoryBytes()),
                  static_image.n_blocks, static_image.registered, static_image.dead.size() * 64, static_image.n_links,
                  fastmem_patch_info.static_size(), static_image.map ? "mapped" : (static_image.active ? "private" : "off"));
    // x86Sim RAM 3: fastmem faults (unchecked accesses with a tagged / out-of-range address, read-only pages)
    std::string r = buf;
    std::vector<std::pair<u64, u64>> top;
    for (const auto& [rip, n] : fault_sites) {
        top.emplace_back(n, rip);
    }
    std::sort(top.rbegin(), top.rend());
    r += fmt::format(" faults {} at {} sites, {} blocks checked", fastmem_faults, fault_sites.size(), checked_retranslations);
    for (size_t i = 0; i < top.size() && i < 4; i++) {
        u64 guest = 0;
        for (const auto& [loc, bd] : block_descriptors) {
            const u64 e = reinterpret_cast<u64>(bd.entrypoint);
            if (top[i].second >= e && top[i].second < e + bd.size) {
                guest = A64::LocationDescriptor{loc}.PC();
                break;
            }
        }
        r += fmt::format(" {:#x}x{} (block {:#x})", top[i].second, top[i].first, guest);
    }
    return r;
}

void A64EmitX64::ClearCache() {
    EmitX64::ClearCache();
    block_ranges.ClearCache();
    ClearFastDispatchTable();
    fastmem_patch_info.clear();
    fastmem_recompile_markers.clear();
    reloc_entries.clear();
}

bool A64EmitX64::InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges) {
    auto locations = block_ranges.InvalidateRanges(ranges);
    if (static_image.active) {
        // static blocks keep no guest length either: any whose start is within kCachedBlockReach before the range
        for (const auto& r : ranges) {
            const u64 first = boost::icl::first(r), last = boost::icl::last(r);
            if (last < first) {
                continue;
            }
            const u64 lo = first >= kCachedBlockReach - 1 ? first - (kCachedBlockReach - 1) : 0;
            const u64 hi = last;
            const StaticImage::Block key{lo, 0, 0};
            for (const auto* b = std::lower_bound(static_image.blocks, static_image.blocks + static_image.n_blocks, key, StaticImage::BlockLess);
                 b != static_image.blocks + static_image.n_blocks && StaticImage::Pc(b->desc) <= hi; b++) {
                if (!static_image.Dead(static_cast<size_t>(b - static_image.blocks))) {
                    locations.insert(IR::LocationDescriptor{b->desc});
                }
            }
        }
    }
    // X86SIM_A64_INVAL_DEBUG=<path prefix> (debug): blocks found per range invalidation, to <prefix>.<pid>
    if (static const bool dbg = std::getenv("X86SIM_A64_INVAL_DEBUG") != nullptr; dbg) {
        size_t known = 0;
        for (const auto& l : locations) known += block_descriptors.count(l);
        static FILE* df = std::fopen((std::string(std::getenv("X86SIM_A64_INVAL_DEBUG")) + "." + std::to_string(getpid())).c_str(), "a");
        if (df) {
            std::fprintf(df, "a64 invalidate: %zu ranges [%#llx..] -> %zu locations, %zu registered\n", ranges.iterative_size(),
                         ranges.empty() ? 0ull : static_cast<unsigned long long>(boost::icl::first(*ranges.begin())), locations.size(), known);
            std::fflush(df);
        }
    }
    if (locations.empty()) {
        return false;
    }
    InvalidateBasicBlocks(locations);
    return true;
}

namespace {
__attribute__((target("sse4.2"))) u64 FastDispatchCrc(u64 desc, u64 table) {
    return _mm_crc32_u64(desc, table);
}
}  // namespace

// Same slot as the emitted lookup: crc32(desc, table address) (SSE4.2) & mask, mask in bytes.
A64EmitX64::FastDispatchEntry* A64EmitX64::FastDispatchSlot(u64 location_descriptor) const {
    const u64 base = reinterpret_cast<u64>(fast_dispatch_table.data());
    u64 h = location_descriptor;
    if (code.HasHostFeature(HostFeature::SSE42)) {
        h = FastDispatchCrc(location_descriptor, base);
    }
    return reinterpret_cast<FastDispatchEntry*>(base + (static_cast<u32>(h) & static_cast<u32>(fast_dispatch_table_mask)));
}

bool A64EmitX64::GetBlockFillsFastDispatch() {
    // Speed 9: on by default (X86SIM_A64_GETBLOCK_FD=0 turns it off). Speed 7/8's cold-boot crashes with it were the
    // probe's torn 16-byte read (see FastDispatchLoad16). It changes the dispatcher's miss path (prelude size), so an
    // AOT image only loads in processes with the same setting.
    static const bool on = !(std::getenv("X86SIM_A64_GETBLOCK_FD") && std::atoi(std::getenv("X86SIM_A64_GETBLOCK_FD")) == 0);
    return on;
}

// x86Sim Speed 9: one 16-byte access each, in asm. clang compiled _mm_load_si128 + the two extracts into two 8-byte
// loads (key, then code): when another thread refilled the same slot in between, the probe matched location A's key
// and returned block B's code (X86SIM_A64_GETBLOCK_FD_VERIFY found swapped pairs; the guest jumped into the heap or
// got NULL back: the Speed 7/8 GetBlock probe crashes).
static inline __m128i FastDispatchLoad16(const void* p) {
    __m128i v;
    asm volatile("movdqa %1, %0" : "=x"(v) : "m"(*static_cast<const __m128i*>(p)));
    return v;
}

static inline void FastDispatchStore16(void* p, __m128i v) {
    asm volatile("movdqa %1, %0" : "=m"(*static_cast<__m128i*>(p)) : "x"(v) : "memory");
}

// Inv 162: 2-way partner slot in the same 32-byte half-cacheline (fast_dispatch_table is page-aligned and power-of-2).
static inline void* FastDispatchAltSlot(void* p) {
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(p) ^ 16u);
}

CodePtr A64EmitX64::FastDispatchProbe(u64 location_descriptor) const {
    FastDispatchEntry* s0 = FastDispatchSlot(location_descriptor);
    const __m128i v0 = FastDispatchLoad16(s0);
    if (~static_cast<u64>(_mm_cvtsi128_si64(v0)) == location_descriptor) {
        return reinterpret_cast<CodePtr>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(v0, v0)));
    }
    const __m128i v1 = FastDispatchLoad16(FastDispatchAltSlot(s0));
    if (~static_cast<u64>(_mm_cvtsi128_si64(v1)) == location_descriptor) {
        return reinterpret_cast<CodePtr>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(v1, v1)));
    }
    return nullptr;
}

void A64EmitX64::FastDispatchFill(u64 location_descriptor, CodePtr code_ptr) {
    FastDispatchEntry* s0 = FastDispatchSlot(location_descriptor);
    const __m128i nv = _mm_set_epi64x(static_cast<s64>(reinterpret_cast<u64>(code_ptr)), static_cast<s64>(~location_descriptor));
    const __m128i v0 = FastDispatchLoad16(s0);
    const u64 k0 = static_cast<u64>(_mm_cvtsi128_si64(v0));
    if (k0 != 0 && ~k0 != location_descriptor) {
        // Demote displaced way-0 entry into way-1 before updating way-0 (both remain valid live entries throughout).
        FastDispatchStore16(FastDispatchAltSlot(s0), v0);
    }
    FastDispatchStore16(s0, nv);
}

void A64EmitX64::ClearFastDispatchTable() {
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        return;
    }
    // x86Sim: keys are stored inverted (empty = all-zero bytes), so a clear drops the pages instead of writing 4 MB
    // per process; a concurrent reader sees either the old entry or zeros (a miss).
    madvise(fast_dispatch_table.data(), fast_dispatch_table_size * sizeof(FastDispatchEntry), MADV_DONTNEED);
}

void A64EmitX64::EmitPinnedStore() {
    for (int g = 0; g < 33; g++) {
        if (const auto p = PinnedHost(g)) {
            if (g == 32) {
                code.mov(dword[r15 + GuestRegOffset(g)], p->cvt32());
            } else {
                code.mov(qword[r15 + GuestRegOffset(g)], *p);
            }
        }
    }
}
void A64EmitX64::EmitPinnedLoad() {
    for (int g = 0; g < 33; g++) {
        if (const auto p = PinnedHost(g)) {
            if (g == 32) {
                code.mov(p->cvt32(), dword[r15 + GuestRegOffset(g)]);
            } else {
                code.mov(*p, qword[r15 + GuestRegOffset(g)]);
            }
        }
    }
}
void A64EmitX64::LoadGuestX(const Xbyak::Reg64& dst, int guest) {
    if (const auto p = PinnedHost(guest)) {
        code.mov(dst, *p);
    } else {
        code.mov(dst, qword[r15 + GuestRegOffset(guest)]);
    }
}
void A64EmitX64::StoreGuestX(int guest, const Xbyak::Reg64& src) {
    if (const auto p = PinnedHost(guest)) {
        code.mov(*p, src);
    } else {
        code.mov(qword[r15 + GuestRegOffset(guest)], src);
    }
}

void A64EmitX64::GenTerminalHandlers() {
    // PC ends up in rdx, location_descriptor ends up in rbx
    const auto calculate_location_descriptor = [this] {
        // This calculation has to match up with A64::LocationDescriptor::UniqueHash
        // TODO: Optimization is available here based on known state of fpcr.
        code.mov(rdx, qword[r15 + JSO(pc)]);
        code.mov(rcx, A64::LocationDescriptor::pc_mask);
        code.and_(rcx, rdx);
        code.mov(ebx, dword[r15 + JSO(fpcr)]);
        code.and_(ebx, A64::LocationDescriptor::fpcr_mask);
        code.shl(rbx, A64::LocationDescriptor::fpcr_shift);
        code.or_(rbx, rcx);
    };

    Xbyak::Label fast_dispatch_cache_miss, rsb_cache_miss;

    code.align();
    terminal_handler_pop_rsb_hint = code.getCurr<const void*>();
    calculate_location_descriptor();
    Xbyak::Label rsb_gen_stale;
    if (conf.shared_translations && conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        EmitLoadInvalidateGen(rcx);
        code.cmp(rcx, qword[r15 + JSO(rsb_gen)]);
        code.jne(rsb_gen_stale, code.T_NEAR);
    }
    code.mov(eax, dword[r15 + JSO(rsb_ptr)]);
    code.sub(eax, 1);
    code.and_(eax, u32(A64JitState::RSBPtrMask));
    code.mov(dword[r15 + JSO(rsb_ptr)], eax);
    code.cmp(rbx, qword[r15 + JSO(rsb_location_descriptors) + rax * sizeof(u64)]);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jne(rsb_cache_miss, code.T_NEAR);
    } else {
        code.jne(code.GetReturnFromRunCodeAddress());
    }
    code.mov(rax, qword[r15 + JSO(rsb_codeptrs) + rax * sizeof(u64)]);
    code.jmp(rax);
    if (conf.shared_translations && conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        // a newer invalidation: forget every entry (ResetRSB), take this generation, dispatch this return normally
        code.L(rsb_gen_stale);
        code.mov(qword[r15 + JSO(rsb_gen)], rcx);
        code.mov(rax, u64(0xFFFFFFFFFFFFFFFFull));
        for (size_t i = 0; i < A64JitState::RSBSize; i++) {
            code.mov(qword[r15 + JSO(rsb_location_descriptors) + i * sizeof(u64)], rax);
        }
        code.jmp(rsb_cache_miss, code.T_NEAR);
    }
    PerfMapRegister(terminal_handler_pop_rsb_hint, code.getCurr(), "a64_terminal_handler_pop_rsb_hint");

    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.align();
        terminal_handler_fast_dispatch_hint = code.getCurr<const void*>();
        calculate_location_descriptor();
        code.L(rsb_cache_miss);
        // Prelude (before GetCodeBegin): not in the persistent slab; no reloc entry needed.
        code.mov(rsi, reinterpret_cast<u64>(fast_dispatch_table.data()));  // Perf 14: not r12 (pinned)
        code.mov(rdx, rbx);
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.crc32(rdx, rsi);
        }
        code.and_(edx, fast_dispatch_table_mask);
        code.lea(rdx, ptr[rsi + rdx]);
        if (conf.shared_translations) {
            // Entries are read and written as one aligned 16-byte access (atomic on AVX-capable x86): another
            // thread may be replacing the entry. xmm0/xmm1 are dead between blocks.
            // Inv 162: 2-way probe within the same 32-byte half-cacheline (rdx and rdx ^ 16) eliminates 2-block ping-pong.
            Xbyak::Label way1_check, shared_miss;
            code.movdqa(xmm0, xword[rdx]);
            code.movq(rax, xmm0);
            code.not_(rax);
            code.cmp(rbx, rax);
            code.jne(way1_check);
            code.pextrq(rax, xmm0, 1);
            code.jmp(rax);
            code.L(way1_check);
            code.xor_(rdx, static_cast<u32>(sizeof(FastDispatchEntry)));
            code.movdqa(xmm0, xword[rdx]);
            code.movq(rax, xmm0);
            code.not_(rax);
            code.cmp(rbx, rax);
            code.jne(shared_miss);
            code.pextrq(rax, xmm0, 1);
            code.jmp(rax);
            code.L(shared_miss);
            if (!GetBlockFillsFastDispatch()) {
                code.xor_(rdx, static_cast<u32>(sizeof(FastDispatchEntry)));
                code.push(rdx);  // Perf 14: rdx (the entry) is caller-saved; rbp is a pinned guest register
                code.sub(rsp, 8);
            }
            code.LookupBlock();
            if (!GetBlockFillsFastDispatch()) {
                code.add(rsp, 8);
                code.pop(rdx);
            }
            // Speed 8: GetBlock fills the entry, with the shared mutex held; a store here after LookupBlock could put
            // back a block that another thread invalidated meanwhile.
            if (!GetBlockFillsFastDispatch()) {
                code.not_(rbx);
                code.movq(xmm0, rbx);
                code.not_(rbx);
                code.movq(xmm1, rax);
                code.punpcklqdq(xmm0, xmm1);
                code.movdqa(xword[rdx], xmm0);
            }
            code.jmp(rax);
        }
        code.mov(rax, qword[rdx + offsetof(FastDispatchEntry, location_descriptor)]);
        code.not_(rax);
        code.cmp(rbx, rax);
        code.jne(fast_dispatch_cache_miss);
        code.jmp(ptr[rdx + offsetof(FastDispatchEntry, code_ptr)]);
        code.L(fast_dispatch_cache_miss);
        code.not_(rbx);
        code.mov(qword[rdx + offsetof(FastDispatchEntry, location_descriptor)], rbx);
        code.not_(rbx);
        code.push(rdx);
        code.sub(rsp, 8);
        code.LookupBlock();
        code.add(rsp, 8);
        code.pop(rdx);
        code.mov(ptr[rdx + offsetof(FastDispatchEntry, code_ptr)], rax);
        code.jmp(rax);
        PerfMapRegister(terminal_handler_fast_dispatch_hint, code.getCurr(), "a64_terminal_handler_fast_dispatch_hint");

        if (conf.shared_translations) {
            code.align();
            blr_ic_flush_stub = code.getCurr<const void*>();
            // Inv 173 (H2-3b): preserves rbx (target LocationDescriptor) & rcx (new invalidate_gen);
            // clobbers rax, rdx, rsi. Updates blr_ic_gen = rcx and invalidates all 256 blr_site_ic slots.
            code.mov(qword[r15 + JSO(blr_ic_gen)], rcx);
            code.mov(rax, u64(0xFFFFFFFFFFFFFFFFull));
            code.lea(rdx, ptr[r15 + JSO(blr_site_ic)]);
            code.mov(esi, static_cast<u32>(A64JitState::BlrSiteICSize));
            Xbyak::Label flush_loop;
            code.L(flush_loop);
            code.mov(qword[rdx], rax);
            code.add(rdx, static_cast<u32>(sizeof(A64JitState::BlrSiteICEntry)));
            code.sub(esi, 1);
            code.jnz(flush_loop);
            code.ret();
            PerfMapRegister(blr_ic_flush_stub, code.getCurr(), "a64_blr_ic_flush_stub");
        }

        code.align();
        fast_dispatch_table_lookup = code.getCurr<FastDispatchEntry& (*)(u64)>();
        code.mov(code.ABI_PARAM2, reinterpret_cast<u64>(fast_dispatch_table.data()));
        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.crc32(code.ABI_PARAM1, code.ABI_PARAM2);
        }
        code.and_(code.ABI_PARAM1.cvt32(), fast_dispatch_table_mask);
        code.lea(code.ABI_RETURN, code.ptr[code.ABI_PARAM2 + code.ABI_PARAM1]);
        code.ret();
        PerfMapRegister(fast_dispatch_table_lookup, code.getCurr(), "a64_fast_dispatch_table_lookup");
    }

    // x86Sim Load 1: the tails of shared (AOT image) link sites. An unlinked site is `mov rax, pc` (its patchable head)
    // then one jcc/jmp here; these store rax as the guest PC and go on to the fast dispatch probe or out of the run
    // loop. The `mov [r15 + pc], rax` was 7 bytes in every exit, dead once linked (~a fifth of the bytes of hot code
    // lines with the alignment padding), in the image code the AOT slab cannot fit all of.
    code.align();
    terminal_handler_store_pc_return = code.getCurr<const void*>();
    code.mov(qword[r15 + JSO(pc)], rax);
    code.jmp(code.GetReturnFromRunCodeAddress());
    terminal_handler_store_pc_dispatch = code.getCurr<const void*>();
    code.mov(qword[r15 + JSO(pc)], rax);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch) && terminal_handler_fast_dispatch_hint) {
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else {
        code.jmp(code.GetReturnFromRunCodeAddress());
    }
}

void A64EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }

    EmitX64::EmitPushRSB(ctx, inst);
}

void A64EmitX64::EmitA64SetCheckBit(A64EmitContext& ctx, IR::Inst* inst) {
    if (ctx.GetCheckBitFlag(inst) != EmitContext::CheckBitFlag::None) {
        return;  // Inv 171/172 (F1-P0-1/H2-1): live ZF/CF holds check bit directly for EmitTerminalImpl(CheckBit)
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg8 to_store = ctx.reg_alloc.UseGpr(args[0]).cvt8();
    code.mov(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], to_store);
}

// x86Sim: tiered translation (UserConfig::interpret_threshold): the code GetBlock hands out for a block that runs in the
// interpreter. Entered like a block (from the dispatcher, whose stack layout it keeps), it stores the pinned guest
// registers and NZCV (Perf 14) to the JIT state, calls fn (the interpreter, on the JIT state), loads them back and
// returns to the dispatcher, which looks up the PC the interpreter stopped at. It is in no block map: nothing links to it.
CodePtr A64EmitX64::EmitInterpStub(const void* fn) {
    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };
    code.align();
    const CodePtr entry = code.getCurr<CodePtr>();
    const auto pinned = [&](bool store) {
        for (size_t i = 0; i < 4; i++) {
            const int g = conf.pinned_regs[i];
            if (g < 0) continue;
            const Xbyak::Reg64 h = i == 0 ? code.r12 : i == 1 ? code.r13 : i == 2 ? code.r14 : code.rbp;
            if (g == 32) {
                if (store) code.mov(dword[r15 + JSO(cpsr_nzcv)], h.cvt32());
                else code.mov(h.cvt32(), dword[r15 + JSO(cpsr_nzcv)]);
            } else {
                const auto at = qword[r15 + (g == 31 ? JSO(sp) : JSO(reg) + 8 * g)];
                if (store) code.mov(at, h);
                else code.mov(h, at);
            }
        }
    };
    pinned(true);
    code.mov(rax, reinterpret_cast<u64>(fn));
    code.call(rax);
    pinned(false);
    code.jmp(code.GetReturnFromRunCodeAddress(), code.T_NEAR);
    return entry;
}

// x86Sim: side exits (TranslationOptions::max_side_exits). The taken path is the target's link, as a LinkBlock
// terminal emits it (patchable, with the halt check of a backward link); it may clobber anything, since the block is
// left there. The path not taken jumps over it and keeps every register: RAX, EmitCond's and the link's scratch, is
// reserved first so no live value is in it.
void A64EmitX64::EmitSideExitLink(A64EmitContext& ctx, IR::LocationDescriptor target) {
    host_flags_mode = HostFlagsMode::None;
    host_check_bit_flag = EmitContext::CheckBitFlag::None;
    host_rbx_holds_pc = false;
    EmitTerminal(IR::Term::LinkBlock{target}, ctx.Location().SetSingleStepping(false), false);
}

void A64EmitX64::EmitA64SideExitIf(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const IR::Cond cond = args[0].GetImmediateCond();
    const IR::LocationDescriptor target{args[1].GetImmediateU64()};
    ASSERT(cond != IR::Cond::AL && cond != IR::Cond::NV);
    const bool live_cond_ok =
        (host_flags_mode == HostFlagsMode::IntegerNZCV && cond != IR::Cond::HI && cond != IR::Cond::LS) ||
        (host_flags_mode == HostFlagsMode::FloatCompare && IsFloatCompareLiveCond(cond));
    if (!live_cond_ok) {
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);  // EmitCondTo loads NZCV into eax when live flags unavailable
    }
    // Inv 171 (F1-P0-2): emit the taken link stub out-of-line in deferred_emits so the hot
    // fallthrough path executes straight-line with zero taken jumps over cold link code.
    SharedLabel exit = GenSharedLabel();
    EmitCondTo(cond, *exit);
    ctx.deferred_emits.emplace_back([this, &ctx, exit, target] {
        code.L(*exit);
        EmitSideExitLink(ctx, target);
    });
}

void A64EmitX64::EmitA64SideExitIfBit(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool when = args[1].GetImmediateU1();
    const IR::LocationDescriptor target{args[2].GetImmediateU64()};
    const auto cbf = side_exit_bit_flag;
    if (ctx.GetCheckBitFlag(inst) == EmitContext::CheckBitFlag::None) {
        const Xbyak::Reg8 bit = ctx.reg_alloc.UseGpr(args[0]).cvt8();  // (movs at most: the flags survive)
        if (cbf == EmitContext::CheckBitFlag::None) {
            code.test(bit, bit);
        }
    }
    SharedLabel exit = GenSharedLabel();
    switch (cbf) {
    case EmitContext::CheckBitFlag::ZfIsOne:
        if (when) {
            code.jz(*exit, code.T_NEAR);
        } else {
            code.jnz(*exit, code.T_NEAR);
        }
        break;
    case EmitContext::CheckBitFlag::ZfIsZero:
    case EmitContext::CheckBitFlag::None:
        if (when) {
            code.jnz(*exit, code.T_NEAR);
        } else {
            code.jz(*exit, code.T_NEAR);
        }
        break;
    case EmitContext::CheckBitFlag::CfIsOne:
        if (when) {
            code.jc(*exit, code.T_NEAR);
        } else {
            code.jnc(*exit, code.T_NEAR);
        }
        break;
    }
    ctx.deferred_emits.emplace_back([this, &ctx, exit, target] {
        code.L(*exit);
        EmitSideExitLink(ctx, target);
    });
}

void A64EmitX64::EmitA64GetCFlag(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    if (nzcv_pinned) {
        code.mov(result, *nzcv_pinned);
    } else {
        code.mov(result, dword[r15 + JSO(cpsr_nzcv)]);
    }
    code.shr(result, NZCV::x64_c_flag_bit);
    code.and_(result, 1);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.ScratchGpr().cvt32();

    if (nzcv_pinned) {
        code.mov(nzcv_raw, *nzcv_pinned);
    } else {
        code.mov(nzcv_raw, dword[r15 + JSO(cpsr_nzcv)]);
    }

    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pext(nzcv_raw, nzcv_raw, tmp);
        code.shl(nzcv_raw, 28);
    } else {
        code.and_(nzcv_raw, NZCV::x64_mask);
        code.imul(nzcv_raw, nzcv_raw, NZCV::from_x64_multiplier);
        code.and_(nzcv_raw, NZCV::arm_mask);
    }

    ctx.reg_alloc.DefineValue(inst, nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();

    code.shr(nzcv_raw, 28);
    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv_raw, nzcv_raw, tmp);
    } else {
        code.imul(nzcv_raw, nzcv_raw, NZCV::to_x64_multiplier);
        code.and_(nzcv_raw, NZCV::x64_mask);
    }
    if (nzcv_pinned) {
        code.mov(*nzcv_pinned, nzcv_raw);
    } else {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], nzcv_raw);
    }
}

void A64EmitX64::EmitA64SetNZCV(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 to_store = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();
    if (nzcv_pinned) {
        code.mov(*nzcv_pinned, to_store);
    } else {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], to_store);
    }
}

void A64EmitX64::EmitA64GetW(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        code.mov(result, p->cvt32());
        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    code.mov(result, dword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetX(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        code.mov(result, *p);
        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    code.mov(result, qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetS(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movd(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetD(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movq(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetQ(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movaps(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetSP(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (const auto p = PinnedHost(31)) {
        code.mov(result, *p);
        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }
    code.mov(result, qword[r15 + JSO(sp)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, dword[r15 + JSO(fpcr)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

static u32 GetFPSRImpl(A64JitState* jit_state) {
    return jit_state->GetFpsr();
}

void A64EmitX64::EmitA64GetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.stmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
    code.CallFunction(GetFPSRImpl);
}

static bool IsKnownZeroExtended32(const IR::Inst* inst) {
    if (!inst) {
        return false;
    }
    switch (inst->GetOpcode()) {
    case IR::Opcode::A64GetW:
    case IR::Opcode::A64ReadMemory8:
    case IR::Opcode::A64ReadMemory16:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::Add32:
    case IR::Opcode::Sub32:
    case IR::Opcode::Mul32:
    case IR::Opcode::And32:
    case IR::Opcode::Or32:
    case IR::Opcode::Eor32:
    case IR::Opcode::AndNot32:
    case IR::Opcode::LogicalShiftLeft32:
    case IR::Opcode::LogicalShiftRight32:
    case IR::Opcode::ArithmeticShiftRight32:
    case IR::Opcode::RotateRight32:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::ConditionalSelect32:
        return true;
    default:
        return false;
    }
}

void A64EmitX64::EmitA64SetW(A64EmitContext& ctx, IR::Inst* inst) {
    if (ctx.IsNoopSet(inst)) {
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const auto dop = ctx.GetDirectOps(inst).op0;
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        if (dop.kind == EmitContext::DirectOpKind::Pinned) {
            code.mov(p->cvt32(), dop.pinned_reg.cvt32());
        } else if (dop.kind == EmitContext::DirectOpKind::GuestMem) {
            code.mov(p->cvt32(), dword[r15 + dop.guest_r15_off]);
        } else if (args[1].IsImmediate()) {
            code.mov(p->cvt32(), static_cast<u32>(args[1].GetImmediateU64()));
        } else {
            code.mov(p->cvt32(), ctx.reg_alloc.UseGpr(args[1]).cvt32());
        }
        return;
    }
    const auto addr = qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (!args[1].IsImmediate() && IsKnownZeroExtended32(inst->GetArg(1).GetInst())) {
        // Inv 174 (J2): 32-bit x64 producers already zero-extend bits [63:32]; avoid UseScratchGpr copy + mov r32, r32.
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[1]);
        code.mov(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseScratchGpr(args[1]);
        code.mov(to_store.cvt32(), to_store.cvt32());
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64SetX(A64EmitContext& ctx, IR::Inst* inst) {
    if (ctx.IsNoopSet(inst)) {
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const auto dop = ctx.GetDirectOps(inst).op0;
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        if (const auto delta = ctx.GetPinnedAddImm(inst)) {
            if (*delta != 0) {
                code.lea(*p, *delta > 0 ? ptr[*p + static_cast<size_t>(*delta)]
                                        : ptr[*p - static_cast<size_t>(-static_cast<s64>(*delta))]);
            }
            return;
        }
        if (dop.kind == EmitContext::DirectOpKind::Pinned) {
            if (p->getIdx() != dop.pinned_reg.getIdx()) {
                code.mov(*p, dop.pinned_reg);
            }
        } else if (dop.kind == EmitContext::DirectOpKind::GuestMem) {
            code.mov(*p, qword[r15 + dop.guest_r15_off]);
        } else if (args[1].IsImmediate()) {
            code.mov(*p, args[1].GetImmediateU64());
        } else if (args[1].IsInXmm()) {
            code.movq(*p, ctx.reg_alloc.UseXmm(args[1]));
        } else {
            code.mov(*p, ctx.reg_alloc.UseGpr(args[1]));
        }
        return;
    }
    const auto addr = qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (dop.kind == EmitContext::DirectOpKind::Pinned) {
        code.mov(addr, dop.pinned_reg);
    } else if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (args[1].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[1]);
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64SetS(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();
    // TODO: Optimize
    code.pxor(tmp, tmp);
    code.movss(tmp, to_store);
    code.movaps(addr, tmp);
}

void A64EmitX64::EmitA64SetD(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseScratchXmm(args[1]);
    code.movq(to_store, to_store);  // TODO: Remove when able
    code.movaps(addr, to_store);
}

void A64EmitX64::EmitA64SetQ(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    code.movaps(addr, to_store);
}

void A64EmitX64::EmitA64SetSP(A64EmitContext& ctx, IR::Inst* inst) {
    if (ctx.IsNoopSet(inst)) {
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const auto dop = ctx.GetDirectOps(inst).op0;
    if (const auto p = PinnedHost(31)) {
        if (const auto delta = ctx.GetPinnedAddImm(inst)) {
            if (*delta != 0) {
                code.lea(*p, *delta > 0 ? ptr[*p + static_cast<size_t>(*delta)]
                                        : ptr[*p - static_cast<size_t>(-static_cast<s64>(*delta))]);
            }
            return;
        }
        if (dop.kind == EmitContext::DirectOpKind::Pinned) {
            if (p->getIdx() != dop.pinned_reg.getIdx()) {
                code.mov(*p, dop.pinned_reg);
            }
        } else if (dop.kind == EmitContext::DirectOpKind::GuestMem) {
            code.mov(*p, qword[r15 + dop.guest_r15_off]);
        } else if (args[0].IsImmediate()) {
            code.mov(*p, args[0].GetImmediateU64());
        } else if (args[0].IsInXmm()) {
            code.movq(*p, ctx.reg_alloc.UseXmm(args[0]));
        } else {
            code.mov(*p, ctx.reg_alloc.UseGpr(args[0]));
        }
        return;
    }
    const auto addr = qword[r15 + JSO(sp)];
    if (dop.kind == EmitContext::DirectOpKind::Pinned) {
        code.mov(addr, dop.pinned_reg);
    } else if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
    }
}

static void SetFPCRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpcr(value);
}

void A64EmitX64::EmitA64SetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.CallFunction(SetFPCRImpl);
    code.ldmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
}

static void SetFPSRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpsr(value);
}

void A64EmitX64::EmitA64SetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.CallFunction(SetFPSRImpl);
    code.ldmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
}

void A64EmitX64::EmitA64SetPC(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const auto addr = qword[r15 + JSO(pc)];
    const auto dop = ctx.GetDirectOps(inst).op0;
    if (dop.kind == EmitContext::DirectOpKind::Pinned) {
        if (set_pc_feeds_terminal) {
            ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
            code.mov(rbx, dop.pinned_reg);
            code.mov(addr, rbx);
            host_rbx_holds_pc = true;
        } else {
            code.mov(addr, dop.pinned_reg);
        }
        return;
    }
    if (dop.kind == EmitContext::DirectOpKind::GuestMem) {
        if (set_pc_feeds_terminal) {
            ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
            code.mov(rbx, qword[r15 + dop.guest_r15_off]);
            code.mov(addr, rbx);
            host_rbx_holds_pc = true;
        } else {
            const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();
            code.mov(tmp, qword[r15 + dop.guest_r15_off]);
            code.mov(addr, tmp);
        }
        return;
    }
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
        if (set_pc_feeds_terminal) {
            if (to_store != rbx) {
                ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
                code.mov(rbx, to_store);
            }
            host_rbx_holds_pc = true;
        }
    }
}

void A64EmitX64::EmitA64CallSupervisor(A64EmitContext& ctx, IR::Inst* inst) {
    const bool had_host_call = ctx.has_host_call;
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u32 imm = args[0].GetImmediateU32();
    // x86Sim Perf 8: a virtual call (see UserConfig::persist_svc_lo) keeps the block persistable
    if (const u64 pc = ctx.Location().PC(); conf.persist_svc_hi && pc >= conf.persist_svc_lo && pc < conf.persist_svc_hi) {
        struct MemberFunctionPointer {
            u64 ptr;  // 1 + vtable offset for a virtual function
            u64 adj;
        };
        const auto mfp = mcl::bit_cast<MemberFunctionPointer>(&A64::UserCallbacks::CallSVC);
        if ((mfp.ptr & 1) && mfp.adj == 0) {
            EmitPinnedStore();
            EmitMovAbs64(code.ABI_PARAM1, reinterpret_cast<u64>(conf.callbacks), RelocKind::CallbackThis);
            code.mov(code.ABI_PARAM2.cvt32(), imm);
            code.mov(rax, qword[code.ABI_PARAM1]);
            code.call(qword[rax + static_cast<u32>(mfp.ptr - 1)]);
            EmitPinnedLoad();
            code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
            ctx.has_host_call = had_host_call;
            return;
        }
    }
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::CallSVC>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], imm);
    });
    EmitPinnedLoad();
    // The kernel would have to execute ERET to get here, which would clear exclusive state.
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    // x86Sim: no PC=X30 rewrite here. The old one fired after every svc, including svcs not followed by a ret
    // (it skipped their code); that broke boot. Optional skip-ret lives in GuestThread::CallSVC.
}

void A64EmitX64::EmitA64ExceptionRaised(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate() && args[1].IsImmediate());
    const u64 pc = args[0].GetImmediateU64();
    const u64 exception = args[1].GetImmediateU64();
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::ExceptionRaised>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], pc);
        code.mov(param[1], exception);
    });
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64DataCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[1], args[2]);
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::DataCacheOperationRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64InstructionCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[0], args[1]);
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::InstructionCacheOperationRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64DataSynchronizationBarrier(A64EmitContext&, IR::Inst*) {
    code.mfence();
    code.lfence();
}

void A64EmitX64::EmitA64DataMemoryBarrier(A64EmitContext&, IR::Inst*) {
    // x86Sim Inv 169: lock add dword[rsp], 0 is a full x86-64 Store-Load memory barrier on a
    // thread-private L1D-hot stack slot (~2x faster than mfence on Xeon & Zen 3).
    code.lock();
    code.add(dword[rsp], 0);
}

void A64EmitX64::EmitA64InstructionSynchronizationBarrier(A64EmitContext& ctx, IR::Inst*) {
    if (!conf.hook_isb) {
        return;
    }

    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr);
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::InstructionSynchronizationBarrierRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64GetCNTFRQ(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.cntfrq_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetCNTPCT(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst);
    if (!conf.wall_clock_cntpct) {
        code.UpdateTicks();
    }
    Devirtualize<&A64::UserCallbacks::GetCNTPCT>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64GetCTR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.ctr_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetDCZID(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.dczid_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.shared_translations) {
        code.mov(result, qword[r15 + JSO(tpidr_el0_ptr)]);
        code.mov(result, qword[result]);
    } else if (conf.tpidr_el0) {
        code.mov(result, u64(conf.tpidr_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDRRO(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.shared_translations) {
        code.mov(result, qword[r15 + JSO(tpidrro_el0_val)]);
    } else if (conf.tpidrro_el0) {
        code.mov(result, u64(conf.tpidrro_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64SetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(args[0]);
    const Xbyak::Reg64 addr = ctx.reg_alloc.ScratchGpr();
    if (conf.shared_translations) {
        code.mov(addr, qword[r15 + JSO(tpidr_el0_ptr)]);
        code.mov(qword[addr], value);
    } else if (conf.tpidr_el0) {
        code.mov(addr, u64(conf.tpidr_el0));
        code.mov(qword[addr], value);
    }
}

std::string A64EmitX64::LocationDescriptorToFriendlyName(const IR::LocationDescriptor& ir_descriptor) const {
    const A64::LocationDescriptor descriptor{ir_descriptor};
    return fmt::format("a64_{:016X}_fpcr{:08X}",
                       descriptor.PC(),
                       descriptor.FPCR().Value());
}

void A64EmitX64::EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor, bool) {
    code.SwitchMxcsrOnExit();
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::InterpreterFallback>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], param[0]);
        code.mov(param[1].cvt32(), terminal.num_instructions);
    });
    EmitPinnedLoad();  // the interpreter wrote the JitState
    code.ReturnFromRunCode(true);  // TODO: Check cycles
}

void A64EmitX64::EmitTerminalImpl(IR::Term::ReturnToDispatch, IR::LocationDescriptor, bool) {
    code.ReturnFromRunCode();
}

void A64EmitX64::EmitObjcCallSiteIC(IR::LocationDescriptor initial_location, bool is_super2) {
    // x86Sim Inv 165/167: per-call-site monomorphic ObjC IC with a private indirect `jmp` (BTB entry)
    // backed by L1D-resident A64JitState::objc_site_ic[512] for both _objc_msgSend and
    // _objc_msgSendSuper2. Validates cls, *(cls+0x10) cache_word, live bucket->sel, live
    // bucket->imp, and *invalidate_gen_ptr — 100% swizzle, cache-erase, and JIT-invalidation safe,
    // zero code patching, 100% shared-AOT persistable.
    const u64 caller_pc = A64::LocationDescriptor{initial_location}.PC();
    const u32 site_idx = static_cast<u32>(((caller_pc >> 2) ^ (caller_pc >> 11)) & (A64JitState::ObjcSiteICSize - 1));
    const std::ptrdiff_t ic_off = JSO(objc_site_ic) + static_cast<std::ptrdiff_t>(site_idx * sizeof(A64JitState::ObjcSiteICEntry));
    constexpr auto Near = Xbyak::CodeGenerator::T_NEAR;
    Xbyak::Label ic_miss, nil_fast_ret;

    if (is_super2) {
        LoadGuestX(rax, 0);                                  // x0 = struct objc_super*
        code.test(rax, rax);
        code.jz(ic_miss, Near);
        code.and_(rax, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(r9, qword[rax]);                            // super->receiver (stored only on IC hit!)
        code.mov(rdx, qword[rax + 8]);                       // cur_cls = super->super_class
        code.test(rdx, rdx);
        code.jz(ic_miss, Near);
        code.and_(rdx, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(rdx, qword[rdx + 8]);                       // super_cls = cur_cls->superclass
        code.test(rdx, rdx);
        code.jz(ic_miss, Near);
    } else {
        LoadGuestX(rax, 0);                                  // x0 = obj (respects pinned_regs!)
        code.test(rax, rax);
        code.jz(nil_fast_ret, Near);                         // nil -> fast return without IC eviction!
        code.js(ic_miss, Near);                              // tagged -> shared stub
        code.and_(rax, qword[r15 + JSO(const_tbi_mask)]);
        code.mov(rdx, qword[rax]);                           // raw isa
        code.and_(rdx, qword[r15 + JSO(const_msgsend_isa_mask)]);
        code.jz(ic_miss, Near);                              // null cls guard
    }
    code.cmp(rdx, qword[r15 + ic_off + offsetof(A64JitState::ObjcSiteICEntry, cls)]);
    code.jne(ic_miss, Near);
    code.mov(rax, qword[rdx + 0x10]);                        // live *(cls + 0x10)
    code.cmp(rax, qword[r15 + ic_off + offsetof(A64JitState::ObjcSiteICEntry, cache_word)]);
    code.jne(ic_miss, Near);                                 // buckets moved/reallocated
    code.mov(r8, qword[r15 + ic_off + offsetof(A64JitState::ObjcSiteICEntry, bucket_ptr)]);
    LoadGuestX(rcx, 1);                                      // x1 = sel (respects pinned_regs!)
    code.cmp(rcx, qword[r8 + 8]);                            // live bucket->sel == sel (catches eraseNolock!)
    code.jne(ic_miss, Near);
    code.mov(rax, qword[r8]);                                // live bucket->imp
    code.cmp(rax, qword[r15 + ic_off + offsetof(A64JitState::ObjcSiteICEntry, stored_imp)]);
    code.jne(ic_miss, Near);                                 // catches in-place swizzle
    EmitLoadInvalidateGen(rcx);
    code.cmp(rcx, qword[r15 + ic_off + offsetof(A64JitState::ObjcSiteICEntry, gen)]);
    code.jne(ic_miss, Near);                                 // catches JIT invalidation per-entry without 32 KiB flush
    if (is_super2) {
        StoreGuestX(0, r9);                                  // x0 = super->receiver
    }
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    code.mov(rax, qword[r15 + ic_off + offsetof(A64JitState::ObjcSiteICEntry, host_ep)]);
    code.jmp(rax);                                           // call-site private BTB jump!

    if (!is_super2) {
        code.L(nil_fast_ret);
        // Match Apple nil msgSend: x0=0, x1=0, v0..v3=0, return to LR (rax is already 0)
        StoreGuestX(0, rax);
        StoreGuestX(1, rax);
        code.pxor(xmm0, xmm0);
        for (size_t i = 0; i < 4; i++) {
            code.movups(xword[r15 + JSO(vec) + sizeof(u64) * 2 * i], xmm0);
        }
        LoadGuestX(rax, 30);
        code.mov(qword[r15 + JSO(pc)], rax);
        code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.jmp(terminal_handler_pop_rsb_hint);
        } else {
            code.jmp(terminal_handler_fast_dispatch_hint);
        }
    }

    code.L(ic_miss);
    code.mov(dword[r15 + JSO(objc_site_miss_idx)], site_idx);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    // x86Sim Perf 9: a forward link (target above this block's start) skips the halt check. Any cycle of direct
    // links has a link whose target is at or below its block's start, and that one still checks, so a thread in a
    // loop still sees HaltExecution (indirect branches never checked). X86SIM_A64_HALT_ALL=1 via conf: every link.
    if (!conf.enable_cycle_counting && !conf.halt_check_all_links && !is_single_step &&
        conf.HasOptimization(OptimizationFlag::BlockLinking) &&
        A64::LocationDescriptor{terminal.next}.PC() > A64::LocationDescriptor{initial_location}.PC()) {
        EmitTerminalImpl(IR::Term::LinkBlockFast{terminal.next}, initial_location, is_single_step);
        return;
    }
    if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ReturnFromRunCode();
        return;
    }

    const u64 target_pc = A64::LocationDescriptor{terminal.next}.PC();
    const bool is_msgsend = conf.inline_objc_msgsend != 0 && target_pc == conf.inline_objc_msgsend;
    const bool is_super2 = conf.inline_objc_msgsend_super2 != 0 && target_pc == conf.inline_objc_msgsend_super2;
    const bool use_objc_ic =
        !conf.enable_cycle_counting && (is_msgsend || is_super2) && conf.shared_translations &&
        InlineFastDispatch() && !conf.inline_objc_hit_counter && !conf.inline_objc_miss_counter &&
        A64::LocationDescriptor{terminal.next}.FPCR().Value() == 0;
    if (use_objc_ic) {
        Xbyak::Label halt_exit;
        code.cmp(dword[r15 + JSO(halt_reason)], 0);
        code.jne(halt_exit, Xbyak::CodeGenerator::T_NEAR);
        EmitObjcCallSiteIC(initial_location, is_super2);
        if (conf.shared_translations) {
            code.align(8);
        }
        patch_information.Add(terminal.next, PatchInformation::JMP, code.getCurr());
        if (const auto next_bb = GetBasicBlock(terminal.next)) {
            EmitPatchJmp(terminal.next, next_bb->entrypoint);
        } else {
            EmitPatchJmp(terminal.next);
        }
        code.L(halt_exit);
        code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ForceReturnFromRunCode();
        return;
    }

    if (conf.enable_cycle_counting) {
        code.cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);

        if (conf.shared_translations) {
            code.align(8);
        }
        patch_information.Add(terminal.next, PatchInformation::JG, code.getCurr());
        if (const auto next_bb = GetBasicBlock(terminal.next)) {
            EmitPatchJg(terminal.next, next_bb->entrypoint);
        } else {
            EmitPatchJg(terminal.next);
        }
    } else {
        code.cmp(dword[r15 + JSO(halt_reason)], 0);

        if (conf.shared_translations) {
            code.align(8);
        }
        patch_information.Add(terminal.next, PatchInformation::JZ, code.getCurr());
        if (const auto next_bb = GetBasicBlock(terminal.next)) {
            EmitPatchJz(terminal.next, next_bb->entrypoint);
        } else {
            EmitPatchJz(terminal.next);
        }
    }

    code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
    code.mov(qword[r15 + JSO(pc)], rax);
    code.ForceReturnFromRunCode();
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ReturnFromRunCode();
        return;
    }

    const u64 target_pc = A64::LocationDescriptor{terminal.next}.PC();
    const bool is_msgsend = conf.inline_objc_msgsend != 0 && target_pc == conf.inline_objc_msgsend;
    const bool is_super2 = conf.inline_objc_msgsend_super2 != 0 && target_pc == conf.inline_objc_msgsend_super2;
    if ((is_msgsend || is_super2) && conf.shared_translations && InlineFastDispatch() &&
        !conf.inline_objc_hit_counter && !conf.inline_objc_miss_counter &&
        A64::LocationDescriptor{terminal.next}.FPCR().Value() == 0) {
        EmitObjcCallSiteIC(initial_location, is_super2);
    }

    if (conf.shared_translations) {
        code.align(8);
    }
    patch_information.Add(terminal.next, PatchInformation::JMP, code.getCurr());
    if (auto next_bb = GetBasicBlock(terminal.next)) {
        EmitPatchJmp(terminal.next, next_bb->entrypoint);
    } else {
        EmitPatchJmp(terminal.next);
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::PopRSBHint, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) || is_single_step) {
        code.ReturnFromRunCode();
        return;
    }

    // x86Sim Perf 7: the shared pop handler's hit path inline, so every return site has its own indirect jump
    // (the host's predictor keys on the jump's address: one shared `jmp rax` for every guest return mispredicted 39%
    // of the time, a third of all mispredicts in a cold Settings launch). Same steps as GenTerminalHandlers'
    // handler; a stale generation or a mismatch goes to the shared handlers, which do the rest as before.
    if (conf.shared_translations && conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        if (block_sets_fpcr) {
            code.mov(rdx, qword[r15 + JSO(pc)]);  // Perf 14: not rbp (pinned)
            code.mov(rcx, A64::LocationDescriptor::pc_mask);
            code.and_(rcx, rdx);
            code.mov(ebx, dword[r15 + JSO(fpcr)]);
            code.and_(ebx, A64::LocationDescriptor::fpcr_mask);
            code.shl(rbx, A64::LocationDescriptor::fpcr_shift);
            code.or_(rbx, rcx);
        } else {
            // x86Sim Typing 1 + Inv 172 (H2-3a): the FPCR this block was entered with (no load, no mask);
            // skip [r15+pc] reload when EmitA64SetPC just left PC in rbx (zero STLF stall).
            if (!host_rbx_holds_pc) {
                code.mov(rbx, qword[r15 + JSO(pc)]);
            }
            EmitStaticLocationDescriptor(initial_location, rbx);
        }
        EmitLoadInvalidateGen(rcx);
        code.cmp(rcx, qword[r15 + JSO(rsb_gen)]);
        code.jne(terminal_handler_pop_rsb_hint);  // resets the RSB, then dispatches
        code.mov(eax, dword[r15 + JSO(rsb_ptr)]);
        code.sub(eax, 1);
        code.and_(eax, u32(A64JitState::RSBPtrMask));
        code.mov(dword[r15 + JSO(rsb_ptr)], eax);
        code.cmp(rbx, qword[r15 + JSO(rsb_location_descriptors) + rax * sizeof(u64)]);
        code.jne(terminal_handler_fast_dispatch_hint);
        code.mov(rax, qword[r15 + JSO(rsb_codeptrs) + rax * sizeof(u64)]);
        code.jmp(rax);
        return;
    }

    code.jmp(terminal_handler_pop_rsb_hint);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::FastDispatchHint, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch) || is_single_step) {
        code.ReturnFromRunCode();
        return;
    }
    if (InlineFastDispatch()) {
        EmitInlineFastDispatch(initial_location, false);
        return;
    }

    code.jmp(terminal_handler_fast_dispatch_hint);
}

// x86Sim Typing 1: the fast dispatch probe of an indirect branch (br / blr, objc_msgSend's IMP) inline, as Perf 7 did
// for returns: every site has its own `jmp rax`, which the host's indirect predictor keys on (one shared jump for all of
// them in the handler), and a block that does not write FPCR knows its exit's FPCR bits. The hit path only: a miss (or
// the other thread's torn entry) goes to the shared handler, which probes again and looks the block up. Same hash, table
// and entry format as GenTerminalHandlers; the table address is relocated (FastDispatchTable), its mask is per process
// (A64JitState::fd_mask). The guest PC is in [r15 + pc] (and in rax when pc_in_rax).
bool A64EmitX64::InlineFastDispatch() const {
    return conf.shared_translations && conf.HasOptimization(OptimizationFlag::FastDispatch) && code.HasHostFeature(HostFeature::SSE42);
}

void A64EmitX64::EmitStaticLocationDescriptor(IR::LocationDescriptor location, const Xbyak::Reg64& pc) {
    // rbx = LocationDescriptor{pc, FPCR of `location`}.UniqueHash()
    static_assert(A64::LocationDescriptor::pc_mask == 0x00FF'FFFF'FFFF'FFFFull);
    const u64 hi = static_cast<u64>(A64::LocationDescriptor{location}.FPCR().Value() & A64::LocationDescriptor::fpcr_mask)
                   << A64::LocationDescriptor::fpcr_shift;
    if (pc != rbx) {
        code.mov(rbx, pc);
    }
    if (!conf.canonical_user_pc) {
        code.shl(rbx, 8);
        code.shr(rbx, 8);
    }
    if (hi) {
        code.mov(rcx, hi);
        code.or_(rbx, rcx);
    }
}

void A64EmitX64::EmitInlineFastDispatch(IR::LocationDescriptor location, bool pc_in_rax) {
    if (block_sets_fpcr) {
        code.mov(rdx, qword[r15 + JSO(pc)]);
        code.mov(rcx, A64::LocationDescriptor::pc_mask);
        code.and_(rcx, rdx);
        code.mov(ebx, dword[r15 + JSO(fpcr)]);
        code.and_(ebx, A64::LocationDescriptor::fpcr_mask);
        code.shl(rbx, A64::LocationDescriptor::fpcr_shift);
        code.or_(rbx, rcx);
    } else if (pc_in_rax) {
        EmitStaticLocationDescriptor(location, rax);
    } else {
        if (!host_rbx_holds_pc) {
            code.mov(rbx, qword[r15 + JSO(pc)]);
        }
        EmitStaticLocationDescriptor(location, rbx);
    }
    if (!block_sets_fpcr && !pc_in_rax && conf.shared_translations && conf.external_invalidate_gen && blr_ic_flush_stub) {
        // Inv 173 (H2-3b): 1-entry L1D-resident monomorphic BLR/BR CallSite IC (zero code patching,
        // 100% AOT-safe). 6-insn hit path skips crc32 + XMM cross-domain moves + 8 MiB FD L2/L3 misses.
        const u64 caller_pc = A64::LocationDescriptor{location}.PC();
        const u32 ic_idx = static_cast<u32>(((caller_pc >> 2) ^ (caller_pc >> 10)) & (A64JitState::BlrSiteICSize - 1));
        const std::ptrdiff_t ic_off = JSO(blr_site_ic) + static_cast<std::ptrdiff_t>(ic_idx * sizeof(A64JitState::BlrSiteICEntry));
        Xbyak::Label ic_flush, ic_miss;
        EmitLoadInvalidateGen(rcx);
        code.cmp(rcx, qword[r15 + JSO(blr_ic_gen)]);
        code.jne(ic_flush, code.T_NEAR);
        code.cmp(rbx, qword[r15 + ic_off]);
        code.jne(ic_miss, code.T_NEAR);
        code.jmp(qword[r15 + ic_off + 8]);

        code.L(ic_flush);
        code.call(blr_ic_flush_stub);
        code.L(ic_miss);
        Xbyak::Label fd_hit;
        EmitLoadFastDispatchTable(rsi);
        code.mov(rdx, rbx);
        code.crc32(rdx, rsi);
        code.and_(edx, dword[r15 + JSO(fd_mask)]);
        code.movdqa(xmm0, xword[rsi + rdx]);
        code.movq(rax, xmm0);
        code.not_(rax);
        code.cmp(rbx, rax);
        code.je(fd_hit);
        code.xor_(edx, 16);
        code.movdqa(xmm0, xword[rsi + rdx]);
        code.movq(rax, xmm0);
        code.not_(rax);
        code.cmp(rbx, rax);
        code.jne(terminal_handler_fast_dispatch_hint);
        code.L(fd_hit);
        code.pextrq(rax, xmm0, 1);
        code.mov(qword[r15 + ic_off], rbx);
        code.mov(qword[r15 + ic_off + 8], rax);
        code.jmp(rax);
        return;
    }
    Xbyak::Label fd_hit;
    EmitLoadFastDispatchTable(rsi);
    code.mov(rdx, rbx);
    code.crc32(rdx, rsi);
    code.and_(edx, dword[r15 + JSO(fd_mask)]);
    code.movdqa(xmm0, xword[rsi + rdx]);
    code.movq(rax, xmm0);
    code.not_(rax);
    code.cmp(rbx, rax);
    code.je(fd_hit);
    code.xor_(edx, 16);
    code.movdqa(xmm0, xword[rsi + rdx]);
    code.movq(rax, xmm0);
    code.not_(rax);
    code.cmp(rbx, rax);
    code.jne(terminal_handler_fast_dispatch_hint);
    code.L(fd_hit);
    code.pextrq(rax, xmm0, 1);
    code.jmp(rax);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    switch (terminal.if_) {
    case IR::Cond::AL:
    case IR::Cond::NV:
        EmitTerminal(terminal.then_, initial_location, is_single_step);
        break;
    default:
        Xbyak::Label pass = EmitCond(terminal.if_);
        EmitTerminal(terminal.else_, initial_location, is_single_step);
        code.L(pass);
        EmitTerminal(terminal.then_, initial_location, is_single_step);
        break;
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    Xbyak::Label fail;
    switch (host_check_bit_flag) {
    case EmitContext::CheckBitFlag::ZfIsOne:   // IsZero: bit == 1 <=> ZF == 1
        code.jnz(fail, code.T_NEAR);
        break;
    case EmitContext::CheckBitFlag::ZfIsZero:  // TestBit (test): bit == 1 <=> ZF == 0
        code.jz(fail, code.T_NEAR);
        break;
    case EmitContext::CheckBitFlag::CfIsOne:   // TestBit (bt): bit == 1 <=> CF == 1
        code.jnc(fail, code.T_NEAR);
        break;
    case EmitContext::CheckBitFlag::None:
        code.cmp(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], u8(0));
        code.jz(fail, code.T_NEAR);
        break;
    }
    host_flags_mode = HostFlagsMode::None;
    host_check_bit_flag = EmitContext::CheckBitFlag::None;
    EmitTerminal(terminal.then_, initial_location, is_single_step);
    code.L(fail);
    EmitTerminal(terminal.else_, initial_location, is_single_step);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    host_flags_mode = HostFlagsMode::None;  // the cmp below
    code.cmp(dword[r15 + JSO(halt_reason)], 0);
    code.jne(code.GetForceReturnFromRunCodeAddress());
    EmitTerminal(terminal.else_, initial_location, is_single_step);
}

// x86Sim shared translations. A jg/jz/jmp site always holds its unlinked form (mov rax, pc; mov [r15+pc], rax;
// jcc/jmp dispatcher; 23/22 bytes) and starts 8-byte aligned. Linking replaces only the first 8 bytes, atomically:
// `jcc rel32; jmp short <site end>` or `jmp rel32`. A thread inside the site sees either head, and the tail it may
// be executing never changes. kind: 0 jg, 1 jz, 2 jmp.
void A64EmitX64::WriteSharedLinkHead(int kind, CodePtr site, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const u64 site_addr = reinterpret_cast<u64>(site);
    ASSERT((site_addr & 7) == 0);
    u64 head;
    if (target_code_ptr && !BlockOfCode::InRel32Reach(reinterpret_cast<const u8*>(site) + 8, target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: main region <-> overflow region beyond rel32: stays unlinked
    }
    if (!target_code_ptr) {
        head = UnlinkedHead(target_desc);
    } else {
        u8 bytes[8];
        std::memcpy(bytes, site, 8);
        const size_t insn_len = kind == 2 ? 5 : 6;
        const s64 rel = static_cast<s64>(reinterpret_cast<u64>(target_code_ptr)) - static_cast<s64>(site_addr + insn_len);
        ASSERT(rel == static_cast<s32>(rel));
        const s32 rel32 = static_cast<s32>(rel);
        if (kind == 2) {
            bytes[0] = 0xE9;
            std::memcpy(bytes + 1, &rel32, 4);
        } else {
            bytes[0] = 0x0F;
            bytes[1] = kind == 0 ? 0x8F : 0x84;
            std::memcpy(bytes + 2, &rel32, 4);
            bytes[6] = 0xEB;  // jmp short over the unlinked tail to the end of the site
            bytes[7] = static_cast<u8>(SharedSiteSize(kind) - 8);
        }
        std::memcpy(&head, bytes, 8);
    }
    // no store when unchanged: a mapped AOT image page stays shared (relinking at load writes the same bytes)
    if (__atomic_load_n(reinterpret_cast<const u64*>(site_addr), __ATOMIC_RELAXED) != head) {
        __atomic_store_n(reinterpret_cast<u64*>(site_addr), head, __ATOMIC_RELEASE);
    }
}

void A64EmitX64::EmitSharedPatchSite(int kind, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const CodePtr site = code.getCurr();
    if (patching) {
        WriteSharedLinkHead(kind, site, target_desc, target_code_ptr);
        return;
    }
    // always the 10-byte `mov rax, imm64` (48 B8 imm64): no instruction may start inside the 8-byte head
    code.db(0x48);
    code.db(0xB8);
    code.dq(A64::LocationDescriptor{target_desc}.PC());
    // x86Sim RAM 14: an unlinked site goes on through the fast dispatch probe (in the JIT, no Run() round trip) when
    // the halt check has passed (JZ) or is not wanted (JMP). AOT image sites are no longer linked to live-translated
    // code (that wrote into the shared image pages: ~1 GB of private copies per iPhone), so this is their common path.
    // Load 1: the prelude's store-pc entries write rax (the head's PC) to the JIT state: sites are 16 / 15 bytes.
    const void* unlinked = kind != 0 ? terminal_handler_store_pc_dispatch : terminal_handler_store_pc_return;
    if (kind == 0) {
        code.jg(unlinked);
    } else if (kind == 1) {
        code.jz(unlinked);
    } else {
        code.jmp(unlinked);
    }
    code.EnsurePatchLocationSize(site, SharedSiteSize(kind));
    u64 head;
    std::memcpy(&head, site, 8);
    ASSERT(head == UnlinkedHead(target_desc));
    if (target_code_ptr) {
        WriteSharedLinkHead(kind, site, target_desc, target_code_ptr);
    }
}

void A64EmitX64::EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    if (conf.shared_translations) {
        return EmitSharedPatchSite(0, target_desc, target_code_ptr);
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jg(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jg(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    if (conf.shared_translations) {
        return EmitSharedPatchSite(1, target_desc, target_code_ptr);
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jz(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jz(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    if (conf.shared_translations) {
        return EmitSharedPatchSite(2, target_desc, target_code_ptr);
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jmp(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jmp(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 22);
}

void A64EmitX64::EmitPatchMovRcx(CodePtr target_code_ptr) {
    if (!target_code_ptr) {
        target_code_ptr = UnlinkedRsbTarget();
    }
    const CodePtr patch_location = code.getCurr();
    if (conf.shared_translations && patching) {
        // the imm64 is 8-byte aligned (PushRSBHelper): one atomic store; none when unchanged (x86Sim RAM 14: a mapped
        // AOT image page stays shared when a lazily registered block relinks the same target)
        u64* imm = reinterpret_cast<u64*>(reinterpret_cast<u64>(patch_location) + 2);
        if (__atomic_load_n(imm, __ATOMIC_RELAXED) != reinterpret_cast<u64>(target_code_ptr)) {
            __atomic_store_n(imm, reinterpret_cast<u64>(target_code_ptr), __ATOMIC_RELEASE);
        }
        return;
    }
    // Absolute code pointer: block entry (CodeBegin-relative), ReturnFromRunCode or the fast dispatch handler.
    const RelocKind kind = (target_code_ptr == code.GetReturnFromRunCodeAddress())
                               ? RelocKind::ReturnFromRun
                               : (target_code_ptr == code.GetForceReturnFromRunCodeAddress())
                                     ? RelocKind::ForceReturn
                                     : (target_code_ptr == terminal_handler_fast_dispatch_hint)
                                           ? RelocKind::TermFastDispatch
                                           : RelocKind::CodeBegin;
    EmitMovAbs64(code.rcx, reinterpret_cast<u64>(target_code_ptr), kind);
    code.EnsurePatchLocationSize(patch_location, 10);
    ASSERT(!conf.shared_translations || (code.getCurr<const u8*>() - static_cast<const u8*>(patch_location) == 10 && ((reinterpret_cast<u64>(patch_location) + 2) & 7) == 0));
}

void A64EmitX64::Unpatch(const IR::LocationDescriptor& location) {
    EmitX64::Unpatch(location);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.DisableWriting();
        auto& entry = (*fast_dispatch_table_lookup)(location.Value());
        if (conf.shared_translations) {
            FastDispatchStore16(&entry, _mm_setzero_si128());
            FastDispatchStore16(FastDispatchAltSlot(&entry), _mm_setzero_si128());
        } else {
            entry = {};
        }
        code.EnableWriting();
    }
}

}  // namespace Dynarmic::Backend::X64
