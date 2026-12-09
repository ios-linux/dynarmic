/* This file is part of the dynarmic project.
 * Copyright (c) 2019 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/exception_handler.h"

#ifdef __APPLE__
#    include <signal.h>
#    include <sys/ucontext.h>
#else
#    include <signal.h>
#    ifndef __OpenBSD__
#        include <ucontext.h>
#    endif
#endif

#include <cstring>
#include <functional>
#include <memory>
#include <atomic>
#include <mutex>
#include <optional>
#include <vector>

#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/stdint.hpp>

#if defined(MCL_ARCHITECTURE_X86_64)
#    include "dynarmic/backend/x64/block_of_code.h"
#elif defined(MCL_ARCHITECTURE_ARM64)
#    include <oaknut/code_block.hpp>

#    include "dynarmic/backend/arm64/abi.h"
#elif defined(MCL_ARCHITECTURE_RISCV)
#    include "dynarmic/backend/riscv64/code_block.h"
#else
#    error "Invalid architecture"
#endif

namespace Dynarmic::Backend {

namespace {

struct CodeBlockInfo {
    u64 code_begin, code_end;
    std::function<FakeCall(u64)> cb;
};

class SigHandler {
public:
    SigHandler();
    ~SigHandler();

    void AddCodeBlock(CodeBlockInfo info);
    void RemoveCodeBlock(u64 host_pc);

    bool SupportsFastmem() const { return supports_fast_mem; }

private:
    auto FindCodeBlockInfo(u64 host_pc) {
        return std::find_if(code_block_infos.begin(), code_block_infos.end(), [&](const auto& x) { return x.code_begin <= host_pc && x.code_end > host_pc; });
    }

    bool supports_fast_mem = true;

    void* signal_stack_memory = nullptr;

    std::vector<CodeBlockInfo> code_block_infos;
    std::mutex code_block_infos_mutex;

    struct sigaction old_sa_segv;
    struct sigaction old_sa_bus;

    static void SigAction(int sig, siginfo_t* info, void* raw_context);
};

std::mutex handler_lock;
std::optional<SigHandler> sig_handler;

void RegisterHandler() {
    std::lock_guard<std::mutex> guard(handler_lock);
    if (!sig_handler) {
        sig_handler.emplace();
    }
}

SigHandler::SigHandler() {
    const size_t signal_stack_size = std::max<size_t>(SIGSTKSZ, 2 * 1024 * 1024);

    signal_stack_memory = std::malloc(signal_stack_size);

    stack_t signal_stack;
    signal_stack.ss_sp = signal_stack_memory;
    signal_stack.ss_size = signal_stack_size;
    signal_stack.ss_flags = 0;
    if (sigaltstack(&signal_stack, nullptr) != 0) {
        fmt::print(stderr, "dynarmic: POSIX SigHandler: init failure at sigaltstack\n");
        supports_fast_mem = false;
        return;
    }

    struct sigaction sa;
    sa.sa_handler = nullptr;
    sa.sa_sigaction = &SigHandler::SigAction;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(SIGSEGV, &sa, &old_sa_segv) != 0) {
        fmt::print(stderr, "dynarmic: POSIX SigHandler: could not set SIGSEGV handler\n");
        supports_fast_mem = false;
        return;
    }
    // x86Sim: on x86-64 also SIGBUS: an unchecked fastmem access (fastmem_unchecked) with a non-canonical address and
    // base rbp or rsp raises #SS, not #GP, which Linux delivers as SIGBUS (SI_KERNEL)
#if defined(__APPLE__) || defined(MCL_ARCHITECTURE_X86_64)
    if (sigaction(SIGBUS, &sa, &old_sa_bus) != 0) {
        fmt::print(stderr, "dynarmic: POSIX SigHandler: could not set SIGBUS handler\n");
        supports_fast_mem = false;
        return;
    }
#endif
}

SigHandler::~SigHandler() {
    std::free(signal_stack_memory);
}

// x86Sim: lock-free copy of the registered code ranges for IsJitCodeAddress (async-signal-safe: no mutex, no alloc).
constexpr size_t kMaxRanges = 16;
std::atomic<u64> range_lo[kMaxRanges], range_hi[kMaxRanges];

void PublishRanges(const std::vector<CodeBlockInfo>& infos) {
    for (size_t i = 0; i < kMaxRanges; i++) {
        range_hi[i].store(i < infos.size() ? infos[i].code_end : 0, std::memory_order_release);
        range_lo[i].store(i < infos.size() ? infos[i].code_begin : 0, std::memory_order_release);
    }
}

void SigHandler::AddCodeBlock(CodeBlockInfo cbi) {
    std::lock_guard<std::mutex> guard(code_block_infos_mutex);
    if (auto iter = FindCodeBlockInfo(cbi.code_begin); iter != code_block_infos.end()) {
        code_block_infos.erase(iter);
    }
    code_block_infos.push_back(cbi);
    PublishRanges(code_block_infos);
}

void SigHandler::RemoveCodeBlock(u64 host_pc) {
    std::lock_guard<std::mutex> guard(code_block_infos_mutex);
    const auto iter = FindCodeBlockInfo(host_pc);
    if (iter == code_block_infos.end()) {
        return;
    }
    code_block_infos.erase(iter);
    PublishRanges(code_block_infos);
}

#if defined(MCL_ARCHITECTURE_X86_64)
// x86Sim Inv 169/173: decode faulting x86-64 memory operand (including SIB [base + index*scale + disp])
// for legacy-encoded fastmem instructions (mov/movzx/movups/xchg/lock cmpxchg/xadd). Zero hot-path cost.
static s64 DecodeX64MemDisp(const u8* p) {
    for (int i = 0; i < 4; i++) {
        const u8 b = *p;
        if (b == 0x66 || b == 0x67 || b == 0xF0 || b == 0xF2 || b == 0xF3 ||
            b == 0x2E || b == 0x3E || b == 0x26 || b == 0x36 || b == 0x64 || b == 0x65) {
            p++;
        } else {
            break;
        }
    }
    if ((*p & 0xF0) == 0x40) {
        p++;
    }
    const u8 op = *p++;
    if (op == 0x0F) {
        const u8 op2 = *p++;
        if (op2 == 0x38 || op2 == 0x3A) {
            p++;
        }
    }
    const u8 modrm = *p++;
    const u8 mod = modrm >> 6;
    const u8 rm = modrm & 7;
    if (mod != 3 && rm == 4) {
        const u8 sib = *p++;
        if (mod == 0 && (sib & 7) == 5) {
            s32 d = 0;
            std::memcpy(&d, p, sizeof(d));
            return static_cast<s64>(d);
        }
    }
    if (mod == 1) {
        return static_cast<s64>(static_cast<s8>(*p));
    }
    if (mod == 2) {
        s32 d = 0;
        std::memcpy(&d, p, sizeof(d));
        return static_cast<s64>(d);
    }
    return 0;
}

#    if defined(__linux__)
static s64 DecodeX64EffectiveAddrDelta(const u8* p, const gregset_t& gregs, s8 vaddr_reg_idx) {
    static constexpr int kX64RegToLinuxGreg[16] = {
        REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
        REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15,
    };
    for (int i = 0; i < 4; i++) {
        const u8 b = *p;
        if (b == 0x66 || b == 0x67 || b == 0xF0 || b == 0xF2 || b == 0xF3 ||
            b == 0x2E || b == 0x3E || b == 0x26 || b == 0x36 || b == 0x64 || b == 0x65) {
            p++;
        } else {
            break;
        }
    }
    const u8 rex = ((*p & 0xF0) == 0x40) ? *p++ : 0;
    const u8 op = *p++;
    if (op == 0x0F) {
        const u8 op2 = *p++;
        if (op2 == 0x38 || op2 == 0x3A) {
            p++;
        }
    }
    const u8 modrm = *p++;
    const u8 mod = modrm >> 6;
    const u8 rm = modrm & 7;
    bool has_base = false;
    bool has_index = false;
    u8 base4 = 0;
    u8 index4 = 0;
    u8 scale = 0;
    s64 disp = 0;
    if (mod != 3 && rm == 4) {
        const u8 sib = *p++;
        scale = sib >> 6;
        index4 = static_cast<u8>(((rex & 0x02) << 2) | ((sib >> 3) & 7));
        has_index = (index4 != 4);  // RSP(4) = no index; R12(12) = valid index
        const u8 base3 = sib & 7;
        base4 = static_cast<u8>(((rex & 0x01) << 3) | base3);
        if (mod == 0 && base3 == 5) {
            has_base = false;
            s32 d = 0;
            std::memcpy(&d, p, sizeof(d));
            disp = static_cast<s64>(d);
        } else {
            has_base = true;
            if (mod == 1) {
                disp = static_cast<s64>(static_cast<s8>(*p));
            } else if (mod == 2) {
                s32 d = 0;
                std::memcpy(&d, p, sizeof(d));
                disp = static_cast<s64>(d);
            }
        }
    } else if (mod != 3) {
        if (mod == 0 && rm == 5) {
            return 0;  // RIP-relative (not emitted by fastmem)
        }
        has_base = true;
        base4 = static_cast<u8>(((rex & 0x01) << 3) | rm);
        if (mod == 1) {
            disp = static_cast<s64>(static_cast<s8>(*p));
        } else if (mod == 2) {
            s32 d = 0;
            std::memcpy(&d, p, sizeof(d));
            disp = static_cast<s64>(d);
        }
    } else {
        return 0;
    }
    const u64 ea = (has_base ? static_cast<u64>(gregs[kX64RegToLinuxGreg[base4]]) : 0)
                 + (has_index ? (static_cast<u64>(gregs[kX64RegToLinuxGreg[index4]]) << scale) : 0)
                 + static_cast<u64>(disp);
    const u64 base_v = static_cast<u64>(gregs[kX64RegToLinuxGreg[vaddr_reg_idx]]);
    return static_cast<s64>(ea - base_v);
}
#    endif
#endif

void SigHandler::SigAction(int sig, siginfo_t* info, void* raw_context) {
    ASSERT(sig == SIGSEGV || sig == SIGBUS);

#ifndef MCL_ARCHITECTURE_RISCV
    ucontext_t* ucontext = reinterpret_cast<ucontext_t*>(raw_context);
#    ifndef __OpenBSD__
    auto& mctx = ucontext->uc_mcontext;
#    endif
#endif

#if defined(MCL_ARCHITECTURE_X86_64)

#    if defined(__APPLE__)
#        define CTX_RIP (mctx->__ss.__rip)
#        define CTX_RSP (mctx->__ss.__rsp)
#        define CTX_R15 (mctx->__ss.__r15)
#    elif defined(__linux__)
#        define CTX_RIP (mctx.gregs[REG_RIP])
#        define CTX_RSP (mctx.gregs[REG_RSP])
#        define CTX_R15 (mctx.gregs[REG_R15])
#    elif defined(__FreeBSD__)
#        define CTX_RIP (mctx.mc_rip)
#        define CTX_RSP (mctx.mc_rsp)
#        define CTX_R15 (mctx.mc_r15)
#    elif defined(__NetBSD__)
#        define CTX_RIP (mctx.__gregs[_REG_RIP])
#        define CTX_RSP (mctx.__gregs[_REG_RSP])
#        define CTX_R15 (mctx.__gregs[_REG_R15])
#    elif defined(__OpenBSD__)
#        define CTX_RIP (ucontext->sc_rip)
#        define CTX_RSP (ucontext->sc_rsp)
#        define CTX_R15 (ucontext->sc_r15)
#    else
#        error "Unknown platform"
#    endif

    {
        std::lock_guard<std::mutex> guard(sig_handler->code_block_infos_mutex);

        const auto iter = sig_handler->FindCodeBlockInfo(CTX_RIP);
        if (iter != sig_handler->code_block_infos.end()) {
            FakeCall fc = iter->cb(CTX_RIP);

            if (fc.write_r15_disp) {
#    if defined(__linux__)
                const s64 disp = (fc.vaddr_reg_idx >= 0 && fc.vaddr_reg_idx < 16)
                                     ? DecodeX64EffectiveAddrDelta(reinterpret_cast<const u8*>(CTX_RIP), mctx.gregs, fc.vaddr_reg_idx)
                                     : DecodeX64MemDisp(reinterpret_cast<const u8*>(CTX_RIP));
#    else
                const s64 disp = DecodeX64MemDisp(reinterpret_cast<const u8*>(CTX_RIP));
#    endif
                *reinterpret_cast<s64*>(static_cast<u64>(CTX_R15) + fc.r15_disp_offset) = disp;
            }

            CTX_RSP -= sizeof(u64);
            *mcl::bit_cast<u64*>(CTX_RSP) = fc.ret_rip;
            CTX_RIP = fc.call_rip;

            return;
        }
    }

    fmt::print(stderr, "Unhandled {} at rip {:#018x}\n", sig == SIGSEGV ? "SIGSEGV" : "SIGBUS", CTX_RIP);

#elif defined(MCL_ARCHITECTURE_ARM64)

#    if defined(__APPLE__)
#        define CTX_PC (mctx->__ss.__pc)
#        define CTX_SP (mctx->__ss.__sp)
#        define CTX_LR (mctx->__ss.__lr)
#        define CTX_X(i) (mctx->__ss.__x[i])
#        define CTX_Q(i) (mctx->__ns.__v[i])
#    elif defined(__linux__)
#        define CTX_PC (mctx.pc)
#        define CTX_SP (mctx.sp)
#        define CTX_LR (mctx.regs[30])
#        define CTX_X(i) (mctx.regs[i])
#        define CTX_Q(i) (fpctx->vregs[i])
    [[maybe_unused]] const auto fpctx = [&mctx] {
        _aarch64_ctx* header = (_aarch64_ctx*)&mctx.__reserved;
        while (header->magic != FPSIMD_MAGIC) {
            ASSERT(header->magic && header->size);
            header = (_aarch64_ctx*)((char*)header + header->size);
        }
        return (fpsimd_context*)header;
    }();
#    elif defined(__FreeBSD__)
#        define CTX_PC (mctx.mc_gpregs.gp_elr)
#        define CTX_SP (mctx.mc_gpregs.gp_sp)
#        define CTX_LR (mctx.mc_gpregs.gp_lr)
#        define CTX_X(i) (mctx.mc_gpregs.gp_x[i])
#        define CTX_Q(i) (mctx.mc_fpregs.fp_q[i])
#    elif defined(__NetBSD__)
#        define CTX_PC (mctx.mc_gpregs.gp_elr)
#        define CTX_SP (mctx.mc_gpregs.gp_sp)
#        define CTX_LR (mctx.mc_gpregs.gp_lr)
#        define CTX_X(i) (mctx.mc_gpregs.gp_x[i])
#        define CTX_Q(i) (mctx.mc_fpregs.fp_q[i])
#    elif defined(__OpenBSD__)
#        define CTX_PC (ucontext->sc_elr)
#        define CTX_SP (ucontext->sc_sp)
#        define CTX_LR (ucontext->sc_lr)
#        define CTX_X(i) (ucontext->sc_x[i])
#        define CTX_Q(i) (ucontext->sc_q[i])
#    else
#        error "Unknown platform"
#    endif

    {
        std::lock_guard<std::mutex> guard(sig_handler->code_block_infos_mutex);

        const auto iter = sig_handler->FindCodeBlockInfo(CTX_PC);
        if (iter != sig_handler->code_block_infos.end()) {
            FakeCall fc = iter->cb(CTX_PC);

            CTX_PC = fc.call_pc;

            return;
        }
    }

    fmt::print(stderr, "Unhandled {} at pc {:#018x}\n", sig == SIGSEGV ? "SIGSEGV" : "SIGBUS", CTX_PC);

#elif defined(MCL_ARCHITECTURE_RISCV)

    ASSERT_FALSE("Unimplemented");

#else

#    error "Invalid architecture"

#endif

    struct sigaction* retry_sa = sig == SIGSEGV ? &sig_handler->old_sa_segv : &sig_handler->old_sa_bus;
    if (retry_sa->sa_flags & SA_SIGINFO) {
        retry_sa->sa_sigaction(sig, info, raw_context);
        return;
    }
    if (retry_sa->sa_handler == SIG_DFL) {
        signal(sig, SIG_DFL);
        return;
    }
    if (retry_sa->sa_handler == SIG_IGN) {
        return;
    }
    retry_sa->sa_handler(sig);
}

}  // anonymous namespace

struct ExceptionHandler::Impl final {
    Impl(u64 code_begin_, u64 code_end_, u64 extra_begin_ = 0, u64 extra_end_ = 0)
            : code_begin(code_begin_)
            , code_end(code_end_)
            , extra_begin(extra_begin_)
            , extra_end(extra_end_) {
        RegisterHandler();
    }

    void SetCallback(std::function<FakeCall(u64)> cb) {
        CodeBlockInfo cbi;
        cbi.code_begin = code_begin;
        cbi.code_end = code_end;
        cbi.cb = cb;
        sig_handler->AddCodeBlock(cbi);
        if (extra_end > extra_begin) {  // x86Sim: the code cache's overflow region (BlockOfCode::SwitchToOverflow)
            cbi.code_begin = extra_begin;
            cbi.code_end = extra_end;
            sig_handler->AddCodeBlock(cbi);
        }
    }

    ~Impl() {
        sig_handler->RemoveCodeBlock(code_begin);
        if (extra_end > extra_begin) {
            sig_handler->RemoveCodeBlock(extra_begin);
        }
    }

private:
    u64 code_begin, code_end, extra_begin, extra_end;
};

ExceptionHandler::ExceptionHandler() = default;
ExceptionHandler::~ExceptionHandler() = default;

#if defined(MCL_ARCHITECTURE_X86_64)
void ExceptionHandler::Register(X64::BlockOfCode& code) {
    const u64 code_begin = mcl::bit_cast<u64>(code.getCode());
    const u64 code_end = code_begin + code.GetTotalCodeSize();
    const u64 extra_begin = mcl::bit_cast<u64>(code.OverflowBase());
    impl = std::make_unique<Impl>(code_begin, code_end, extra_begin, extra_begin ? extra_begin + code.OverflowSize() : 0);
}
#elif defined(MCL_ARCHITECTURE_ARM64)
void ExceptionHandler::Register(oaknut::CodeBlock& mem, std::size_t size) {
    const u64 code_begin = mcl::bit_cast<u64>(mem.ptr());
    const u64 code_end = code_begin + size;
    impl = std::make_unique<Impl>(code_begin, code_end);
}
#elif defined(MCL_ARCHITECTURE_RISCV)
void ExceptionHandler::Register(RV64::CodeBlock& mem, std::size_t size) {
    const u64 code_begin = mcl::bit_cast<u64>(mem.ptr<u64>());
    const u64 code_end = code_begin + size;
    impl = std::make_unique<Impl>(code_begin, code_end);
}
#else
#    error "Invalid architecture"
#endif

bool IsJitCodeAddress(u64 host_pc) {
    for (size_t i = 0; i < kMaxRanges; i++) {
        if (host_pc >= range_lo[i].load(std::memory_order_acquire) && host_pc < range_hi[i].load(std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

bool ExceptionHandler::SupportsFastmem() const noexcept {
    return static_cast<bool>(impl) && sig_handler->SupportsFastmem();
}

void ExceptionHandler::SetFastmemCallback(std::function<FakeCall(u64)> cb) {
    impl->SetCallback(cb);
}

}  // namespace Dynarmic::Backend
