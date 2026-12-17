/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cmath>
#include <immintrin.h>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include <mcl/assert.hpp>
#include <mcl/mp/metavalue/lift_value.hpp>
#include <mcl/mp/typelist/cartesian_product.hpp>
#include <mcl/mp/typelist/get.hpp>
#include <mcl/mp/typelist/lift_sequence.hpp>
#include <mcl/mp/typelist/list.hpp>
#include <mcl/mp/typelist/lower_to_tuple.hpp>
#include <mcl/type_traits/function_info.hpp>
#include <mcl/type_traits/integer_of_size.hpp>
#include <xbyak/xbyak.h>

#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/constants.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/emit_x64_frint.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/info.h"
#include "dynarmic/common/fp/op.h"
#include "dynarmic/common/fp/process_nan.h"
#include "dynarmic/common/fp/unpacked.h"
#include "dynarmic/common/fp/util.h"
#include "dynarmic/common/lut_from_list.h"
#include "dynarmic/interface/optimization_flags.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;
namespace mp = mcl::mp;

// x86Sim: FP16 vector operations inline (see HalfInline); X86SIM_A64_FP16_INLINE=0 turns it off (tests flip it)
bool g_fp16_inline = [] {
    const char* e = std::getenv("X86SIM_A64_FP16_INLINE");
    return !(e && e[0] == '0');
}();

namespace {

#define FCODE(NAME)                  \
    [&code](auto... args) {          \
        if constexpr (fsize == 32) { \
            code.NAME##s(args...);   \
        } else {                     \
            code.NAME##d(args...);   \
        }                            \
    }
#define ICODE(NAME)                  \
    [&code](auto... args) {          \
        if constexpr (fsize == 32) { \
            code.NAME##d(args...);   \
        } else {                     \
            code.NAME##q(args...);   \
        }                            \
    }

template<typename Lambda>
void MaybeStandardFPSCRValue(BlockOfCode& code, EmitContext& ctx, bool fpcr_controlled, Lambda lambda) {
    const bool switch_mxcsr = ctx.FPCR(fpcr_controlled) != ctx.FPCR();

    if (switch_mxcsr && !ctx.HasOptimization(OptimizationFlag::Unsafe_IgnoreStandardFPCRValue)) {
        code.EnterStandardASIMD();
        lambda();
        code.LeaveStandardASIMD();
    } else {
        lambda();
    }
}

template<size_t fsize, template<typename> class Indexer, size_t narg>
struct NaNHandler {
public:
    using FPT = mcl::unsigned_integer_of_size<fsize>;

    using function_type = void (*)(std::array<VectorArray<FPT>, narg>&, FP::FPCR);

    static function_type GetDefault() {
        return GetDefaultImpl(std::make_index_sequence<narg - 1>{});
    }

private:
    template<size_t... argi>
    static function_type GetDefaultImpl(std::index_sequence<argi...>) {
        const auto result = [](std::array<VectorArray<FPT>, narg>& values, FP::FPCR) {
            VectorArray<FPT>& result = values[0];
            for (size_t elementi = 0; elementi < result.size(); ++elementi) {
                const auto current_values = Indexer<FPT>{}(elementi, values[argi + 1]...);
                if (auto r = FP::ProcessNaNs(std::get<argi>(current_values)...)) {
                    result[elementi] = *r;
                } else if (FP::IsNaN(result[elementi])) {
                    result[elementi] = FP::FPInfo<FPT>::DefaultNaN();
                }
            }
        };

        return static_cast<function_type>(result);
    }
};

template<size_t fsize, size_t nargs, typename NaNHandler>
void HandleNaNs(BlockOfCode& code, EmitContext& ctx, bool fpcr_controlled, std::array<Xbyak::Xmm, nargs + 1> xmms, const Xbyak::Xmm& nan_mask, NaNHandler nan_handler) {
    static_assert(fsize == 32 || fsize == 64, "fsize must be either 32 or 64");

    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.ptest(nan_mask, nan_mask);
    } else {
        const Xbyak::Reg32 bitmask = ctx.reg_alloc.ScratchGpr().cvt32();
        code.movmskps(bitmask, nan_mask);
        code.cmp(bitmask, 0);
    }

    SharedLabel end = GenSharedLabel(), nan = GenSharedLabel();

    code.jnz(*nan, code.T_NEAR);
    code.L(*end);

    ctx.deferred_emits.emplace_back([=, &code, &ctx] {
        code.L(*nan);

        const Xbyak::Xmm result = xmms[0];

        code.sub(rsp, 8);
        ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));

        const size_t stack_space = xmms.size() * 16;
        code.sub(rsp, static_cast<u32>(stack_space + ABI_SHADOW_SPACE));
        for (size_t i = 0; i < xmms.size(); ++i) {
            code.movaps(xword[rsp + ABI_SHADOW_SPACE + i * 16], xmms[i]);
        }
        code.lea(code.ABI_PARAM1, ptr[rsp + ABI_SHADOW_SPACE + 0 * 16]);
        code.mov(code.ABI_PARAM2, ctx.FPCR(fpcr_controlled).Value());

        code.CallFunction(nan_handler);

        code.movaps(result, xword[rsp + ABI_SHADOW_SPACE + 0 * 16]);
        code.add(rsp, static_cast<u32>(stack_space + ABI_SHADOW_SPACE));
        ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
        code.add(rsp, 8);
        code.jmp(*end, code.T_NEAR);
    });
}

template<size_t fsize>
Xbyak::Address GetVectorOf(BlockOfCode& code, u64 value) {
    return code.BConst<fsize>(xword, value);
}

template<size_t fsize, u64 value>
Xbyak::Address GetVectorOf(BlockOfCode& code) {
    return code.BConst<fsize>(xword, value);
}

template<size_t fsize>
Xbyak::Address GetNaNVector(BlockOfCode& code) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;
    return GetVectorOf<fsize, FP::FPInfo<FPT>::DefaultNaN()>(code);
}

template<size_t fsize>
Xbyak::Address GetNegativeZeroVector(BlockOfCode& code) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;
    return GetVectorOf<fsize, FP::FPInfo<FPT>::Zero(true)>(code);
}

template<size_t fsize>
Xbyak::Address GetNonSignMaskVector(BlockOfCode& code) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;
    constexpr FPT non_sign_mask = FP::FPInfo<FPT>::exponent_mask | FP::FPInfo<FPT>::mantissa_mask;
    return GetVectorOf<fsize, non_sign_mask>(code);
}

template<size_t fsize>
Xbyak::Address GetSmallestNormalVector(BlockOfCode& code) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;
    constexpr FPT smallest_normal_number = FP::FPValue<FPT, false, FP::FPInfo<FPT>::exponent_min, 1>();
    return GetVectorOf<fsize, smallest_normal_number>(code);
}

template<size_t fsize, bool sign, int exponent, mcl::unsigned_integer_of_size<fsize> value>
Xbyak::Address GetVectorOf(BlockOfCode& code) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;
    return GetVectorOf<fsize, FP::FPValue<FPT, sign, exponent, value>()>(code);
}

template<size_t fsize>
void ForceToDefaultNaN(BlockOfCode& code, FP::FPCR fpcr, Xbyak::Xmm result) {
    if (fpcr.DN()) {
        if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
            const Xbyak::Opmask nan_mask = k1;
            FCODE(vfpclassp)(nan_mask, result, u8(FpClass::QNaN | FpClass::SNaN));
            FCODE(vblendmp)(result | nan_mask, result, GetNaNVector<fsize>(code));
        } else if (code.HasHostFeature(HostFeature::AVX)) {
            const Xbyak::Xmm nan_mask = xmm0;
            FCODE(vcmpunordp)(nan_mask, result, result);
            FCODE(blendvp)(result, GetNaNVector<fsize>(code));
        } else {
            const Xbyak::Xmm nan_mask = xmm0;
            code.movaps(nan_mask, result);
            FCODE(cmpordp)(nan_mask, nan_mask);
            code.andps(result, nan_mask);
            code.andnps(nan_mask, GetNaNVector<fsize>(code));
            code.orps(result, nan_mask);
        }
    }
}

template<size_t fsize>
void ZeroIfNaN(BlockOfCode& code, Xbyak::Xmm result) {
    const Xbyak::Xmm nan_mask = xmm0;
    if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
        constexpr u32 nan_to_zero = FixupLUT(FpFixup::PosZero,
                                             FpFixup::PosZero);
        FCODE(vfixupimmp)(result, result, code.BConst<32>(ptr_b, nan_to_zero), u8(0));
    } else if (code.HasHostFeature(HostFeature::AVX)) {
        FCODE(vcmpordp)(nan_mask, result, result);
        FCODE(vandp)(result, result, nan_mask);
    } else {
        code.movaps(nan_mask, result);
        FCODE(cmpordp)(nan_mask, nan_mask);
        code.andps(result, nan_mask);
    }
}

template<size_t fsize>
void DenormalsAreZero(BlockOfCode& code, FP::FPCR fpcr, std::initializer_list<Xbyak::Xmm> to_daz, Xbyak::Xmm tmp) {
    if (fpcr.FZ()) {
        if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
            constexpr u32 denormal_to_zero = FixupLUT(
                FpFixup::Norm_Src,
                FpFixup::Norm_Src,
                FpFixup::Norm_Src,
                FpFixup::Norm_Src,
                FpFixup::Norm_Src,
                FpFixup::Norm_Src,
                FpFixup::Norm_Src,
                FpFixup::Norm_Src);

            FCODE(vmovap)(tmp, code.BConst<fsize>(xword, denormal_to_zero));

            for (const Xbyak::Xmm& xmm : to_daz) {
                FCODE(vfixupimmp)(xmm, xmm, tmp, u8(0));
            }
            return;
        }

        if (fpcr.RMode() != FP::RoundingMode::TowardsMinusInfinity) {
            code.movaps(tmp, GetNegativeZeroVector<fsize>(code));
        } else {
            code.xorps(tmp, tmp);
        }
        for (const Xbyak::Xmm& xmm : to_daz) {
            FCODE(addp)(xmm, tmp);
        }
    }
}

template<typename T>
struct DefaultIndexer {
    std::tuple<T> operator()(size_t i, const VectorArray<T>& a) {
        return std::make_tuple(a[i]);
    }

    std::tuple<T, T> operator()(size_t i, const VectorArray<T>& a, const VectorArray<T>& b) {
        return std::make_tuple(a[i], b[i]);
    }

    std::tuple<T, T, T> operator()(size_t i, const VectorArray<T>& a, const VectorArray<T>& b, const VectorArray<T>& c) {
        return std::make_tuple(a[i], b[i], c[i]);
    }
};

template<typename T>
struct PairedIndexer {
    std::tuple<T, T> operator()(size_t i, const VectorArray<T>& a, const VectorArray<T>& b) {
        constexpr size_t halfway = std::tuple_size_v<VectorArray<T>> / 2;
        const size_t which_array = i / halfway;
        i %= halfway;
        switch (which_array) {
        case 0:
            return std::make_tuple(a[2 * i], a[2 * i + 1]);
        case 1:
            return std::make_tuple(b[2 * i], b[2 * i + 1]);
        }
        UNREACHABLE();
    }
};

template<typename T>
struct PairedLowerIndexer {
    std::tuple<T, T> operator()(size_t i, const VectorArray<T>& a, const VectorArray<T>& b) {
        constexpr size_t array_size = std::tuple_size_v<VectorArray<T>>;
        if constexpr (array_size == 4) {
            switch (i) {
            case 0:
                return std::make_tuple(a[0], a[1]);
            case 1:
                return std::make_tuple(b[0], b[1]);
            default:
                return std::make_tuple(0, 0);
            }
        } else if constexpr (array_size == 2) {
            if (i == 0) {
                return std::make_tuple(a[0], b[0]);
            }
            return std::make_tuple(0, 0);
        } else {
            UNREACHABLE();
        }
    }
};

template<size_t fsize, template<typename> class Indexer, size_t fpcr_controlled_arg_index = 1, typename Function>
void EmitTwoOpVectorOperation(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst, Function fn, typename NaNHandler<fsize, Indexer, 2>::function_type nan_handler = NaNHandler<fsize, Indexer, 2>::GetDefault()) {
    static_assert(fsize == 32 || fsize == 64, "fsize must be either 32 or 64");

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[fpcr_controlled_arg_index].GetImmediateU1();

    if (ctx.FPCR(fpcr_controlled).DN() || ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) {
        Xbyak::Xmm result;

        if constexpr (std::is_member_function_pointer_v<Function>) {
            result = ctx.reg_alloc.UseScratchXmm(args[0]);
            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                (code.*fn)(result);
            });
        } else {
            const Xbyak::Xmm xmm_a = ctx.reg_alloc.UseXmm(args[0]);
            result = ctx.reg_alloc.ScratchXmm();
            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                fn(result, xmm_a);
            });
        }

        if (!ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) {
            ForceToDefaultNaN<fsize>(code, ctx.FPCR(fpcr_controlled), result);
        }

        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Xmm xmm_a = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm nan_mask = ctx.reg_alloc.ScratchXmm();

    if constexpr (std::is_member_function_pointer_v<Function>) {
        code.movaps(result, xmm_a);
        (code.*fn)(result);
    } else {
        fn(result, xmm_a);
    }

    if (code.HasHostFeature(HostFeature::AVX)) {
        FCODE(vcmpunordp)(nan_mask, result, result);
    } else {
        code.movaps(nan_mask, result);
        FCODE(cmpunordp)(nan_mask, nan_mask);
    }

    HandleNaNs<fsize, 1>(code, ctx, fpcr_controlled, {result, xmm_a}, nan_mask, nan_handler);

    ctx.reg_alloc.DefineValue(inst, result);
}

enum class CheckInputNaN {
    Yes,
    No,
};

template<size_t fsize, template<typename> class Indexer, typename Function>
void EmitThreeOpVectorOperation(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst, Function fn, CheckInputNaN check_input_nan = CheckInputNaN::No, typename NaNHandler<fsize, Indexer, 3>::function_type nan_handler = NaNHandler<fsize, Indexer, 3>::GetDefault()) {
    static_assert(fsize == 32 || fsize == 64, "fsize must be either 32 or 64");

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();

    if (ctx.FPCR(fpcr_controlled).DN() || ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) {
        const Xbyak::Xmm xmm_a = ctx.reg_alloc.UseScratchXmm(args[0]);
        const Xbyak::Xmm xmm_b = ctx.reg_alloc.UseXmm(args[1]);

        if constexpr (std::is_member_function_pointer_v<Function>) {
            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                (code.*fn)(xmm_a, xmm_b);
            });
        } else {
            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                fn(xmm_a, xmm_b);
            });
        }

        if (!ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) {
            ForceToDefaultNaN<fsize>(code, ctx.FPCR(fpcr_controlled), xmm_a);
        }

        ctx.reg_alloc.DefineValue(inst, xmm_a);
        return;
    }

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Xmm xmm_a = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm xmm_b = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm nan_mask = ctx.reg_alloc.ScratchXmm();

    code.movaps(result, xmm_a);

    if (check_input_nan == CheckInputNaN::Yes) {
        if (code.HasHostFeature(HostFeature::AVX)) {
            FCODE(vcmpunordp)(nan_mask, xmm_a, xmm_b);
        } else {
            code.movaps(nan_mask, xmm_b);
            FCODE(cmpunordp)(nan_mask, xmm_a);
        }
    }

    if constexpr (std::is_member_function_pointer_v<Function>) {
        (code.*fn)(result, xmm_b);
    } else {
        fn(result, xmm_b);
    }

    if (check_input_nan == CheckInputNaN::Yes) {
        FCODE(cmpunordp)(nan_mask, result);
    } else if (code.HasHostFeature(HostFeature::AVX)) {
        FCODE(vcmpunordp)(nan_mask, result, result);
    } else {
        code.movaps(nan_mask, result);
        FCODE(cmpunordp)(nan_mask, nan_mask);
    }

    HandleNaNs<fsize, 2>(code, ctx, fpcr_controlled, {result, xmm_a, xmm_b}, nan_mask, nan_handler);

    ctx.reg_alloc.DefineValue(inst, result);
}

template<typename Lambda>
void EmitTwoOpFallbackWithoutRegAlloc(BlockOfCode& code, EmitContext& ctx, Xbyak::Xmm result, Xbyak::Xmm arg1, Lambda lambda, bool fpcr_controlled) {
    const auto fn = static_cast<mcl::equivalent_function_type<Lambda>*>(lambda);

    const u32 fpcr = ctx.FPCR(fpcr_controlled).Value();

    constexpr u32 stack_space = 2 * 16;
    code.sub(rsp, stack_space + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM1, ptr[rsp + ABI_SHADOW_SPACE + 0 * 16]);
    code.lea(code.ABI_PARAM2, ptr[rsp + ABI_SHADOW_SPACE + 1 * 16]);
    code.mov(code.ABI_PARAM3.cvt32(), fpcr);
    code.lea(code.ABI_PARAM4, code.ptr[code.r15 + code.GetJitStateInfo().offsetof_fpsr_exc]);

    code.movaps(xword[code.ABI_PARAM2], arg1);
    code.CallFunction(fn);
    code.movaps(result, xword[rsp + ABI_SHADOW_SPACE + 0 * 16]);

    code.add(rsp, stack_space + ABI_SHADOW_SPACE);
}

template<size_t fpcr_controlled_arg_index = 1, typename Lambda>
void EmitTwoOpFallback(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst, Lambda lambda) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm arg1 = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    ctx.reg_alloc.EndOfAllocScope();
    ctx.reg_alloc.HostCall(nullptr);

    const bool fpcr_controlled = args[fpcr_controlled_arg_index].GetImmediateU1();

    EmitTwoOpFallbackWithoutRegAlloc(code, ctx, result, arg1, lambda, fpcr_controlled);

    ctx.reg_alloc.DefineValue(inst, result);
}

template<typename Lambda>
void EmitThreeOpFallbackWithoutRegAlloc(BlockOfCode& code, EmitContext& ctx, Xbyak::Xmm result, Xbyak::Xmm arg1, Xbyak::Xmm arg2, Lambda lambda, bool fpcr_controlled) {
    const auto fn = static_cast<mcl::equivalent_function_type<Lambda>*>(lambda);

    const u32 fpcr = ctx.FPCR(fpcr_controlled).Value();

#ifdef _WIN32
    constexpr u32 stack_space = 4 * 16;
    code.sub(rsp, stack_space + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM1, ptr[rsp + ABI_SHADOW_SPACE + 1 * 16]);
    code.lea(code.ABI_PARAM2, ptr[rsp + ABI_SHADOW_SPACE + 2 * 16]);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE + 3 * 16]);
    code.mov(code.ABI_PARAM4.cvt32(), fpcr);
    code.lea(rax, code.ptr[code.r15 + code.GetJitStateInfo().offsetof_fpsr_exc]);
    code.mov(qword[rsp + ABI_SHADOW_SPACE + 0], rax);
#else
    constexpr u32 stack_space = 3 * 16;
    code.sub(rsp, stack_space + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM1, ptr[rsp + ABI_SHADOW_SPACE + 0 * 16]);
    code.lea(code.ABI_PARAM2, ptr[rsp + ABI_SHADOW_SPACE + 1 * 16]);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE + 2 * 16]);
    code.mov(code.ABI_PARAM4.cvt32(), fpcr);
    code.lea(code.ABI_PARAM5, code.ptr[code.r15 + code.GetJitStateInfo().offsetof_fpsr_exc]);
#endif

    code.movaps(xword[code.ABI_PARAM2], arg1);
    code.movaps(xword[code.ABI_PARAM3], arg2);
    code.CallFunction(fn);

#ifdef _WIN32
    code.movaps(result, xword[rsp + ABI_SHADOW_SPACE + 1 * 16]);
#else
    code.movaps(result, xword[rsp + ABI_SHADOW_SPACE + 0 * 16]);
#endif

    code.add(rsp, stack_space + ABI_SHADOW_SPACE);
}

template<typename Lambda>
void EmitThreeOpFallback(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst, Lambda lambda) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm arg1 = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm arg2 = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    ctx.reg_alloc.EndOfAllocScope();
    ctx.reg_alloc.HostCall(nullptr);

    const bool fpcr_controlled = args[2].GetImmediateU1();

    EmitThreeOpFallbackWithoutRegAlloc(code, ctx, result, arg1, arg2, lambda, fpcr_controlled);

    ctx.reg_alloc.DefineValue(inst, result);
}

enum class LoadPreviousResult {
    Yes,
    No,
};

template<LoadPreviousResult load_previous_result = LoadPreviousResult::No, typename Lambda>
void EmitFourOpFallbackWithoutRegAlloc(BlockOfCode& code, EmitContext& ctx, Xbyak::Xmm result, Xbyak::Xmm arg1, Xbyak::Xmm arg2, Xbyak::Xmm arg3, Lambda lambda, bool fpcr_controlled) {
    const auto fn = static_cast<mcl::equivalent_function_type<Lambda>*>(lambda);

#ifdef _WIN32
    constexpr u32 stack_space = 5 * 16;
    code.sub(rsp, stack_space + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM1, ptr[rsp + ABI_SHADOW_SPACE + 1 * 16]);
    code.lea(code.ABI_PARAM2, ptr[rsp + ABI_SHADOW_SPACE + 2 * 16]);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE + 3 * 16]);
    code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 4 * 16]);
    code.mov(qword[rsp + ABI_SHADOW_SPACE + 0], ctx.FPCR(fpcr_controlled).Value());
    code.lea(rax, code.ptr[code.r15 + code.GetJitStateInfo().offsetof_fpsr_exc]);
    code.mov(qword[rsp + ABI_SHADOW_SPACE + 8], rax);
#else
    constexpr u32 stack_space = 4 * 16;
    code.sub(rsp, stack_space + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM1, ptr[rsp + ABI_SHADOW_SPACE + 0 * 16]);
    code.lea(code.ABI_PARAM2, ptr[rsp + ABI_SHADOW_SPACE + 1 * 16]);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE + 2 * 16]);
    code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 3 * 16]);
    code.mov(code.ABI_PARAM5.cvt32(), ctx.FPCR(fpcr_controlled).Value());
    code.lea(code.ABI_PARAM6, code.ptr[code.r15 + code.GetJitStateInfo().offsetof_fpsr_exc]);
#endif

    if constexpr (load_previous_result == LoadPreviousResult::Yes) {
        code.movaps(xword[code.ABI_PARAM1], result);
    }
    code.movaps(xword[code.ABI_PARAM2], arg1);
    code.movaps(xword[code.ABI_PARAM3], arg2);
    code.movaps(xword[code.ABI_PARAM4], arg3);
    code.CallFunction(fn);

#ifdef _WIN32
    code.movaps(result, xword[rsp + ABI_SHADOW_SPACE + 1 * 16]);
#else
    code.movaps(result, xword[rsp + ABI_SHADOW_SPACE + 0 * 16]);
#endif

    code.add(rsp, stack_space + ABI_SHADOW_SPACE);
}

template<typename Lambda>
void EmitFourOpFallback(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst, Lambda lambda) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[3].GetImmediateU1();
    const Xbyak::Xmm arg1 = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm arg2 = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm arg3 = ctx.reg_alloc.UseXmm(args[2]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    ctx.reg_alloc.EndOfAllocScope();
    ctx.reg_alloc.HostCall(nullptr);

    EmitFourOpFallbackWithoutRegAlloc(code, ctx, result, arg1, arg2, arg3, lambda, fpcr_controlled);

    ctx.reg_alloc.DefineValue(inst, result);
}


// x86Sim: FEAT_FP16 vector arithmetic (FADD, FSUB, FMUL, FMAX, FMIN, FMLA / FMLS, FCVTZS / FCVTZU, SCVTF / UCVTF on
// .4h / .8h). Inline with F16C: halves widen to binary32 exactly (vcvtph2ps), the operation runs on eight lanes and
// vcvtps2ph rounds to binary16 once more. That gives the correctly rounded half:
//  - a sum, difference or product of two halves rounded to binary32 and then to binary16 equals its direct rounding
//    (binary32 has 24 >= 2 * 11 + 2 bits, Figueroa); the product is even exact in binary32;
//  - a fused multiply-add: the product of two halves is exact in binary32, the sum is rounded to odd in binary32
//    (round to nearest, then TwoSum's exact error decides the last bit), and a value rounded to odd with 2 bits or more
//    to spare rounds to the correctly rounded half, midpoints included;
//  - a 16-bit integer is exact in binary32 (one rounding), and truncating the binary32 of a half truncates the half.
// FPSR flags come from MXCSR as for binary32 code: vcvtps2ph raises PE / OE / UE where Arm raises IXC / OFC / UFC
// (measured: 65504 < x < 65520 rounds to 65504 with PE only, as on Arm), except that x86 detects tininess after
// rounding and Arm before. So lanes whose result can be tiny and inexact (products, fused multiply-adds: nonzero
// results at or below 2^-14) take the slow path; a sum of halves below 2^-14 is exact. The slow path (also: NaN
// operands or results, for Arm's NaN operand order and default NaN; infinite multiply-add sums; conversions out of
// range) recomputes all lanes with
// dynarmic's exact FP library (FPMulAdd, FPToFixed, FPRound, FPProcessNaNs), as does the whole operation when FPCR
// asks for FZ16 or a rounding mode other than to nearest. The checks look at the binary32 values before vcvtps2ph, so
// the fast attempt raises no flag the exact computation would not. F16C ignores MXCSR's FTZ / DAZ (FPCR.FZ; measured),
// and the binary32 values involved are never denormal. X86SIM_A64_FP16_INLINE=0: every lane through the exact path.
bool HalfInline(BlockOfCode& code, EmitContext& ctx, bool fpcr_controlled, bool needs_round_to_nearest) {
    if (!g_fp16_inline || !fpcr_controlled || !code.HasHostFeature(HostFeature::AVX2 | HostFeature::F16C)) {
        return false;
    }
    const FP::FPCR fpcr = ctx.FPCR(fpcr_controlled);
    return !fpcr.FZ16() && (!needs_round_to_nearest || fpcr.RMode() == FP::RoundingMode::ToNearest_TieEven);
}

// the exact lanes: a + b * 1.0 is one rounding of a + b with FPAdd's NaN order and zero signs; a + b * -1.0 likewise
// for a - b (a NaN b comes back unnegated, as from FPSub); a * b + 0 with the product's sign on the zero keeps an exact
// zero product's sign in every rounding mode
u16 HalfAdd(u16 a, u16 b, FP::FPCR fpcr, FP::FPSR& fpsr) {
    return FP::FPMulAdd<u16>(a, b, 0x3c00, fpcr, fpsr);
}
u16 HalfSub(u16 a, u16 b, FP::FPCR fpcr, FP::FPSR& fpsr) {
    return FP::FPMulAdd<u16>(a, b, 0xbc00, fpcr, fpsr);
}
u16 HalfMul(u16 a, u16 b, FP::FPCR fpcr, FP::FPSR& fpsr) {
    return FP::FPMulAdd<u16>(static_cast<u16>((a ^ b) & 0x8000), a, b, fpcr, fpsr);
}
// FPMax / FPMin: NaNs by FPProcessNaNs, zeros of both signs give +0 (max) / -0 (min), FZ16 flushes inputs (FPUnpack)
template<bool is_max>
u16 HalfMinMax(u16 a, u16 b, FP::FPCR fpcr, FP::FPSR& fpsr) {
    const auto [type1, sign1, value1] = FP::FPUnpack<u16>(a, fpcr, fpsr);
    const auto [type2, sign2, value2] = FP::FPUnpack<u16>(b, fpcr, fpsr);
    if (const auto r = FP::FPProcessNaNs<u16>(type1, type2, a, b, fpcr, fpsr)) {
        return *r;
    }
    const auto real = [](FP::FPType type, bool sign, const FP::FPUnpacked& v) {
        const double m = type == FP::FPType::Infinity ? std::numeric_limits<double>::infinity()
                       : type == FP::FPType::Zero     ? 0.0
                                                      : std::ldexp(static_cast<double>(v.mantissa), v.exponent - static_cast<int>(FP::normalized_point_position));
        return sign ? -m : m;
    };
    const double x = real(type1, sign1, value1), y = real(type2, sign2, value2);
    const bool first = is_max ? x > y : x < y;
    const FP::FPType type = first ? type1 : type2;
    if (type == FP::FPType::Infinity) {
        return FP::FPInfo<u16>::Infinity(first ? sign1 : sign2);
    }
    if (type == FP::FPType::Zero) {
        return FP::FPInfo<u16>::Zero(is_max ? (sign1 && sign2) : (sign1 || sign2));
    }
    return FP::FPRound<u16>(first ? value1 : value2, fpcr, fpsr);
}
// FixedToFP: zero is +0, anything else x / 2^fbits rounded once
template<bool unsigned_>
u16 HalfFromFixed(u16 x, size_t fbits, FP::FPCR fpcr, FP::RoundingMode rounding, FP::FPSR& fpsr) {
    if (x == 0) {
        return 0;
    }
    const bool sign = !unsigned_ && (x & 0x8000) != 0;
    const u64 magnitude = sign ? static_cast<u64>(0x10000 - x) : static_cast<u64>(x);
    return FP::FPRound<u16>(FP::ToNormalized(sign, -static_cast<int>(fbits), magnitude), fpcr, rounding, fpsr);
}

// the slow path of an inline operation, out of line: emit_call recomputes every lane through the exact fallback
template<typename EmitCall>
void DeferHalfSlowPath(BlockOfCode& code, EmitContext& ctx, SharedLabel slow, SharedLabel end, Xbyak::Xmm result, EmitCall emit_call) {
    ctx.deferred_emits.emplace_back([=, &code, &ctx] {
        code.L(*slow);
        code.vzeroupper();
        code.sub(rsp, 8);
        ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
        emit_call();
        ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
        code.add(rsp, 8);
        code.jmp(*end, code.T_NEAR);
    });
}

Xbyak::Ymm ScratchYmm(EmitContext& ctx) {
    return Xbyak::Ymm(ctx.reg_alloc.ScratchXmm().getIdx());
}

enum class HalfArith {
    Add,
    Sub,
    Mul,
};

template<HalfArith op>
void EmitFPVectorHalfArith(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    constexpr auto fallback = [](VectorArray<u16>& result, const VectorArray<u16>& a, const VectorArray<u16>& b, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            if constexpr (op == HalfArith::Add) {
                result[i] = HalfAdd(a[i], b[i], fpcr, fpsr);
            } else if constexpr (op == HalfArith::Sub) {
                result[i] = HalfSub(a[i], b[i], fpcr, fpsr);
            } else {
                result[i] = HalfMul(a[i], b[i], fpcr, fpsr);
            }
        }
    };

    const bool fpcr_controlled = inst->GetArg(2).GetU1();
    if (!HalfInline(code, ctx, fpcr_controlled, true)) {
        EmitThreeOpFallback(code, ctx, inst, fallback);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const Xbyak::Xmm a = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm b = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Ymm f = ScratchYmm(ctx);
    const Xbyak::Ymm t = ScratchYmm(ctx);
    SharedLabel slow = GenSharedLabel(), end = GenSharedLabel();

    code.vcvtph2ps(f, a);
    code.vcvtph2ps(t, b);
    if constexpr (op == HalfArith::Add) {
        code.vaddps(f, f, t);
    } else if constexpr (op == HalfArith::Sub) {
        code.vsubps(f, f, t);
    } else {
        code.vmulps(f, f, t);
    }
    if constexpr (op == HalfArith::Mul) {
        // nonzero products below 2^-14 (exact in binary32): |f|'s bits in [1, 0x387fffff], i.e. |f| + 0x7fffffff
        // below 0xb87fffff as signed integers
        const Xbyak::Ymm u = ScratchYmm(ctx);
        code.vpslld(u, f, 1);
        code.vpsrld(u, u, 1);
        code.vpbroadcastd(t, code.BConst<32>(dword, 0x7fffffff));
        code.vpaddd(u, u, t);
        code.vpbroadcastd(t, code.BConst<32>(dword, 0xb87fffff));
        code.vpcmpgtd(u, t, u);
        code.vcmpunordps(t, f, f);
        code.vpor(t, t, u);
    } else {
        code.vcmpunordps(t, f, f);
    }
    code.vptest(t, t);
    code.jnz(*slow, code.T_NEAR);
    code.vcvtps2ph(result, f, 0b000);  // to nearest, ties to even (HalfInline checked FPCR.RMode)
    code.L(*end);
    code.vzeroupper();

    DeferHalfSlowPath(code, ctx, slow, end, result, [=, &code, &ctx] {
        EmitThreeOpFallbackWithoutRegAlloc(code, ctx, result, a, b, fallback, true);
    });
    ctx.reg_alloc.DefineValue(inst, result);
}

template<bool is_max>
void EmitFPVectorHalfMinMax(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    constexpr auto fallback = [](VectorArray<u16>& result, const VectorArray<u16>& a, const VectorArray<u16>& b, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = HalfMinMax<is_max>(a[i], b[i], fpcr, fpsr);
        }
    };

    const bool fpcr_controlled = inst->GetArg(2).GetU1();
    if (!HalfInline(code, ctx, fpcr_controlled, false)) {
        EmitThreeOpFallback(code, ctx, inst, fallback);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const Xbyak::Xmm a = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm b = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Xmm t = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Address non_sign = code.BConst<16>(xword, 0x7fff);
    const Xbyak::Address infinity = code.BConst<16>(xword, 0x7c00);
    SharedLabel slow = GenSharedLabel(), end = GenSharedLabel();

    // NaN lanes (|x|'s bits above infinity's) take the slow path; otherwise no flags (FPMax / FPMin of numbers)
    code.vpand(t, a, non_sign);
    code.vpcmpgtw(t, t, infinity);
    code.vpand(result, b, non_sign);
    code.vpcmpgtw(result, result, infinity);
    code.vpor(t, t, result);
    code.vptest(t, t);
    code.jnz(*slow, code.T_NEAR);
    // sign-magnitude to two's-complement order (x ^ ((x >> 15) & 0x7fff): -0 just below +0), signed max / min,
    // and back (the map is its own inverse)
    code.vpsraw(t, a, 15);
    code.vpand(t, t, non_sign);
    code.vpxor(t, t, a);
    code.vpsraw(result, b, 15);
    code.vpand(result, result, non_sign);
    code.vpxor(result, result, b);
    if constexpr (is_max) {
        code.vpmaxsw(result, result, t);
    } else {
        code.vpminsw(result, result, t);
    }
    code.vpsraw(t, result, 15);
    code.vpand(t, t, non_sign);
    code.vpxor(result, result, t);
    code.L(*end);

    DeferHalfSlowPath(code, ctx, slow, end, result, [=, &code, &ctx] {
        EmitThreeOpFallbackWithoutRegAlloc(code, ctx, result, a, b, fallback, true);
    });
    ctx.reg_alloc.DefineValue(inst, result);
}

void EmitFPVectorMulAdd16Inline(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    constexpr auto fallback = [](VectorArray<u16>& result, const VectorArray<u16>& addend, const VectorArray<u16>& op1, const VectorArray<u16>& op2, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = FP::FPMulAdd<u16>(addend[i], op1[i], op2[i], fpcr, fpsr);
        }
    };

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm addend = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm op1 = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm op2 = ctx.reg_alloc.UseXmm(args[2]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Ymm c = ScratchYmm(ctx);
    const Xbyak::Ymm p = ScratchYmm(ctx);
    const Xbyak::Ymm q = ScratchYmm(ctx);
    const Xbyak::Ymm s = ScratchYmm(ctx);
    const Xbyak::Ymm t = ScratchYmm(ctx);
    const Xbyak::Ymm u = ScratchYmm(ctx);
    SharedLabel slow = GenSharedLabel(), end = GenSharedLabel();

    code.vcvtph2ps(c, addend);
    code.vcvtph2ps(p, op1);
    code.vcvtph2ps(q, op2);
    code.vmulps(p, p, q);  // exact (11 x 11 bits, no underflow)
    code.vaddps(s, p, c);  // p * q + addend rounded once to binary32
    // slow lanes: nonzero |s| <= 2^-14 (|s|'s bits in [1, 0x38800000]: + 0x7fffffff, below 0xb8800000 as signed
    // integers), infinite or NaN (bits above 0x7f7fffff); checked before TwoSum, whose s - c of an infinity would raise
    // a spurious IE
    code.vpslld(t, s, 1);
    code.vpsrld(t, t, 1);
    code.vpbroadcastd(u, code.BConst<32>(dword, 0x7f7fffff));
    code.vpcmpgtd(u, t, u);
    code.vpbroadcastd(q, code.BConst<32>(dword, 0x7fffffff));
    code.vpaddd(t, t, q);
    code.vpbroadcastd(q, code.BConst<32>(dword, 0xb8800000));
    code.vpcmpgtd(q, q, t);
    code.vpor(t, u, q);
    code.vptest(t, t);
    code.jnz(*slow, code.T_NEAR);
    // round to odd: s is the nearest binary32; TwoSum (Knuth) gives e = (p + c) - s exactly. An inexact s with an even
    // significand moves one ulp toward p + c, so it is the odd binary32 of the two around p + c. Rounding that to
    // binary16 (24 >= 11 + 2 bits) gives the correctly rounded half (Boldo and Melquiond), midpoints included. TwoSum's
    // operations are exact when s is (a' = p, b' = c, e = 0) and when s is not, vaddps already raised PE, which Arm
    // raises too (p + c is not even a binary32); every value is a multiple of 2^-48, never a binary32 denormal.
    code.vsubps(q, s, c);  // a' = s - c
    code.vsubps(t, s, q);  // b' = s - a'
    code.vsubps(q, p, q);  // da = p - a'
    code.vsubps(t, c, t);  // db = c - b'
    code.vaddps(q, q, t);  // e = da + db
    code.vxorps(t, t, t);
    code.vcmpps(p, q, t, 0x0c);  // e != 0 (NEQ_OQ)
    code.vpslld(t, s, 31);
    code.vpsrad(t, t, 31);      // odd significand
    code.vpandn(p, t, p);       // inexact and even
    code.vpxor(t, s, q);
    code.vpsrad(t, t, 31);      // -1 when e's sign is not s's, else 0
    code.vpbroadcastd(q, code.BConst<32>(dword, 1));
    code.vpor(t, t, q);         // -1 / +1: one ulp toward p + c
    code.vpand(t, t, p);
    code.vpaddd(s, s, t);
    code.vcvtps2ph(result, s, 0b000);
    code.L(*end);
    code.vzeroupper();

    DeferHalfSlowPath(code, ctx, slow, end, result, [=, &code, &ctx] {
        EmitFourOpFallbackWithoutRegAlloc(code, ctx, result, addend, op1, op2, fallback, true);
    });
    ctx.reg_alloc.DefineValue(inst, result);
}

// FCVTZS / FCVTZU (fbits 0, toward zero): lanes out of range (unsigned: not in (-1, 65536); signed: not in (-32769,
// 32768)) or NaN take the slow path (Arm saturates with IOC and no IXC); in range vcvttps2dq raises PE when inexact
template<bool unsigned_, typename Fallback>
void EmitFPVectorToFixed16Inline(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst, Fallback fallback) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm a = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Ymm f = ScratchYmm(ctx);
    const Xbyak::Ymm t = ScratchYmm(ctx);
    const Xbyak::Ymm u = ScratchYmm(ctx);
    SharedLabel slow = GenSharedLabel(), end = GenSharedLabel();

    code.vcvtph2ps(f, a);
    code.vpbroadcastd(u, code.BConst<32>(dword, unsigned_ ? 0xbf800000 : 0xc7000100));  // -1.0 / -32769.0
    code.vcmpps(t, f, u, 0x1a);                                                          // NGT_UQ
    code.vpbroadcastd(u, code.BConst<32>(dword, unsigned_ ? 0x47800000 : 0x47000000));  // 65536.0 / 32768.0
    code.vcmpps(u, f, u, 0x15);                                                          // NLT_UQ
    code.vorps(t, t, u);
    code.vptest(t, t);
    code.jnz(*slow, code.T_NEAR);
    code.vcvttps2dq(f, f);
    code.vextracti128(Xbyak::Xmm(t.getIdx()), f, 1);
    if constexpr (unsigned_) {
        code.vpackusdw(result, Xbyak::Xmm(f.getIdx()), Xbyak::Xmm(t.getIdx()));
    } else {
        code.vpackssdw(result, Xbyak::Xmm(f.getIdx()), Xbyak::Xmm(t.getIdx()));
    }
    code.L(*end);
    code.vzeroupper();

    DeferHalfSlowPath(code, ctx, slow, end, result, [=, &code, &ctx] {
        EmitTwoOpFallbackWithoutRegAlloc(code, ctx, result, a, fallback, true);
    });
    ctx.reg_alloc.DefineValue(inst, result);
}

// SCVTF / UCVTF: fbits 0 and round to nearest inline (the integer is exact in binary32, vcvtps2ph rounds it once and
// raises PE, or OE + PE from 65520 up, as Arm does); anything else per lane with FPRound
template<bool unsigned_>
void EmitFPVectorFromFixed16(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    const size_t fbits = inst->GetArg(1).GetU8();
    const auto rounding = static_cast<FP::RoundingMode>(inst->GetArg(2).GetU8());
    const bool fpcr_controlled = inst->GetArg(3).GetU1();

    if (fbits == 0 && rounding == FP::RoundingMode::ToNearest_TieEven && HalfInline(code, ctx, fpcr_controlled, true)) {
        auto args = ctx.reg_alloc.GetArgumentInfo(inst);
        const Xbyak::Xmm a = ctx.reg_alloc.UseXmm(args[0]);
        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
        const Xbyak::Ymm f = ScratchYmm(ctx);
        if constexpr (unsigned_) {
            code.vpmovzxwd(f, a);
        } else {
            code.vpmovsxwd(f, a);
        }
        code.vcvtdq2ps(f, f);
        code.vcvtps2ph(result, f, 0b000);
        code.vzeroupper();
        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    using fbits_list = mp::lift_sequence<std::make_index_sequence<17>>;
    using rounding_list = mp::list<
        mp::lift_value<FP::RoundingMode::ToNearest_TieEven>,
        mp::lift_value<FP::RoundingMode::TowardsPlusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsMinusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsZero>,
        mp::lift_value<FP::RoundingMode::ToNearest_TieAwayFromZero>>;

    static const auto lut = Common::GenerateLookupTableFromList(
        []<typename I>(I) {
            return std::pair{
                mp::lower_to_tuple_v<I>,
                Common::FptrCast(
                    [](VectorArray<u16>& output, const VectorArray<u16>& input, FP::FPCR fpcr, FP::FPSR& fpsr) {
                        constexpr size_t fbits = mp::get<0, I>::value;
                        constexpr FP::RoundingMode rounding_mode = mp::get<1, I>::value;

                        for (size_t i = 0; i < output.size(); ++i) {
                            output[i] = HalfFromFixed<unsigned_>(input[i], fbits, fpcr, rounding_mode, fpsr);
                        }
                    })};
        },
        mp::cartesian_product<fbits_list, rounding_list>{});

    EmitTwoOpFallback<3>(code, ctx, inst, lut.at(std::make_tuple(fbits, rounding)));
}

}  // anonymous namespace

template<size_t fsize>
void FPVectorAbs(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm a = ctx.reg_alloc.UseScratchXmm(args[0]);
    code.andps(a, GetNonSignMaskVector<fsize>(code));
    ctx.reg_alloc.DefineValue(inst, a);
}

void EmitX64::EmitFPVectorAbs16(EmitContext& ctx, IR::Inst* inst) {
    FPVectorAbs<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorAbs32(EmitContext& ctx, IR::Inst* inst) {
    FPVectorAbs<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorAbs64(EmitContext& ctx, IR::Inst* inst) {
    FPVectorAbs<64>(code, ctx, inst);
}

void EmitX64::EmitFPVectorAdd32(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<32, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::addps);
}

void EmitX64::EmitFPVectorAdd64(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<64, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::addpd);
}

void EmitX64::EmitFPVectorDiv32(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<32, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::divps);
}

void EmitX64::EmitFPVectorDiv64(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<64, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::divpd);
}

void EmitX64::EmitFPVectorEqual16(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpFallback(code, ctx, inst, [](VectorArray<u16>& result, const VectorArray<u16>& op1, const VectorArray<u16>& op2, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = FP::FPCompareEQ(op1[i], op2[i], fpcr, fpsr) ? 0xFFFF : 0;
        }
    });
}

void EmitX64::EmitFPVectorEqual32(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();
    const Xbyak::Xmm a = ctx.reg_alloc.UseScratchXmm(args[0]);
    const Xbyak::Xmm b = ctx.FPCR(fpcr_controlled).FZ() ? ctx.reg_alloc.UseScratchXmm(args[1]) : ctx.reg_alloc.UseXmm(args[1]);

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        DenormalsAreZero<32>(code, ctx.FPCR(fpcr_controlled), {a, b}, xmm0);
        code.cmpeqps(a, b);
    });

    ctx.reg_alloc.DefineValue(inst, a);
}

void EmitX64::EmitFPVectorEqual64(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();
    const Xbyak::Xmm a = ctx.reg_alloc.UseScratchXmm(args[0]);
    const Xbyak::Xmm b = ctx.FPCR(fpcr_controlled).FZ() ? ctx.reg_alloc.UseScratchXmm(args[1]) : ctx.reg_alloc.UseXmm(args[1]);

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        DenormalsAreZero<64>(code, ctx.FPCR(fpcr_controlled), {a, b}, xmm0);
        code.cmpeqpd(a, b);
    });

    ctx.reg_alloc.DefineValue(inst, a);
}

void EmitX64::EmitFPVectorFromHalf32(EmitContext& ctx, IR::Inst* inst) {
    const auto rounding_mode = static_cast<FP::RoundingMode>(inst->GetArg(1).GetU8());
    const bool fpcr_controlled = inst->GetArg(2).GetU1();

    if (code.HasHostFeature(HostFeature::F16C) && !ctx.FPCR().AHP() && !ctx.FPCR().FZ16()) {
        auto args = ctx.reg_alloc.GetArgumentInfo(inst);

        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
        const Xbyak::Xmm value = ctx.reg_alloc.UseXmm(args[0]);

        code.vcvtph2ps(result, value);
        ForceToDefaultNaN<32>(code, ctx.FPCR(fpcr_controlled), result);

        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    using rounding_list = mp::list<
        mp::lift_value<FP::RoundingMode::ToNearest_TieEven>,
        mp::lift_value<FP::RoundingMode::TowardsPlusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsMinusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsZero>,
        mp::lift_value<FP::RoundingMode::ToNearest_TieAwayFromZero>>;

    static const auto lut = Common::GenerateLookupTableFromList(
        []<typename I>(I) {
            return std::pair{
                mp::lower_to_tuple_v<I>,
                Common::FptrCast(
                    [](VectorArray<u32>& output, const VectorArray<u16>& input, FP::FPCR fpcr, FP::FPSR& fpsr) {
                        constexpr FP::RoundingMode rounding_mode = mp::get<0, I>::value;

                        for (size_t i = 0; i < output.size(); ++i) {
                            output[i] = FP::FPConvert<u32, u16>(input[i], fpcr, rounding_mode, fpsr);
                        }
                    })};
        },
        mp::cartesian_product<rounding_list>{});

    EmitTwoOpFallback<2>(code, ctx, inst, lut.at(std::make_tuple(rounding_mode)));
}

void EmitX64::EmitFPVectorFromSignedFixed32(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm xmm = ctx.reg_alloc.UseScratchXmm(args[0]);
    const int fbits = args[1].GetImmediateU8();
    const FP::RoundingMode rounding_mode = static_cast<FP::RoundingMode>(args[2].GetImmediateU8());
    const bool fpcr_controlled = args[3].GetImmediateU1();
    ASSERT(rounding_mode == ctx.FPCR(fpcr_controlled).RMode());

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        code.cvtdq2ps(xmm, xmm);
        if (fbits != 0) {
            code.mulps(xmm, GetVectorOf<32>(code, static_cast<u32>(127 - fbits) << 23));
        }
    });

    ctx.reg_alloc.DefineValue(inst, xmm);
}

void EmitX64::EmitFPVectorFromSignedFixed64(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm xmm = ctx.reg_alloc.UseScratchXmm(args[0]);
    const int fbits = args[1].GetImmediateU8();
    const FP::RoundingMode rounding_mode = static_cast<FP::RoundingMode>(args[2].GetImmediateU8());
    const bool fpcr_controlled = args[3].GetImmediateU1();
    ASSERT(rounding_mode == ctx.FPCR(fpcr_controlled).RMode());

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
            code.vcvtqq2pd(xmm, xmm);
        } else if (code.HasHostFeature(HostFeature::SSE41)) {
            const Xbyak::Xmm xmm_tmp = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();

            // First quadword
            code.movq(tmp, xmm);
            code.cvtsi2sd(xmm, tmp);

            // Second quadword
            code.pextrq(tmp, xmm, 1);
            code.cvtsi2sd(xmm_tmp, tmp);

            // Combine
            code.unpcklpd(xmm, xmm_tmp);
        } else {
            const Xbyak::Xmm high_xmm = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm xmm_tmp = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();

            // First quadword
            code.movhlps(high_xmm, xmm);
            code.movq(tmp, xmm);
            code.cvtsi2sd(xmm, tmp);

            // Second quadword
            code.movq(tmp, high_xmm);
            code.cvtsi2sd(xmm_tmp, tmp);

            // Combine
            code.unpcklpd(xmm, xmm_tmp);
        }

        if (fbits != 0) {
            code.mulpd(xmm, GetVectorOf<64>(code, static_cast<u64>(1023 - fbits) << 52));
        }
    });

    ctx.reg_alloc.DefineValue(inst, xmm);
}

void EmitX64::EmitFPVectorFromUnsignedFixed32(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm xmm = ctx.reg_alloc.UseScratchXmm(args[0]);
    const int fbits = args[1].GetImmediateU8();
    const FP::RoundingMode rounding_mode = static_cast<FP::RoundingMode>(args[2].GetImmediateU8());
    const bool fpcr_controlled = args[3].GetImmediateU1();
    ASSERT(rounding_mode == ctx.FPCR(fpcr_controlled).RMode());

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        if (code.HasHostFeature(HostFeature::AVX512_Ortho)) {
            code.vcvtudq2ps(xmm, xmm);
        } else {
            const Xbyak::Address mem_4B000000 = code.BConst<32>(xword, 0x4B000000);
            const Xbyak::Address mem_53000000 = code.BConst<32>(xword, 0x53000000);
            const Xbyak::Address mem_D3000080 = code.BConst<32>(xword, 0xD3000080);

            const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();

            if (code.HasHostFeature(HostFeature::AVX)) {
                code.vpblendw(tmp, xmm, mem_4B000000, 0b10101010);
                code.vpsrld(xmm, xmm, 16);
                code.vpblendw(xmm, xmm, mem_53000000, 0b10101010);
                code.vaddps(xmm, xmm, mem_D3000080);
                code.vaddps(xmm, tmp, xmm);
            } else {
                const Xbyak::Address mem_0xFFFF = code.BConst<32>(xword, 0x0000FFFF);

                code.movdqa(tmp, mem_0xFFFF);

                code.pand(tmp, xmm);
                code.por(tmp, mem_4B000000);
                code.psrld(xmm, 16);
                code.por(xmm, mem_53000000);
                code.addps(xmm, mem_D3000080);
                code.addps(xmm, tmp);
            }
        }

        if (fbits != 0) {
            code.mulps(xmm, GetVectorOf<32>(code, static_cast<u32>(127 - fbits) << 23));
        }

        if (ctx.FPCR(fpcr_controlled).RMode() == FP::RoundingMode::TowardsMinusInfinity) {
            code.pand(xmm, code.BConst<32>(xword, 0x7FFFFFFF));
        }
    });

    ctx.reg_alloc.DefineValue(inst, xmm);
}

void EmitX64::EmitFPVectorFromUnsignedFixed64(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm xmm = ctx.reg_alloc.UseScratchXmm(args[0]);
    const int fbits = args[1].GetImmediateU8();
    const FP::RoundingMode rounding_mode = static_cast<FP::RoundingMode>(args[2].GetImmediateU8());
    const bool fpcr_controlled = args[3].GetImmediateU1();
    ASSERT(rounding_mode == ctx.FPCR(fpcr_controlled).RMode());

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
            code.vcvtuqq2pd(xmm, xmm);
        } else {
            const Xbyak::Address unpack = code.Const(xword, 0x4530000043300000, 0);
            const Xbyak::Address subtrahend = code.Const(xword, 0x4330000000000000, 0x4530000000000000);

            const Xbyak::Xmm unpack_reg = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm subtrahend_reg = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm tmp1 = ctx.reg_alloc.ScratchXmm();

            if (code.HasHostFeature(HostFeature::AVX)) {
                code.vmovapd(unpack_reg, unpack);
                code.vmovapd(subtrahend_reg, subtrahend);

                code.vunpcklps(tmp1, xmm, unpack_reg);
                code.vsubpd(tmp1, tmp1, subtrahend_reg);

                code.vpermilps(xmm, xmm, 0b01001110);

                code.vunpcklps(xmm, xmm, unpack_reg);
                code.vsubpd(xmm, xmm, subtrahend_reg);

                code.vhaddpd(xmm, tmp1, xmm);
            } else {
                const Xbyak::Xmm tmp2 = ctx.reg_alloc.ScratchXmm();

                code.movapd(unpack_reg, unpack);
                code.movapd(subtrahend_reg, subtrahend);

                code.pshufd(tmp1, xmm, 0b01001110);

                code.punpckldq(xmm, unpack_reg);
                code.subpd(xmm, subtrahend_reg);
                code.pshufd(tmp2, xmm, 0b01001110);
                code.addpd(xmm, tmp2);

                code.punpckldq(tmp1, unpack_reg);
                code.subpd(tmp1, subtrahend_reg);

                code.pshufd(unpack_reg, tmp1, 0b01001110);
                code.addpd(unpack_reg, tmp1);

                code.unpcklpd(xmm, unpack_reg);
            }
        }

        if (fbits != 0) {
            code.mulpd(xmm, GetVectorOf<64>(code, static_cast<u64>(1023 - fbits) << 52));
        }

        if (ctx.FPCR(fpcr_controlled).RMode() == FP::RoundingMode::TowardsMinusInfinity) {
            code.pand(xmm, code.BConst<64>(xword, 0x7FFFFFFFFFFFFFFF));
        }
    });

    ctx.reg_alloc.DefineValue(inst, xmm);
}

void EmitX64::EmitFPVectorGreater32(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();
    const Xbyak::Xmm a = ctx.FPCR(fpcr_controlled).FZ() ? ctx.reg_alloc.UseScratchXmm(args[0]) : ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm b = ctx.reg_alloc.UseScratchXmm(args[1]);

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        DenormalsAreZero<32>(code, ctx.FPCR(fpcr_controlled), {a, b}, xmm0);
        code.cmpltps(b, a);
    });

    ctx.reg_alloc.DefineValue(inst, b);
}

void EmitX64::EmitFPVectorGreater64(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();
    const Xbyak::Xmm a = ctx.FPCR(fpcr_controlled).FZ() ? ctx.reg_alloc.UseScratchXmm(args[0]) : ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm b = ctx.reg_alloc.UseScratchXmm(args[1]);

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        DenormalsAreZero<64>(code, ctx.FPCR(fpcr_controlled), {a, b}, xmm0);
        code.cmpltpd(b, a);
    });

    ctx.reg_alloc.DefineValue(inst, b);
}

void EmitX64::EmitFPVectorGreaterEqual32(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();
    const Xbyak::Xmm a = ctx.FPCR(fpcr_controlled).FZ() ? ctx.reg_alloc.UseScratchXmm(args[0]) : ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm b = ctx.reg_alloc.UseScratchXmm(args[1]);

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        DenormalsAreZero<32>(code, ctx.FPCR(fpcr_controlled), {a, b}, xmm0);
        code.cmpleps(b, a);
    });

    ctx.reg_alloc.DefineValue(inst, b);
}

void EmitX64::EmitFPVectorGreaterEqual64(EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();
    const Xbyak::Xmm a = ctx.FPCR(fpcr_controlled).FZ() ? ctx.reg_alloc.UseScratchXmm(args[0]) : ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm b = ctx.reg_alloc.UseScratchXmm(args[1]);

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        DenormalsAreZero<64>(code, ctx.FPCR(fpcr_controlled), {a, b}, xmm0);
        code.cmplepd(b, a);
    });

    ctx.reg_alloc.DefineValue(inst, b);
}

template<size_t fsize, bool is_max>
static void EmitFPVectorMinMax(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    const bool fpcr_controlled = inst->GetArg(2).GetU1();

    if (ctx.FPCR(fpcr_controlled).DN()) {
        auto args = ctx.reg_alloc.GetArgumentInfo(inst);
        const Xbyak::Xmm result = ctx.reg_alloc.UseScratchXmm(args[0]);
        const Xbyak::Xmm xmm_b = ctx.FPCR(fpcr_controlled).FZ() ? ctx.reg_alloc.UseScratchXmm(args[1]) : ctx.reg_alloc.UseXmm(args[1]);

        const Xbyak::Xmm mask = xmm0;
        const Xbyak::Xmm eq = ctx.reg_alloc.ScratchXmm();
        const Xbyak::Xmm nan_mask = ctx.reg_alloc.ScratchXmm();

        MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
            DenormalsAreZero<fsize>(code, ctx.FPCR(fpcr_controlled), {result, xmm_b}, mask);

            if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
                constexpr FpRangeSelect range_select = is_max ? FpRangeSelect::Max : FpRangeSelect::Min;
                FCODE(vcmpp)(k1, result, xmm_b, Cmp::Unordered_Q);
                FCODE(vrangep)(result, result, xmm_b, FpRangeLUT(range_select, FpRangeSign::Preserve));
                FCODE(vblendmp)(result | k1, result, GetNaNVector<fsize>(code));
            } else if (code.HasHostFeature(HostFeature::AVX)) {
                FCODE(vcmpeqp)(mask, result, xmm_b);
                FCODE(vcmpunordp)(nan_mask, result, xmm_b);
                if constexpr (is_max) {
                    FCODE(vandp)(eq, result, xmm_b);
                    FCODE(vmaxp)(result, result, xmm_b);
                } else {
                    FCODE(vorp)(eq, result, xmm_b);
                    FCODE(vminp)(result, result, xmm_b);
                }
                FCODE(blendvp)(result, eq);
                FCODE(vblendvp)(result, result, GetNaNVector<fsize>(code), nan_mask);
            } else {
                code.movaps(mask, result);
                code.movaps(eq, result);
                code.movaps(nan_mask, result);
                FCODE(cmpneqp)(mask, xmm_b);
                FCODE(cmpordp)(nan_mask, xmm_b);

                if constexpr (is_max) {
                    code.andps(eq, xmm_b);
                    FCODE(maxp)(result, xmm_b);
                } else {
                    code.orps(eq, xmm_b);
                    FCODE(minp)(result, xmm_b);
                }

                code.andps(result, mask);
                code.andnps(mask, eq);
                code.orps(result, mask);

                code.andps(result, nan_mask);
                code.andnps(nan_mask, GetNaNVector<fsize>(code));
                code.orps(result, nan_mask);
            }
        });

        ctx.reg_alloc.DefineValue(inst, result);

        return;
    }

    EmitThreeOpVectorOperation<fsize, DefaultIndexer>(
        code, ctx, inst, [&](const Xbyak::Xmm& result, Xbyak::Xmm xmm_b) {
            const Xbyak::Xmm mask = xmm0;
            const Xbyak::Xmm eq = ctx.reg_alloc.ScratchXmm();

            if (ctx.FPCR(fpcr_controlled).FZ()) {
                const Xbyak::Xmm prev_xmm_b = xmm_b;
                xmm_b = ctx.reg_alloc.ScratchXmm();
                code.movaps(xmm_b, prev_xmm_b);
                DenormalsAreZero<fsize>(code, ctx.FPCR(fpcr_controlled), {result, xmm_b}, mask);
            }

            // What we are doing here is handling the case when the inputs are differently signed zeros.
            // x86-64 treats differently signed zeros as equal while ARM does not.
            // Thus if we AND together things that x86-64 thinks are equal we'll get the positive zero.

            // vrangep{s,d} here ends up not being significantly shorter than the AVX implementation

            if (code.HasHostFeature(HostFeature::AVX)) {
                FCODE(vcmpeqp)(mask, result, xmm_b);
                if constexpr (is_max) {
                    FCODE(vandp)(eq, result, xmm_b);
                    FCODE(vmaxp)(result, result, xmm_b);
                } else {
                    FCODE(vorp)(eq, result, xmm_b);
                    FCODE(vminp)(result, result, xmm_b);
                }
                FCODE(blendvp)(result, eq);
            } else {
                code.movaps(mask, result);
                code.movaps(eq, result);
                FCODE(cmpneqp)(mask, xmm_b);

                if constexpr (is_max) {
                    code.andps(eq, xmm_b);
                    FCODE(maxp)(result, xmm_b);
                } else {
                    code.orps(eq, xmm_b);
                    FCODE(minp)(result, xmm_b);
                }

                code.andps(result, mask);
                code.andnps(mask, eq);
                code.orps(result, mask);
            }
        },
        CheckInputNaN::Yes);
}

template<size_t fsize, bool is_max>
static void EmitFPVectorMinMaxNumeric(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    const bool fpcr_controlled = inst->GetArg(2).GetU1();

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Xmm xmm_a = ctx.reg_alloc.UseScratchXmm(args[0]);
    const Xbyak::Xmm xmm_b = ctx.reg_alloc.UseScratchXmm(args[1]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Xmm intermediate_result = ctx.reg_alloc.ScratchXmm();

    const Xbyak::Xmm tmp1 = xmm0;
    const Xbyak::Xmm tmp2 = ctx.reg_alloc.ScratchXmm();

    // NaN requirements:
    // op1     op2      result
    // SNaN    anything op1
    // !SNaN   SNaN     op2
    // QNaN    !NaN     op2
    // !NaN    QNaN     op1
    // QNaN    QNaN     op1

    if (code.HasHostFeature(HostFeature::AVX)) {
        MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
            using FPT = mcl::unsigned_integer_of_size<fsize>;

            // result = xmm_a == SNaN || xmm_b == QNaN
            {
                // evaluate xmm_b == QNaN
                FCODE(vcmpunordp)(tmp1, xmm_b, xmm_b);
                ICODE(vpsll)(tmp2, xmm_b, static_cast<u8>(fsize - FP::FPInfo<FPT>::explicit_mantissa_width));
                {
                    code.vpsrad(tmp2, tmp2, 31);
                    if constexpr (fsize == 64) {
                        code.vpshufd(tmp2, tmp2, 0b11110101);
                    }
                }
                code.vandps(result, tmp1, tmp2);

                // evaluate xmm_a == SNaN
                FCODE(vcmpunordp)(tmp1, xmm_a, xmm_a);
                ICODE(vpsll)(tmp2, xmm_a, static_cast<u8>(fsize - FP::FPInfo<FPT>::explicit_mantissa_width));
                {
                    code.vpsrad(tmp2, tmp2, 31);
                    if constexpr (fsize == 64) {
                        code.vpshufd(tmp2, tmp2, 0b11110101);
                    }
                }
                code.vandnps(tmp2, tmp2, tmp1);

                code.vorps(result, tmp2);
            }

            // Denormalization quiets SNaNs, therefore should happen after SNaN detection!
            DenormalsAreZero<fsize>(code, ctx.FPCR(fpcr_controlled), {xmm_a, xmm_b}, tmp1);

            // intermediate result = max/min(xmm_a, xmm_b)
            {
                const Xbyak::Xmm eq_mask = tmp1;
                const Xbyak::Xmm eq = tmp2;

                FCODE(vcmpeqp)(eq_mask, xmm_a, xmm_b);

                if constexpr (is_max) {
                    code.vandps(eq, xmm_a, xmm_b);
                    FCODE(vmaxp)(intermediate_result, xmm_a, xmm_b);
                } else {
                    code.vorps(eq, xmm_a, xmm_b);
                    FCODE(vminp)(intermediate_result, xmm_a, xmm_b);
                }

                code.blendvps(intermediate_result, eq);  // eq_mask is in xmm0
            }

            {
                code.vblendvps(result, intermediate_result, xmm_a, result);
            }

            if (ctx.FPCR(fpcr_controlled).DN()) {
                const Xbyak::Xmm ord_mask = tmp1;

                FCODE(vcmpunordp)(ord_mask, result, result);
                code.blendvps(result, GetNaNVector<fsize>(code));  // ord_mask is in xmm0
            } else {
                const Xbyak::Xmm nan_mask = tmp1;

                FCODE(vcmpunordp)(nan_mask, result, result);
                code.vandps(nan_mask, nan_mask, GetVectorOf<fsize, FP::FPInfo<FPT>::mantissa_msb>(code));
                code.vorps(result, result, nan_mask);
            }
        });

        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
        using FPT = mcl::unsigned_integer_of_size<fsize>;

        // result = xmm_a == SNaN || xmm_b == QNaN
        {
            // evaluate xmm_b == QNaN
            code.xorps(tmp1, tmp1);
            FCODE(cmpunordp)(tmp1, xmm_b);
            code.movaps(tmp2, xmm_b);
            ICODE(psll)(tmp2, static_cast<int>(fsize - FP::FPInfo<FPT>::explicit_mantissa_width));
            {
                code.psrad(tmp2, 31);
                if constexpr (fsize == 64) {
                    code.pshufd(tmp2, tmp2, 0b11110101);
                }
            }
            code.andps(tmp1, tmp2);

            code.movaps(result, tmp1);

            // evaluate xmm_a == SNaN
            code.xorps(tmp1, tmp1);
            FCODE(cmpunordp)(tmp1, xmm_a);
            code.movaps(tmp2, xmm_a);
            ICODE(psll)(tmp2, static_cast<int>(fsize - FP::FPInfo<FPT>::explicit_mantissa_width));
            {
                code.psrad(tmp2, 31);
                if constexpr (fsize == 64) {
                    code.pshufd(tmp2, tmp2, 0b11110101);
                }
            }
            code.andnps(tmp2, tmp1);

            code.orps(result, tmp2);
        }

        // Denormalization quiets SNaNs, therefore should happen after SNaN detection!
        DenormalsAreZero<fsize>(code, ctx.FPCR(fpcr_controlled), {xmm_a, xmm_b}, tmp1);

        // intermediate result = max/min(xmm_a, xmm_b)
        {
            const Xbyak::Xmm eq_mask = tmp1;
            const Xbyak::Xmm eq = tmp2;

            code.movaps(eq_mask, xmm_a);
            FCODE(cmpneqp)(eq_mask, xmm_b);

            code.movaps(eq, xmm_a);
            code.movaps(intermediate_result, xmm_a);
            if constexpr (is_max) {
                code.andps(eq, xmm_b);
                FCODE(maxp)(intermediate_result, xmm_b);
            } else {
                code.orps(eq, xmm_b);
                FCODE(minp)(intermediate_result, xmm_b);
            }

            code.andps(intermediate_result, eq_mask);
            code.andnps(eq_mask, eq);
            code.orps(intermediate_result, eq_mask);
        }

        {
            code.andps(xmm_a, result);
            code.andnps(result, intermediate_result);
            code.orps(result, xmm_a);
        }

        if (ctx.FPCR(fpcr_controlled).DN()) {
            const Xbyak::Xmm ord_mask = tmp1;

            code.xorps(ord_mask, ord_mask);
            FCODE(cmpordp)(ord_mask, result);

            code.andps(result, ord_mask);
            code.andnps(ord_mask, GetNaNVector<fsize>(code));
            code.orps(result, ord_mask);
        } else {
            const Xbyak::Xmm nan_mask = tmp1;

            code.xorps(nan_mask, nan_mask);
            FCODE(cmpunordp)(nan_mask, result);
            code.andps(nan_mask, GetVectorOf<fsize, FP::FPInfo<FPT>::mantissa_msb>(code));
            code.orps(result, nan_mask);
        }
    });

    ctx.reg_alloc.DefineValue(inst, result);
}

void EmitX64::EmitFPVectorMax32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMax<32, true>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMax64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMax<64, true>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMaxNumeric32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMaxNumeric<32, true>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMaxNumeric64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMaxNumeric<64, true>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMin32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMax<32, false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMin64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMax<64, false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMinNumeric32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMaxNumeric<32, false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMinNumeric64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMinMaxNumeric<64, false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMul32(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<32, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::mulps);
}

void EmitX64::EmitFPVectorMul64(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<64, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::mulpd);
}

template<typename FPT, bool needs_rounding_correction, bool needs_nan_correction>
static void EmitFPVectorMulAddFallback(VectorArray<FPT>& result, const VectorArray<FPT>& addend, const VectorArray<FPT>& op1, const VectorArray<FPT>& op2, FP::FPCR fpcr, [[maybe_unused]] FP::FPSR& fpsr) {
    for (size_t i = 0; i < result.size(); i++) {
        if constexpr (needs_rounding_correction) {
            constexpr FPT non_sign_mask = FP::FPInfo<FPT>::exponent_mask | FP::FPInfo<FPT>::mantissa_mask;
            constexpr FPT smallest_normal_number = FP::FPValue<FPT, false, FP::FPInfo<FPT>::exponent_min, 1>();
            if ((result[i] & non_sign_mask) == smallest_normal_number) {
                result[i] = FP::FPMulAdd<FPT>(addend[i], op1[i], op2[i], fpcr, fpsr);
                continue;
            }
        }
        if constexpr (needs_nan_correction) {
            if (FP::IsNaN(result[i])) {
                if (FP::IsQNaN(addend[i]) && ((FP::IsZero(op1[i], fpcr) && FP::IsInf(op2[i])) || (FP::IsInf(op1[i]) && FP::IsZero(op2[i], fpcr)))) {
                    result[i] = FP::FPInfo<FPT>::DefaultNaN();
                } else if (auto r = FP::ProcessNaNs(addend[i], op1[i], op2[i])) {
                    result[i] = *r;
                } else {
                    result[i] = FP::FPInfo<FPT>::DefaultNaN();
                }
            }
        }
    }
}


namespace {
// x86sim: half-precision fused multiply-add without the soft-float path (FPMulAdd<u16> unpacks, multiplies to
// 128 bits and rounds per lane: ~95% of an fp16 network's run time, MusicUnderstanding's rhythm model). For
// round-to-nearest-even, FZ16 off and finite operands: a half product is exact in double (11 x 11 bits) and
// the double sum rounds to the same half (where the double sum is inexact the addends are > 2^42 apart, far
// below the half's rounding point), so one correct double -> half rounding gives the fused result. Anything
// else (NaN / infinity operands, other modes) still goes to FP::FPMulAdd.
double HalfToDouble(u16 h) {
    const u64 e = (h >> 10) & 0x1f;
    const u64 m = h & 0x3ff;
    double v;
    if (e == 0) {
        v = static_cast<double>(m) * 0x1p-24;  // subnormal (or zero): exact
    } else {
        const u64 bits = ((e - 15 + 1023) << 52) | (m << 42);
        std::memcpy(&v, &bits, sizeof v);
    }
    return (h & 0x8000) ? -v : v;
}

// round a finite nonzero double (a half product + half sum: never a double subnormal) to half, nearest-even;
// inexact / overflow / underflow as Arm reports them (tininess before rounding)
u16 DoubleToHalfRN(double d, bool& inexact, bool& overflow, bool& underflow) {
    u64 bits;
    std::memcpy(&bits, &d, sizeof bits);
    const u16 sign = static_cast<u16>((bits >> 48) & 0x8000);
    const int e = static_cast<int>((bits >> 52) & 0x7ff) - 1023;
    const u64 m = (bits & ((u64{1} << 52) - 1)) | (u64{1} << 52);
    if (e > 15) {
        overflow = inexact = true;
        return sign | 0x7c00;
    }
    const int shift = e >= -14 ? 42 : 42 + (-14 - e);
    u64 q, rem, halfway;
    if (shift >= 64) {
        q = 0, rem = m, halfway = ~u64{0};  // below half the smallest subnormal: rounds to zero
    } else {
        q = m >> shift, rem = m & ((u64{1} << shift) - 1), halfway = u64{1} << (shift - 1);
    }
    if (rem != 0) {
        inexact = true;
        if (e < -14) {
            underflow = true;
        }
        if (rem > halfway || (rem == halfway && (q & 1))) {
            q++;
        }
    }
    // normal: q in [1024, 2048] (2048: rounded up into the next binade); subnormal: q in [0, 1024]
    const u32 r = e >= -14 ? (static_cast<u32>(e + 15) << 10) + static_cast<u32>(q) - 1024 : static_cast<u32>(q);
    if (r >= 0x7c00) {
        overflow = inexact = true;
        return sign | 0x7c00;
    }
    return sign | static_cast<u16>(r);
}

u16 FastHalfMulAdd(u16 addend, u16 op1, u16 op2, FP::FPCR fpcr, FP::FPSR& fpsr) {
    const auto special = [](u16 h) { return (h & 0x7c00) == 0x7c00; };
    if (fpcr.FZ16() || fpcr.RMode() != FP::RoundingMode::ToNearest_TieEven || special(addend) || special(op1) || special(op2)) {
        return FP::FPMulAdd<u16>(addend, op1, op2, fpcr, fpsr);
    }
    const double p = HalfToDouble(op1) * HalfToDouble(op2);
    const double c = HalfToDouble(addend);
    const double s = p + c;
    // TwoSum: is the double sum exact?
    const double bb = s - p;
    const double err = (p - (s - bb)) + (c - bb);
    bool inexact = err != 0, overflow = false, underflow = false;
    u16 r;
    if (s == 0) {
        // exact zero sum: IEEE sign rules (RN: +0 unless both are -0), which the double sum already has
        r = std::signbit(s) ? 0x8000 : 0;
        if (err != 0) {  // cannot happen for half inputs; be safe
            return FP::FPMulAdd<u16>(addend, op1, op2, fpcr, fpsr);
        }
    } else {
        r = DoubleToHalfRN(s, inexact, overflow, underflow);
    }
    if (inexact) {
        fpsr.IXC(true);
    }
    if (overflow) {
        fpsr.OFC(true);
    }
    if (underflow) {
        fpsr.UFC(true);
    }
    return r;
}

// eight lanes at once with F16C + FMA: the float FMA of half operands is the exact sum rounded once (the product
// is exact in float), and its rounding to half matches the fused result unless the float landed exactly on a
// half-way point (a double rounding could then go the wrong way): such lanes, and any vector with NaN / infinity
// operands, results in the half's subnormal range or above its largest value, or another FPCR, take the exact scalar path. Flags come from
// MXCSR (inexact, overflow)
__attribute__((target("avx2,fma,f16c"))) bool VectorHalfMulAdd(std::array<u16, 8>& result, const std::array<u16, 8>& addend, const std::array<u16, 8>& op1, const std::array<u16, 8>& op2, FP::FPCR fpcr, FP::FPSR& fpsr) {
    if (fpcr.FZ16() || fpcr.RMode() != FP::RoundingMode::ToNearest_TieEven) {
        return false;
    }
    const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(addend.data()));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(op1.data()));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(op2.data()));
    const __m128i expmask = _mm_set1_epi16(0x7c00);
    const __m128i special = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi16(_mm_and_si128(va, expmask), expmask), _mm_cmpeq_epi16(_mm_and_si128(v1, expmask), expmask)),
                                         _mm_cmpeq_epi16(_mm_and_si128(v2, expmask), expmask));
    if (!_mm_testz_si128(special, special)) {
        return false;
    }
    const unsigned old_csr = _mm_getcsr();
    __m256 fa = _mm256_cvtph_ps(va), f1 = _mm256_cvtph_ps(v1), f2 = _mm256_cvtph_ps(v2);
    _mm_setcsr(0x1f80);  // all exceptions masked, flags clear, round to nearest, no FTZ / DAZ
    // the barriers keep the FMA and the conversion between the MXCSR write and read (the compiler does not order
    // vector arithmetic against _mm_setcsr / _mm_getcsr)
    asm volatile("" : "+x"(fa), "+x"(f1), "+x"(f2)::"memory");
    __m256 f = _mm256_fmadd_ps(f1, f2, fa);
    __m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT);
    asm volatile("" : "+x"(f), "+x"(h)::"memory");
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(old_csr);
    // results at or below the smallest normal half: Arm's underflow flag needs per-lane exactness (F16C reports no
    // underflow), so the whole vector goes the scalar way
    const __m256 absf = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), f);
    const __m256 tiny = _mm256_and_ps(_mm256_cmp_ps(absf, _mm256_set1_ps(0x1p-14f), _CMP_LE_OQ), _mm256_cmp_ps(absf, _mm256_setzero_ps(), _CMP_NEQ_OQ));
    // above the largest half: F16C flags overflow for |f| in (65504, 65520), which Arm rounds down without one
    const __m256 huge = _mm256_cmp_ps(absf, _mm256_set1_ps(65504.0f), _CMP_GT_OQ);
    if (_mm256_movemask_ps(_mm256_or_ps(tiny, huge))) {
        return false;
    }
    // a half-way point: f is not a half value, and 2f - hf (the other neighbour) is one
    const __m256 hf = _mm256_cvtph_ps(h);
    const __m256 other = _mm256_sub_ps(_mm256_add_ps(f, f), hf);
    const __m256 other_rt = _mm256_cvtph_ps(_mm256_cvtps_ph(other, _MM_FROUND_TO_NEAREST_INT));
    const __m256 tie = _mm256_and_ps(_mm256_cmp_ps(f, hf, _CMP_NEQ_UQ), _mm256_cmp_ps(other, other_rt, _CMP_EQ_OQ));
    const int tie_lanes = _mm256_movemask_ps(tie);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(result.data()), h);
    // (the scalar redo below sets its own flags; MXCSR's for those lanes are the same events)
    if (csr & 0x20) {
        fpsr.IXC(true);
    }
    if (csr & 0x08) {
        fpsr.OFC(true);
    }
    for (int i = 0; i < 8; i++) {
        if (tie_lanes & (1 << i)) {
            result[i] = FastHalfMulAdd(addend[i], op1[i], op2[i], fpcr, fpsr);
        }
    }
    return true;
}
const bool g_vector_half_fma = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}  // namespace

template<size_t fsize>
void EmitFPVectorMulAdd(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;

    if constexpr (fsize == 16) {
        if (HalfInline(code, ctx, inst->GetArg(3).GetU1(), true) && code.HasHostFeature(HostFeature::FMA)) {
            EmitFPVectorMulAdd16Inline(code, ctx, inst);
            return;
        }
    }

    const auto fallback_fn = [](VectorArray<FPT>& result, const VectorArray<FPT>& addend, const VectorArray<FPT>& op1, const VectorArray<FPT>& op2, FP::FPCR fpcr, FP::FPSR& fpsr) {
        if constexpr (fsize == 16) {
            if (g_vector_half_fma && VectorHalfMulAdd(result, addend, op1, op2, fpcr, fpsr)) {
                return;
            }
        }
        for (size_t i = 0; i < result.size(); i++) {
            if constexpr (fsize == 16) {
                result[i] = FastHalfMulAdd(addend[i], op1[i], op2[i], fpcr, fpsr);
            } else {
                result[i] = FP::FPMulAdd<FPT>(addend[i], op1[i], op2[i], fpcr, fpsr);
            }
        }
    };

    if constexpr (fsize != 16) {
        const bool fpcr_controlled = inst->GetArg(3).GetU1();
        const bool needs_rounding_correction = ctx.FPCR(fpcr_controlled).FZ();
        const bool needs_nan_correction = !(ctx.FPCR(fpcr_controlled).DN() || ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN));

        if (code.HasHostFeature(HostFeature::FMA) && !needs_rounding_correction && !needs_nan_correction) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);

            const Xbyak::Xmm result = ctx.reg_alloc.UseScratchXmm(args[0]);
            const Xbyak::Xmm xmm_b = ctx.reg_alloc.UseXmm(args[1]);
            const Xbyak::Xmm xmm_c = ctx.reg_alloc.UseXmm(args[2]);

            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                FCODE(vfmadd231p)(result, xmm_b, xmm_c);
                ForceToDefaultNaN<fsize>(code, ctx.FPCR(fpcr_controlled), result);
            });

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }

        if (code.HasHostFeature(HostFeature::FMA | HostFeature::AVX)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);

            const Xbyak::Xmm xmm_a = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm xmm_b = ctx.reg_alloc.UseXmm(args[1]);
            const Xbyak::Xmm xmm_c = ctx.reg_alloc.UseXmm(args[2]);
            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();

            SharedLabel end = GenSharedLabel(), fallback = GenSharedLabel();

            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                code.movaps(result, xmm_a);
                FCODE(vfmadd231p)(result, xmm_b, xmm_c);

                if (needs_rounding_correction && needs_nan_correction) {
                    code.vandps(tmp, result, GetNonSignMaskVector<fsize>(code));
                    FCODE(vcmpeq_uqp)(tmp, tmp, GetSmallestNormalVector<fsize>(code));
                } else if (needs_rounding_correction) {
                    code.vandps(tmp, result, GetNonSignMaskVector<fsize>(code));
                    ICODE(vpcmpeq)(tmp, tmp, GetSmallestNormalVector<fsize>(code));
                } else if (needs_nan_correction) {
                    FCODE(vcmpunordp)(tmp, result, result);
                }
                code.vptest(tmp, tmp);
                code.jnz(*fallback, code.T_NEAR);
                code.L(*end);
                ForceToDefaultNaN<fsize>(code, ctx.FPCR(fpcr_controlled), result);
            });

            ctx.deferred_emits.emplace_back([=, &code, &ctx] {
                code.L(*fallback);
                code.sub(rsp, 8);
                ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                if (needs_rounding_correction && needs_nan_correction) {
                    EmitFourOpFallbackWithoutRegAlloc<LoadPreviousResult::Yes>(code, ctx, result, xmm_a, xmm_b, xmm_c, EmitFPVectorMulAddFallback<FPT, true, true>, fpcr_controlled);
                } else if (needs_rounding_correction) {
                    EmitFourOpFallbackWithoutRegAlloc<LoadPreviousResult::Yes>(code, ctx, result, xmm_a, xmm_b, xmm_c, EmitFPVectorMulAddFallback<FPT, true, false>, fpcr_controlled);
                } else if (needs_nan_correction) {
                    EmitFourOpFallbackWithoutRegAlloc<LoadPreviousResult::Yes>(code, ctx, result, xmm_a, xmm_b, xmm_c, EmitFPVectorMulAddFallback<FPT, false, true>, fpcr_controlled);
                }
                ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                code.add(rsp, 8);
                code.jmp(*end, code.T_NEAR);
            });

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }

        if (ctx.HasOptimization(OptimizationFlag::Unsafe_UnfuseFMA)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);

            const Xbyak::Xmm operand1 = ctx.reg_alloc.UseScratchXmm(args[0]);
            const Xbyak::Xmm operand2 = ctx.reg_alloc.UseScratchXmm(args[1]);
            const Xbyak::Xmm operand3 = ctx.reg_alloc.UseXmm(args[2]);

            FCODE(mulp)(operand2, operand3);
            FCODE(addp)(operand1, operand2);

            ctx.reg_alloc.DefineValue(inst, operand1);
            return;
        }
    }

    EmitFourOpFallback(code, ctx, inst, fallback_fn);
}

void EmitX64::EmitFPVectorMulAdd16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMulAdd<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMulAdd32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMulAdd<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMulAdd64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMulAdd<64>(code, ctx, inst);
}

template<size_t fsize>
static void EmitFPVectorMulX(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool fpcr_controlled = args[2].GetImmediateU1();

    if (ctx.FPCR(fpcr_controlled).DN() && code.HasHostFeature(HostFeature::AVX)) {
        const Xbyak::Xmm result = ctx.reg_alloc.UseScratchXmm(args[0]);
        const Xbyak::Xmm operand = ctx.reg_alloc.UseXmm(args[1]);
        const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();
        const Xbyak::Xmm twos = ctx.reg_alloc.ScratchXmm();

        MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
            FCODE(vcmpunordp)(xmm0, result, operand);
            FCODE(vxorp)(twos, result, operand);
            FCODE(mulp)(result, operand);
            FCODE(andp)(twos, GetNegativeZeroVector<fsize>(code));
            FCODE(vcmpunordp)(tmp, result, result);
            FCODE(blendvp)(result, GetNaNVector<fsize>(code));
            FCODE(orp)(twos, GetVectorOf<fsize, false, 0, 2>(code));
            FCODE(andnp)(xmm0, tmp);
            FCODE(blendvp)(result, twos);
        });

        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::Xmm xmm_a = ctx.reg_alloc.UseXmm(args[0]);
    const Xbyak::Xmm xmm_b = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm nan_mask = ctx.reg_alloc.ScratchXmm();

    code.movaps(nan_mask, xmm_b);
    code.movaps(result, xmm_a);
    FCODE(cmpunordp)(nan_mask, xmm_a);
    FCODE(mulp)(result, xmm_b);
    FCODE(cmpunordp)(nan_mask, result);

    const auto nan_handler = Common::FptrCast(
        [](std::array<VectorArray<FPT>, 3>& values, FP::FPCR fpcr) {
            VectorArray<FPT>& result = values[0];
            for (size_t elementi = 0; elementi < result.size(); ++elementi) {
                if (auto r = FP::ProcessNaNs(values[1][elementi], values[2][elementi])) {
                    result[elementi] = fpcr.DN() ? FP::FPInfo<FPT>::DefaultNaN() : *r;
                } else if (FP::IsNaN(result[elementi])) {
                    const FPT sign = (values[1][elementi] ^ values[2][elementi]) & FP::FPInfo<FPT>::sign_mask;
                    result[elementi] = sign | FP::FPValue<FPT, false, 0, 2>();
                }
            }
        });

    HandleNaNs<fsize, 2>(code, ctx, fpcr_controlled, {result, xmm_a, xmm_b}, nan_mask, nan_handler);

    ctx.reg_alloc.DefineValue(inst, result);
}

void EmitX64::EmitFPVectorMulX32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMulX<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMulX64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorMulX<64>(code, ctx, inst);
}

template<size_t fsize>
void FPVectorNeg(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;
    constexpr FPT sign_mask = FP::FPInfo<FPT>::sign_mask;

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const Xbyak::Xmm a = ctx.reg_alloc.UseScratchXmm(args[0]);
    const Xbyak::Address mask = code.BConst<fsize>(xword, sign_mask);

    code.xorps(a, mask);

    ctx.reg_alloc.DefineValue(inst, a);
}

void EmitX64::EmitFPVectorNeg16(EmitContext& ctx, IR::Inst* inst) {
    FPVectorNeg<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorNeg32(EmitContext& ctx, IR::Inst* inst) {
    FPVectorNeg<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorNeg64(EmitContext& ctx, IR::Inst* inst) {
    FPVectorNeg<64>(code, ctx, inst);
}

void EmitX64::EmitFPVectorPairedAdd32(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<32, PairedIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::haddps);
}

void EmitX64::EmitFPVectorPairedAdd64(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<64, PairedIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::haddpd);
}

void EmitX64::EmitFPVectorPairedAddLower32(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<32, PairedLowerIndexer>(code, ctx, inst, [&](Xbyak::Xmm result, Xbyak::Xmm xmm_b) {
        const Xbyak::Xmm zero = ctx.reg_alloc.ScratchXmm();
        code.xorps(zero, zero);
        code.punpcklqdq(result, xmm_b);
        code.haddps(result, zero);
    });
}

void EmitX64::EmitFPVectorPairedAddLower64(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<64, PairedLowerIndexer>(code, ctx, inst, [&](Xbyak::Xmm result, Xbyak::Xmm xmm_b) {
        const Xbyak::Xmm zero = ctx.reg_alloc.ScratchXmm();
        code.xorps(zero, zero);
        code.punpcklqdq(result, xmm_b);
        code.haddpd(result, zero);
    });
}

template<size_t fsize>
static void EmitRecipEstimate(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;

    if constexpr (fsize != 16) {
        if (ctx.HasOptimization(OptimizationFlag::Unsafe_ReducedErrorFP)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);
            const Xbyak::Xmm operand = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();

            if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
                FCODE(vrcp14p)(result, operand);
            } else {
                if constexpr (fsize == 32) {
                    code.rcpps(result, operand);
                } else {
                    code.cvtpd2ps(result, operand);
                    code.rcpps(result, result);
                    code.cvtps2pd(result, result);
                }
            }

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }
    }

    EmitTwoOpFallback(code, ctx, inst, [](VectorArray<FPT>& result, const VectorArray<FPT>& operand, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = FP::FPRecipEstimate<FPT>(operand[i], fpcr, fpsr);
        }
    });
}

void EmitX64::EmitFPVectorRecipEstimate16(EmitContext& ctx, IR::Inst* inst) {
    EmitRecipEstimate<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRecipEstimate32(EmitContext& ctx, IR::Inst* inst) {
    EmitRecipEstimate<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRecipEstimate64(EmitContext& ctx, IR::Inst* inst) {
    EmitRecipEstimate<64>(code, ctx, inst);
}

template<size_t fsize>
static void EmitRecipStepFused(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;

    const auto fallback_fn = [](VectorArray<FPT>& result, const VectorArray<FPT>& op1, const VectorArray<FPT>& op2, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = FP::FPRecipStepFused<FPT>(op1[i], op2[i], fpcr, fpsr);
        }
    };

    if constexpr (fsize != 16) {
        if (code.HasHostFeature(HostFeature::FMA | HostFeature::AVX) && ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);
            const bool fpcr_controlled = args[2].GetImmediateU1();

            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm operand1 = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm operand2 = ctx.reg_alloc.UseXmm(args[1]);

            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                code.movaps(result, GetVectorOf<fsize, false, 0, 2>(code));
                FCODE(vfnmadd231p)(result, operand1, operand2);
            });

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }

        if (code.HasHostFeature(HostFeature::FMA | HostFeature::AVX)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);
            const bool fpcr_controlled = args[2].GetImmediateU1();

            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm operand1 = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm operand2 = ctx.reg_alloc.UseXmm(args[1]);
            const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();

            SharedLabel end = GenSharedLabel(), fallback = GenSharedLabel();

            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                code.movaps(result, GetVectorOf<fsize, false, 0, 2>(code));
                FCODE(vfnmadd231p)(result, operand1, operand2);

                FCODE(vcmpunordp)(tmp, result, result);
                code.vptest(tmp, tmp);
                code.jnz(*fallback, code.T_NEAR);
                code.L(*end);
            });

            ctx.deferred_emits.emplace_back([=, &code, &ctx] {
                code.L(*fallback);
                code.sub(rsp, 8);
                ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                EmitThreeOpFallbackWithoutRegAlloc(code, ctx, result, operand1, operand2, fallback_fn, fpcr_controlled);
                ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                code.add(rsp, 8);
                code.jmp(*end, code.T_NEAR);
            });

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }

        if (ctx.HasOptimization(OptimizationFlag::Unsafe_UnfuseFMA)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);

            const Xbyak::Xmm operand1 = ctx.reg_alloc.UseScratchXmm(args[0]);
            const Xbyak::Xmm operand2 = ctx.reg_alloc.UseXmm(args[1]);
            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();

            code.movaps(result, GetVectorOf<fsize, false, 0, 2>(code));
            FCODE(mulp)(operand1, operand2);
            FCODE(subp)(result, operand1);

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }
    }

    EmitThreeOpFallback(code, ctx, inst, fallback_fn);
}

void EmitX64::EmitFPVectorRecipStepFused16(EmitContext& ctx, IR::Inst* inst) {
    EmitRecipStepFused<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRecipStepFused32(EmitContext& ctx, IR::Inst* inst) {
    EmitRecipStepFused<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRecipStepFused64(EmitContext& ctx, IR::Inst* inst) {
    EmitRecipStepFused<64>(code, ctx, inst);
}

template<size_t fsize>
void EmitFPVectorRoundInt(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    const auto rounding = static_cast<FP::RoundingMode>(inst->GetArg(1).GetU8());
    const bool exact = inst->GetArg(2).GetU1();

    if constexpr (fsize != 16) {
        // x86Sim Speed 34: every mode inline (FRINTA / FRINTX were software calls); see emit_x64_frint.h.
        if (code.HasHostFeature(HostFeature::SSE41) && (fsize == 32 || code.HasHostFeature(HostFeature::SSE42))) {
            EmitTwoOpVectorOperation<fsize, DefaultIndexer, 3>(code, ctx, inst, [&](const Xbyak::Xmm& result, const Xbyak::Xmm& xmm_a) {
                const Xbyak::Xmm a = ctx.reg_alloc.ScratchXmm(), b = ctx.reg_alloc.ScratchXmm();
                code.movaps(result, xmm_a);
                EmitFrint<fsize, true>(code, result, a, b, rounding, exact);
            });

            return;
        }
    }

    using rounding_list = mp::list<
        mp::lift_value<FP::RoundingMode::ToNearest_TieEven>,
        mp::lift_value<FP::RoundingMode::TowardsPlusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsMinusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsZero>,
        mp::lift_value<FP::RoundingMode::ToNearest_TieAwayFromZero>>;
    using exact_list = mp::list<std::true_type, std::false_type>;

    static const auto lut = Common::GenerateLookupTableFromList(
        []<typename I>(I) {
            using FPT = mcl::unsigned_integer_of_size<fsize>;  // WORKAROUND: For issue 678 on MSVC
            return std::pair{
                mp::lower_to_tuple_v<I>,
                Common::FptrCast(
                    [](VectorArray<FPT>& output, const VectorArray<FPT>& input, FP::FPCR fpcr, FP::FPSR& fpsr) {
                        constexpr FP::RoundingMode rounding_mode = mp::get<0, I>::value;
                        constexpr bool exact = mp::get<1, I>::value;

                        for (size_t i = 0; i < output.size(); ++i) {
                            output[i] = static_cast<FPT>(FP::FPRoundInt<FPT>(input[i], fpcr, rounding_mode, exact, fpsr));
                        }
                    })};
        },
        mp::cartesian_product<rounding_list, exact_list>{});

    EmitTwoOpFallback<3>(code, ctx, inst, lut.at(std::make_tuple(rounding, exact)));
}

void EmitX64::EmitFPVectorRoundInt16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorRoundInt<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRoundInt32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorRoundInt<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRoundInt64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorRoundInt<64>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRoundIntBounded32(EmitContext& ctx, IR::Inst* inst) {
    auto fn = FP::GetFPRoundIntBoundedFn<u32>(inst->GetArg(1).GetU1(), inst->GetArg(2).GetU1());
    EmitTwoOpFallback<3>(code, ctx, inst, fn);
}

void EmitX64::EmitFPVectorRoundIntBounded64(EmitContext& ctx, IR::Inst* inst) {
    auto fn = FP::GetFPRoundIntBoundedFn<u64>(inst->GetArg(1).GetU1(), inst->GetArg(2).GetU1());
    EmitTwoOpFallback<3>(code, ctx, inst, fn);
}

template<size_t fsize>
static void EmitRSqrtEstimate(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;

    const auto fallback_fn = [](VectorArray<FPT>& result, const VectorArray<FPT>& operand, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = FP::FPRSqrtEstimate<FPT>(operand[i], fpcr, fpsr);
        }
    };

    if constexpr (fsize != 16) {
        if (ctx.HasOptimization(OptimizationFlag::Unsafe_ReducedErrorFP)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);
            const Xbyak::Xmm operand = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();

            if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
                FCODE(vrsqrt14p)(result, operand);
            } else {
                if constexpr (fsize == 32) {
                    code.rsqrtps(result, operand);
                } else {
                    code.cvtpd2ps(result, operand);
                    code.rsqrtps(result, result);
                    code.cvtps2pd(result, result);
                }
            }

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }

        if (code.HasHostFeature(HostFeature::AVX)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);
            const bool fpcr_controlled = args[1].GetImmediateU1();

            const Xbyak::Xmm operand = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm value = ctx.reg_alloc.ScratchXmm();

            SharedLabel bad_values = GenSharedLabel(), end = GenSharedLabel();

            code.movaps(value, operand);

            code.movaps(xmm0, GetVectorOf<fsize, (fsize == 32 ? 0xFFFF8000 : 0xFFFF'F000'0000'0000)>(code));
            code.pand(value, xmm0);
            code.por(value, GetVectorOf<fsize, (fsize == 32 ? 0x00008000 : 0x0000'1000'0000'0000)>(code));

            // Detect NaNs, negatives, zeros, denormals and infinities
            FCODE(vcmpnge_uqp)(result, value, GetVectorOf<fsize, (FPT(1) << FP::FPInfo<FPT>::explicit_mantissa_width)>(code));
            code.vptest(result, result);
            code.jnz(*bad_values, code.T_NEAR);

            FCODE(sqrtp)(value, value);
            code.vmovaps(result, GetVectorOf<fsize, FP::FPValue<FPT, false, 0, 1>()>(code));
            FCODE(divp)(result, value);

            ICODE(padd)(result, GetVectorOf<fsize, (fsize == 32 ? 0x00004000 : 0x0000'0800'0000'0000)>(code));
            code.pand(result, xmm0);

            code.L(*end);

            ctx.deferred_emits.emplace_back([=, &code, &ctx] {
                code.L(*bad_values);
                code.sub(rsp, 8);
                ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                EmitTwoOpFallbackWithoutRegAlloc(code, ctx, result, operand, fallback_fn, fpcr_controlled);
                ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                code.add(rsp, 8);
                code.jmp(*end, code.T_NEAR);
            });

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }
    }

    EmitTwoOpFallback(code, ctx, inst, fallback_fn);
}

void EmitX64::EmitFPVectorRSqrtEstimate16(EmitContext& ctx, IR::Inst* inst) {
    EmitRSqrtEstimate<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRSqrtEstimate32(EmitContext& ctx, IR::Inst* inst) {
    EmitRSqrtEstimate<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRSqrtEstimate64(EmitContext& ctx, IR::Inst* inst) {
    EmitRSqrtEstimate<64>(code, ctx, inst);
}

template<size_t fsize>
static void EmitRSqrtStepFused(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    using FPT = mcl::unsigned_integer_of_size<fsize>;

    const auto fallback_fn = [](VectorArray<FPT>& result, const VectorArray<FPT>& op1, const VectorArray<FPT>& op2, FP::FPCR fpcr, FP::FPSR& fpsr) {
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = FP::FPRSqrtStepFused<FPT>(op1[i], op2[i], fpcr, fpsr);
        }
    };

    if constexpr (fsize != 16) {
        if (code.HasHostFeature(HostFeature::FMA | HostFeature::AVX) && ctx.HasOptimization(OptimizationFlag::Unsafe_InaccurateNaN)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);
            const bool fpcr_controlled = args[2].GetImmediateU1();

            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm operand1 = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm operand2 = ctx.reg_alloc.UseXmm(args[1]);

            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                code.vmovaps(result, GetVectorOf<fsize, false, 0, 3>(code));
                FCODE(vfnmadd231p)(result, operand1, operand2);
                FCODE(vmulp)(result, result, GetVectorOf<fsize, false, -1, 1>(code));
            });

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }

        if (code.HasHostFeature(HostFeature::FMA | HostFeature::AVX)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);
            const bool fpcr_controlled = args[2].GetImmediateU1();

            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm operand1 = ctx.reg_alloc.UseXmm(args[0]);
            const Xbyak::Xmm operand2 = ctx.reg_alloc.UseXmm(args[1]);
            const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();
            const Xbyak::Xmm mask = ctx.reg_alloc.ScratchXmm();

            SharedLabel end = GenSharedLabel(), fallback = GenSharedLabel();

            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                code.vmovaps(result, GetVectorOf<fsize, false, 0, 3>(code));
                FCODE(vfnmadd231p)(result, operand1, operand2);

                // An explanation for this is given in EmitFPRSqrtStepFused.
                code.vmovaps(mask, GetVectorOf<fsize, (fsize == 32 ? 0x7f000000 : 0x7fe0000000000000)>(code));
                FCODE(vandp)(tmp, result, mask);
                ICODE(vpcmpeq)(tmp, tmp, mask);
                code.ptest(tmp, tmp);
                code.jnz(*fallback, code.T_NEAR);

                FCODE(vmulp)(result, result, GetVectorOf<fsize, false, -1, 1>(code));
                code.L(*end);
            });

            ctx.deferred_emits.emplace_back([=, &code, &ctx] {
                code.L(*fallback);
                code.sub(rsp, 8);
                ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                EmitThreeOpFallbackWithoutRegAlloc(code, ctx, result, operand1, operand2, fallback_fn, fpcr_controlled);
                ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, HostLocXmmIdx(result.getIdx()));
                code.add(rsp, 8);
                code.jmp(*end, code.T_NEAR);
            });

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }

        if (ctx.HasOptimization(OptimizationFlag::Unsafe_UnfuseFMA)) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);

            const Xbyak::Xmm operand1 = ctx.reg_alloc.UseScratchXmm(args[0]);
            const Xbyak::Xmm operand2 = ctx.reg_alloc.UseXmm(args[1]);
            const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();

            code.movaps(result, GetVectorOf<fsize, false, 0, 3>(code));
            FCODE(mulp)(operand1, operand2);
            FCODE(subp)(result, operand1);
            FCODE(mulp)(result, GetVectorOf<fsize, false, -1, 1>(code));

            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }
    }

    EmitThreeOpFallback(code, ctx, inst, fallback_fn);
}

void EmitX64::EmitFPVectorRSqrtStepFused16(EmitContext& ctx, IR::Inst* inst) {
    EmitRSqrtStepFused<16>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRSqrtStepFused32(EmitContext& ctx, IR::Inst* inst) {
    EmitRSqrtStepFused<32>(code, ctx, inst);
}

void EmitX64::EmitFPVectorRSqrtStepFused64(EmitContext& ctx, IR::Inst* inst) {
    EmitRSqrtStepFused<64>(code, ctx, inst);
}

void EmitX64::EmitFPVectorSqrt32(EmitContext& ctx, IR::Inst* inst) {
    EmitTwoOpVectorOperation<32, DefaultIndexer>(code, ctx, inst, [this](const Xbyak::Xmm& result, const Xbyak::Xmm& operand) {
        code.sqrtps(result, operand);
    });
}

void EmitX64::EmitFPVectorSqrt64(EmitContext& ctx, IR::Inst* inst) {
    EmitTwoOpVectorOperation<64, DefaultIndexer>(code, ctx, inst, [this](const Xbyak::Xmm& result, const Xbyak::Xmm& operand) {
        code.sqrtpd(result, operand);
    });
}

void EmitX64::EmitFPVectorSub32(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<32, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::subps);
}

void EmitX64::EmitFPVectorSub64(EmitContext& ctx, IR::Inst* inst) {
    EmitThreeOpVectorOperation<64, DefaultIndexer>(code, ctx, inst, &Xbyak::CodeGenerator::subpd);
}

void EmitX64::EmitFPVectorToHalf32(EmitContext& ctx, IR::Inst* inst) {
    const auto rounding_mode = static_cast<FP::RoundingMode>(inst->GetArg(1).GetU8());
    const bool fpcr_controlled = inst->GetArg(2).GetU1();

    if (code.HasHostFeature(HostFeature::F16C) && !ctx.FPCR().AHP() && !ctx.FPCR().FZ16()) {
        auto args = ctx.reg_alloc.GetArgumentInfo(inst);
        const auto round_imm = ConvertRoundingModeToX64Immediate(rounding_mode);

        const Xbyak::Xmm result = ctx.reg_alloc.UseScratchXmm(args[0]);

        ForceToDefaultNaN<32>(code, ctx.FPCR(fpcr_controlled), result);
        code.vcvtps2ph(result, result, static_cast<u8>(*round_imm));

        ctx.reg_alloc.DefineValue(inst, result);
        return;
    }

    using rounding_list = mp::list<
        mp::lift_value<FP::RoundingMode::ToNearest_TieEven>,
        mp::lift_value<FP::RoundingMode::TowardsPlusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsMinusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsZero>,
        mp::lift_value<FP::RoundingMode::ToNearest_TieAwayFromZero>>;

    static const auto lut = Common::GenerateLookupTableFromList(
        []<typename I>(I) {
            return std::pair{
                mp::lower_to_tuple_v<I>,
                Common::FptrCast(
                    [](VectorArray<u16>& output, const VectorArray<u32>& input, FP::FPCR fpcr, FP::FPSR& fpsr) {
                        constexpr FP::RoundingMode rounding_mode = mp::get<0, I>::value;

                        for (size_t i = 0; i < output.size(); ++i) {
                            if (i < input.size()) {
                                output[i] = FP::FPConvert<u16, u32>(input[i], fpcr, rounding_mode, fpsr);
                            } else {
                                output[i] = 0;
                            }
                        }
                    })};
        },
        mp::cartesian_product<rounding_list>{});

    EmitTwoOpFallback<2>(code, ctx, inst, lut.at(std::make_tuple(rounding_mode)));
}

template<size_t fsize, bool unsigned_>
void EmitFPVectorToFixed(BlockOfCode& code, EmitContext& ctx, IR::Inst* inst) {
    const size_t fbits = inst->GetArg(1).GetU8();
    const auto rounding = static_cast<FP::RoundingMode>(inst->GetArg(2).GetU8());
    [[maybe_unused]] const bool fpcr_controlled = inst->GetArg(3).GetU1();

    if constexpr (fsize != 16) {
        // x86Sim Speed 34: FCVTAS / FCVTAU (ties away) inline as well (emit_x64_frint.h).
        const bool tie_away = rounding == FP::RoundingMode::ToNearest_TieAwayFromZero;
        if (code.HasHostFeature(HostFeature::SSE41) && (!tie_away || fsize == 32 || code.HasHostFeature(HostFeature::SSE42))) {
            auto args = ctx.reg_alloc.GetArgumentInfo(inst);

            const Xbyak::Xmm src = ctx.reg_alloc.UseScratchXmm(args[0]);
            Xbyak::Xmm ta, tb;
            if (tie_away) {
                ta = ctx.reg_alloc.ScratchXmm();
                tb = ctx.reg_alloc.ScratchXmm();
            }

            MaybeStandardFPSCRValue(code, ctx, fpcr_controlled, [&] {
                const int round_imm = [&] {
                    switch (rounding) {
                    case FP::RoundingMode::ToNearest_TieEven:
                    default:
                        return 0b00;
                    case FP::RoundingMode::TowardsPlusInfinity:
                        return 0b10;
                    case FP::RoundingMode::TowardsMinusInfinity:
                        return 0b01;
                    case FP::RoundingMode::TowardsZero:
                        return 0b11;
                    }
                }();

                const auto perform_conversion = [&code, &ctx](const Xbyak::Xmm& src) {
                    // MSVC doesn't allow us to use a [&] capture, so we have to do this instead.
                    (void)ctx;

                    if constexpr (fsize == 32) {
                        code.cvttps2dq(src, src);
                    } else {
                        if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
                            code.vcvttpd2qq(src, src);
                        } else {
                            const Xbyak::Reg64 hi = ctx.reg_alloc.ScratchGpr();
                            const Xbyak::Reg64 lo = ctx.reg_alloc.ScratchGpr();

                            code.cvttsd2si(lo, src);
                            code.punpckhqdq(src, src);
                            code.cvttsd2si(hi, src);
                            code.movq(src, lo);
                            code.pinsrq(src, hi, 1);

                            ctx.reg_alloc.Release(hi);
                            ctx.reg_alloc.Release(lo);
                        }
                    }
                };

                if (fbits != 0) {
                    const u64 scale_factor = fsize == 32
                                               ? static_cast<u64>(fbits + 127) << 23
                                               : static_cast<u64>(fbits + 1023) << 52;
                    FCODE(mulp)(src, GetVectorOf<fsize>(code, scale_factor));
                }

                if (tie_away) {
                    EmitFrint<fsize, true>(code, src, ta, tb, rounding, true);
                } else {
                    FCODE(roundp)(src, src, static_cast<u8>(round_imm));
                }
                ZeroIfNaN<fsize>(code, src);

                constexpr u64 float_upper_limit_signed = fsize == 32 ? 0x4f000000 : 0x43e0000000000000;
                [[maybe_unused]] constexpr u64 float_upper_limit_unsigned = fsize == 32 ? 0x4f800000 : 0x43f0000000000000;

                if constexpr (unsigned_) {
                    if (code.HasHostFeature(HostFeature::AVX512_OrthoFloat)) {
                        // Mask positive values
                        code.xorps(xmm0, xmm0);
                        FCODE(vcmpp)(k1, src, xmm0, Cmp::GreaterEqual_OQ);

                        // Convert positive values to unsigned integers, write 0 anywhere else
                        // vcvttp*2u*q already saturates out-of-range values to (0xFFFF...)
                        if constexpr (fsize == 32) {
                            code.vcvttps2udq(src | k1 | T_z, src);
                        } else {
                            code.vcvttpd2uqq(src | k1 | T_z, src);
                        }
                    } else {
                        // Zero is minimum
                        code.xorps(xmm0, xmm0);
                        FCODE(cmplep)(xmm0, src);
                        FCODE(andp)(src, xmm0);

                        // Will we exceed unsigned range?
                        const Xbyak::Xmm exceed_unsigned = ctx.reg_alloc.ScratchXmm();
                        code.movaps(exceed_unsigned, GetVectorOf<fsize, float_upper_limit_unsigned>(code));
                        FCODE(cmplep)(exceed_unsigned, src);

                        // Will be exceed signed range?
                        const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();
                        code.movaps(tmp, GetVectorOf<fsize, float_upper_limit_signed>(code));
                        code.movaps(xmm0, tmp);
                        FCODE(cmplep)(xmm0, src);
                        FCODE(andp)(tmp, xmm0);
                        FCODE(subp)(src, tmp);
                        perform_conversion(src);
                        ICODE(psll)(xmm0, static_cast<u8>(fsize - 1));
                        FCODE(orp)(src, xmm0);

                        // Saturate to max
                        FCODE(orp)(src, exceed_unsigned);
                    }
                } else {
                    using FPT = mcl::unsigned_integer_of_size<fsize>;  // WORKAROUND: For issue 678 on MSVC
                    constexpr u64 integer_max = static_cast<FPT>(std::numeric_limits<std::conditional_t<unsigned_, FPT, std::make_signed_t<FPT>>>::max());

                    code.movaps(xmm0, GetVectorOf<fsize, float_upper_limit_signed>(code));
                    FCODE(cmplep)(xmm0, src);
                    perform_conversion(src);
                    FCODE(blendvp)(src, GetVectorOf<fsize, integer_max>(code));
                }
            });

            ctx.reg_alloc.DefineValue(inst, src);
            return;
        }
    }

    using fbits_list = mp::lift_sequence<std::make_index_sequence<fsize + 1>>;
    using rounding_list = mp::list<
        mp::lift_value<FP::RoundingMode::ToNearest_TieEven>,
        mp::lift_value<FP::RoundingMode::TowardsPlusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsMinusInfinity>,
        mp::lift_value<FP::RoundingMode::TowardsZero>,
        mp::lift_value<FP::RoundingMode::ToNearest_TieAwayFromZero>>;

    static const auto lut = Common::GenerateLookupTableFromList(
        []<typename I>(I) {
            using FPT = mcl::unsigned_integer_of_size<fsize>;  // WORKAROUND: For issue 678 on MSVC
            return std::pair{
                mp::lower_to_tuple_v<I>,
                Common::FptrCast(
                    [](VectorArray<FPT>& output, const VectorArray<FPT>& input, FP::FPCR fpcr, FP::FPSR& fpsr) {
                        constexpr size_t fbits = mp::get<0, I>::value;
                        constexpr FP::RoundingMode rounding_mode = mp::get<1, I>::value;

                        for (size_t i = 0; i < output.size(); ++i) {
                            output[i] = static_cast<FPT>(FP::FPToFixed<FPT>(fsize, input[i], fbits, unsigned_, fpcr, rounding_mode, fpsr));
                        }
                    })};
        },
        mp::cartesian_product<fbits_list, rounding_list>{});

    if constexpr (fsize == 16) {
        if (fbits == 0 && rounding == FP::RoundingMode::TowardsZero && HalfInline(code, ctx, fpcr_controlled, false)) {
            EmitFPVectorToFixed16Inline<unsigned_>(code, ctx, inst, lut.at(std::make_tuple(fbits, rounding)));
            return;
        }
    }

    EmitTwoOpFallback<3>(code, ctx, inst, lut.at(std::make_tuple(fbits, rounding)));
}

void EmitX64::EmitFPVectorToSignedFixed16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorToFixed<16, false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorToSignedFixed32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorToFixed<32, false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorToSignedFixed64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorToFixed<64, false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorToUnsignedFixed16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorToFixed<16, true>(code, ctx, inst);
}

void EmitX64::EmitFPVectorToUnsignedFixed32(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorToFixed<32, true>(code, ctx, inst);
}

void EmitX64::EmitFPVectorToUnsignedFixed64(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorToFixed<64, true>(code, ctx, inst);
}

// x86Sim: FEAT_FP16 vector operations (see HalfInline)
void EmitX64::EmitFPVectorAdd16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorHalfArith<HalfArith::Add>(code, ctx, inst);
}

void EmitX64::EmitFPVectorSub16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorHalfArith<HalfArith::Sub>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMul16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorHalfArith<HalfArith::Mul>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMax16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorHalfMinMax<true>(code, ctx, inst);
}

void EmitX64::EmitFPVectorMin16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorHalfMinMax<false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorFromSignedFixed16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorFromFixed16<false>(code, ctx, inst);
}

void EmitX64::EmitFPVectorFromUnsignedFixed16(EmitContext& ctx, IR::Inst* inst) {
    EmitFPVectorFromFixed16<true>(code, ctx, inst);
}

}  // namespace Dynarmic::Backend::X64
