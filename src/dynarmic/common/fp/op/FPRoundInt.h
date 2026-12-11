/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

namespace Dynarmic::FP {

class FPCR;
class FPSR;
enum class RoundingMode;

template<typename FPT>
u64 FPRoundInt(FPT op, FPCR fpcr, RoundingMode rounding, bool exact, FPSR& fpsr);

template<typename FPT>
using FPRoundIntVector = std::array<FPT, 16 / sizeof(FPT)>;

template<typename FPT>
using FPRoundIntBoundedFn = void (*)(FPRoundIntVector<FPT>&, const FPRoundIntVector<FPT>&, FPCR, FPSR&);

template<typename FPT>
FPRoundIntBoundedFn<FPT> GetFPRoundIntBoundedFn(bool int64, bool use_fpcr_rounding);

}  // namespace Dynarmic::FP
