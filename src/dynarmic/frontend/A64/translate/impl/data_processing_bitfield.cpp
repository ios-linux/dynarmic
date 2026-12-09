/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {

bool TranslatorVisitor::SBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const IR::U32U64 src = X(datasize, Rn);

    if (S == datasize - 1) {
        X(datasize, Rd, R == 0 ? src : ir.ArithmeticShiftRight(src, ir.Imm8(R)));
        return true;
    }
    if (R == 0) {
        if (S == 7) {
            X(datasize, Rd, sf ? IR::U32U64(ir.SignExtendToLong(ir.LeastSignificantByte(src))) : IR::U32U64(ir.SignExtendToWord(ir.LeastSignificantByte(src))));
            return true;
        }
        if (S == 15) {
            X(datasize, Rd, sf ? IR::U32U64(ir.SignExtendToLong(ir.LeastSignificantHalf(src))) : IR::U32U64(ir.SignExtendToWord(ir.LeastSignificantHalf(src))));
            return true;
        }
        if (sf && S == 31) {
            X(64, Rd, ir.SignExtendToLong(ir.LeastSignificantWord(X(64, Rn))));
            return true;
        }
    }

    if (S >= R) {
        // SBFX: extract bits [R..S] and sign-extend bit S via (src << (datasize-1-S)) >>a (datasize-1-(S-R)).
        const u8 shl_amt = static_cast<u8>(datasize - 1 - S);
        const u8 sar_amt = static_cast<u8>(datasize - 1 - (S - R));
        const auto tmp = shl_amt == 0 ? src : ir.LogicalShiftLeft(src, ir.Imm8(shl_amt));
        X(datasize, Rd, sar_amt == 0 ? tmp : ir.ArithmeticShiftRight(tmp, ir.Imm8(sar_amt)));
    } else {
        // SBFIZ: place bits [0..S] at [datasize-R .. datasize-R+S], zero below, sign-extend bit S above.
        const u8 shl_amt = static_cast<u8>(datasize - 1 - S);
        const u8 sar_amt = static_cast<u8>(R - 1 - S);
        const auto tmp = ir.LogicalShiftLeft(src, ir.Imm8(shl_amt));
        X(datasize, Rd, sar_amt == 0 ? tmp : ir.ArithmeticShiftRight(tmp, ir.Imm8(sar_amt)));
    }
    return true;
}

bool TranslatorVisitor::BFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const IR::U32U64 dst = X(datasize, Rd);
    const IR::U32U64 src = X(datasize, Rn);

    if (S >= R) {
        // BFXIL: insert src[R..S] into dst[0..S-R].
        const u8 width = static_cast<u8>(S - R + 1);
        if (width == datasize) {
            X(datasize, Rd, src);
            return true;
        }
        const u64 mask = (u64{1} << width) - 1;
        const auto shifted = R == 0 ? src : ir.LogicalShiftRight(src, ir.Imm8(R));
        X(datasize, Rd, ir.Or(ir.And(dst, I(datasize, ~mask)), ir.And(shifted, I(datasize, mask))));
    } else {
        // BFI: insert src[0..S] into dst[datasize-R .. datasize-R+S].
        const u8 width = static_cast<u8>(S + 1);
        const u8 lsb = static_cast<u8>(datasize - R);
        const u64 src_mask = (u64{1} << width) - 1;
        const u64 dst_mask = src_mask << lsb;
        const auto src_bits = (S + 1 == R)
            ? ir.LogicalShiftLeft(src, ir.Imm8(lsb))
            : ir.LogicalShiftLeft(ir.And(src, I(datasize, src_mask)), ir.Imm8(lsb));
        X(datasize, Rd, ir.Or(ir.And(dst, I(datasize, ~dst_mask)), src_bits));
    }
    return true;
}

bool TranslatorVisitor::UBFM(bool sf, bool N, Imm<6> immr, Imm<6> imms, Reg Rn, Reg Rd) {
    if (sf && !N) {
        return ReservedValue();
    }

    if (!sf && (N || immr.Bit<5>() || imms.Bit<5>())) {
        return ReservedValue();
    }

    const u8 R = immr.ZeroExtend<u8>();
    const u8 S = imms.ZeroExtend<u8>();
    const auto masks = DecodeBitMasks(N, imms, immr, false);
    if (!masks) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;
    const IR::U32U64 src = X(datasize, Rn);

    if (S == datasize - 1) {
        // LSR #R (or MOV when R == 0)
        X(datasize, Rd, R == 0 ? src : ir.LogicalShiftRight(src, ir.Imm8(R)));
        return true;
    }
    if (S + 1 == R) {
        // LSL #(datasize - R): emits LogicalShiftLeft directly so FoldFastmemDisplacements SIB matches it.
        X(datasize, Rd, ir.LogicalShiftLeft(src, ir.Imm8(static_cast<u8>(datasize - R))));
        return true;
    }
    if (R == 0) {
        if (S == 7) {
            X(datasize, Rd, sf ? IR::U32U64(ir.ZeroExtendToLong(ir.LeastSignificantByte(src))) : IR::U32U64(ir.ZeroExtendToWord(ir.LeastSignificantByte(src))));
            return true;
        }
        if (S == 15) {
            X(datasize, Rd, sf ? IR::U32U64(ir.ZeroExtendToLong(ir.LeastSignificantHalf(src))) : IR::U32U64(ir.ZeroExtendToWord(ir.LeastSignificantHalf(src))));
            return true;
        }
        if (sf && S == 31) {
            X(64, Rd, ir.ZeroExtendToLong(ir.LeastSignificantWord(X(64, Rn))));
            return true;
        }
    }

    if (S >= R) {
        // UBFX: extract bits [R..S] zero-extended.
        const u8 width = static_cast<u8>(S - R + 1);
        const u64 mask = (u64{1} << width) - 1;
        const auto shifted = R == 0 ? src : ir.LogicalShiftRight(src, ir.Imm8(R));
        X(datasize, Rd, ir.And(shifted, I(datasize, mask)));
    } else {
        // UBFIZ: place bits [0..S] at [datasize-R .. datasize-R+S], zero elsewhere.
        const u8 width = static_cast<u8>(S + 1);
        const u8 lsb = static_cast<u8>(datasize - R);
        const auto masked = (sf && width == 32)
            ? IR::U32U64(ir.ZeroExtendToLong(ir.LeastSignificantWord(X(64, Rn))))
            : ir.And(src, I(datasize, (u64{1} << width) - 1));
        X(datasize, Rd, ir.LogicalShiftLeft(masked, ir.Imm8(lsb)));
    }
    return true;
}

bool TranslatorVisitor::ASR_1(Imm<5> immr, Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm32(immr.ZeroExtend<u32>()));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::ASR_2(Imm<6> immr, Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.ArithmeticShiftRightMasked(src, ir.Imm64(immr.ZeroExtend<u64>()));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantByte(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTB_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantByte(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_1(Reg Rn, Reg Rd) {
    const auto src = X(32, Rn);
    const auto result = ir.SignExtendToWord(ir.LeastSignificantHalf(src));
    X(32, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTH_2(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantHalf(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::SXTW(Reg Rn, Reg Rd) {
    const auto src = X(64, Rn);
    const auto result = ir.SignExtendToLong(ir.LeastSignificantWord(src));
    X(64, Rd, result);
    return true;
}

bool TranslatorVisitor::EXTR(bool sf, bool N, Reg Rm, Imm<6> imms, Reg Rn, Reg Rd) {
    if (N != sf) {
        return UnallocatedEncoding();
    }

    if (!sf && imms.Bit<5>()) {
        return ReservedValue();
    }

    const size_t datasize = sf ? 64 : 32;

    const IR::U32U64 m = X(datasize, Rm);
    const IR::U32U64 n = X(datasize, Rn);
    const IR::U32U64 result = ir.ExtractRegister(m, n, ir.Imm8(imms.ZeroExtend<u8>()));

    X(datasize, Rd, result);
    return true;
}

}  // namespace Dynarmic::A64
