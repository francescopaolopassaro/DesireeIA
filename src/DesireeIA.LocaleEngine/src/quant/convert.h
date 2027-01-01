// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

#ifndef DESIREEIA_CONVERT_H
#define DESIREEIA_CONVERT_H

#include <cstddef>
#include <cstdint>

namespace desireeia {

// The format a matrix is rewritten in while it is loaded, so that the matrix products have a kernel for it; `type`
// itself when there is nothing to gain. Without this a rare format becomes 32-bit floats multiplied by the CPU.
//
//   Q1_0, Q2_0, TQ1_0, TQ2_0 -> Q4_0        the same values
//   MXFP4                    -> Q5_0        the same values
//   IQ1_S -> Q5_0, IQ1_M -> Q6_K            the same values, but for the rounding of a half-precision scale
//   Q8_1                     -> Q8_0        the same values
//   NVFP4                    -> Q8_0        rounded to 8 bits
//   F16, BF16, F32, F64      -> Q8_0        rounded to 8 bits; only for a device, and never with DESIREEIA_KEEP_FLOAT=1
int fast_type_for(int type, size_t cols, bool device);

// One row from one to the other. False when the row cannot be written that way (nothing usable is left in `to`).
// `room` holds `cols` floats.
bool convert_row(int from_type, const uint8_t* from, int to_type, uint8_t* to, size_t cols, float* room);

}

#endif
