// Dequantization of ggml block-quantized rows inside the compiled program (GGML_TPU_QUANT=packed).
#pragma once

#include "ggml.h"
#include "hlo.h"

#include <string>
#include <unordered_map>

namespace tpu {

// ggml types this backend keeps on the device as packed blocks and dequantizes inside every program
bool is_block_quant(ggml_type t);

struct Dequant {
    hlo::Builder &                          b;
    std::unordered_map<std::string, hlo::V> tables;  // codebook constants, emitted once per program

    explicit Dequant(hlo::Builder & b_) : b(b_) {}

    // q: ui8 [.., row_bytes] holding whole blocks -> f32 [.., ne0]
    hlo::V blocks(const hlo::V & q, ggml_type type, int64_t ne0);
};

} // namespace tpu
