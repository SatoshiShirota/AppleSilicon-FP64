#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "arithmetic.h"
#include "fp64_fma.h"

using namespace metal;
using namespace mpp::tensor_ops;

/**
 * @~japanese
 * @brief 行のまとまり内の行番号を、除算を使わずに入力行列Aにおける行番号へ変換する。
 * @param[in] parameters 行列の寸法と現在処理している行のまとまりの情報。
 * @param[in] row 行のまとまり内の行番号（0始まり）。
 * @return 入力行列Aにおける行番号。
 * @~english
 * @brief Map a row index within the current row batch to a row index in input matrix A without integer division.
 * @param[in] parameters Matrix dimensions and current row-batch parameters.
 * @param[in] row Zero-based row index within the row batch.
 * @return Row index in input matrix A.
 * @~
 */
static inline uint fp64_input_row(constant fp64_batch_parameters_t& parameters, uint row) {
    if (parameters.strassen == 0u) return parameters.row_begin + row;
    if (parameters.strassen == 1u) {
        uint half_rows = parameters.rows >> 1;
        return parameters.row_begin + (row < half_rows ? row : row - half_rows + (parameters.total_rows >> 1));
    }
    uint quarter_rows = parameters.rows >> 2;
    uint part = 0u, local_row = row;
    if (local_row >= 2u * quarter_rows) {
        local_row -= 2u * quarter_rows;
        part += 2u;
    }
    if (local_row >= quarter_rows) {
        local_row -= quarter_rows;
        part += 1u;
    }
    return parameters.row_begin + local_row + part * (parameters.total_rows >> 2);
}

/**
 * @~japanese
 * @brief 有限のFP64値のビット列から、最大値を囲む指数と最下位の非ゼロビットの指数を一度の分解で求める。
 * @param[in] bits 有限のFP64値のビット列。
 * @param[out] exponent 非ゼロ値では 1 + floor(log2(|x|))、ゼロではFP64_ZERO_EXPONENT。
 * @param[out] lowest 非ゼロ値では最下位非ゼロビットの指数、ゼロではINT_MAX（2147483647）。
 * @pre bitsはNaNまたは無限大ではないこと。
 * @~english
 * @brief Extract both the bounding exponent and the least-significant nonzero bit exponent from a finite FP64
 * bit pattern in a single pass.
 * @param[in] bits Bit pattern of a finite FP64 value.
 * @param[out] exponent 1 + floor(log2(|x|)) for nonzero values, or FP64_ZERO_EXPONENT for zero.
 * @param[out] lowest Exponent of the least significant nonzero bit for nonzero values, or INT_MAX for zero.
 * @pre bits must not be a NaN or infinity.
 * @~
 */
static inline void fp64_inspect_finite(fp64_bits_t bits, thread int& exponent, thread int& lowest) {
    uint raw = (bits.high >> 20) & 2047u;
    uint high = bits.high & 0xfffffu;
    if (raw != 0u) {
        exponent = int(raw) - 1022;
        high |= 0x100000u;
        int scale = int(raw) - 1075;
        lowest = bits.low != 0u ? scale + int(ctz(bits.low)) : scale + 32 + int(ctz(high));
        return;
    }
    if ((high | bits.low) == 0u) {
        exponent = FP64_ZERO_EXPONENT;
        lowest = 2147483647;
        return;
    }
    exponent = (high != 0u ? int(64u - clz(high)) : int(32u - clz(bits.low))) - 1074;
    lowest = (bits.low != 0u ? int(ctz(bits.low)) : 32 + int(ctz(high))) - 1074;
}

/**
 * @~japanese
 * @brief 行列の各行を複数のSIMDグループで協調走査し、最大値を囲む指数、最下位非ゼロビットの最小指数、および非有限値の有無を求める。
 * @tparam shifted 内積方向の指数の調整量を適用する場合はtrue。
 * @param[in] input 行優先で並ぶFP64のビット列。
 * @param[out] scales 各行の解析結果の出力先。
 * @param[in] parameters 行列の寸法。
 * @param[in] inner_shifts 内積方向の指数の調整量。shiftedがtrueの場合だけ参照する。
 * @param[in] group 担当する行番号。
 * @param[in] lane SIMDグループ内のスレッド番号（0～31）。
 * @param[in] subgroup 行内の走査を分担するSIMDグループの番号。
 * @param[in] thread_index スレッドグループ内の通し番号。
 * @pre shiftedがtrueの場合、inputは有限値だけを含む行列Aであること。
 * @~english
 * @brief Cooperatively scan each row across multiple SIMD groups to find the bounding exponent, minimum
 * least-significant-bit exponent, and nonfinite flag.
 * @tparam shifted true when applying inner-dimension exponent adjustments.
 * @param[in] input Row-major FP64 bit patterns.
 * @param[out] scales Per-row analysis output.
 * @param[in] parameters Matrix dimensions.
 * @param[in] inner_shifts Inner-dimension exponent adjustments, read only when shifted is true.
 * @param[in] group Assigned row index.
 * @param[in] lane Thread index within the SIMD group (0 to 31).
 * @param[in] subgroup SIMD group index within the threadgroup.
 * @param[in] thread_index Linear thread index within the threadgroup.
 * @pre When shifted is true, input must be matrix A and contain only finite values.
 * @~
 */
template <bool shifted>
kernel void find_row_scales(device const fp64_bits_t* input [[buffer(0)]],
                            device fp64_scale_t* scales [[buffer(1)]],
                            constant fp64_batch_parameters_t& parameters [[buffer(2)]],
                            device const int* inner_shifts [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint subgroup [[simdgroup_index_in_threadgroup]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup int maxima[FP64_ROW_SIMD_GROUPS];
    threadgroup int minima[FP64_ROW_SIMD_GROUPS];
    threadgroup uint specials[FP64_ROW_SIMD_GROUPS];
    int maximum = FP64_ZERO_EXPONENT;
    int minimum = 2147483647;
    uint nonfinite = 0u;
    ulong row_offset = ulong(fp64_input_row(parameters, group)) * parameters.inner;
    for (uint index = thread_index; index < parameters.inner; index += 32u * FP64_ROW_SIMD_GROUPS) {
        fp64_bits_t bits = input[row_offset + index];
        if (!shifted && ((bits.high >> 20) & 2047u) == 2047u) nonfinite = 1u;
        else {
            int exponent, lowest;
            fp64_inspect_finite(bits, exponent, lowest);
            if constexpr (shifted) {
                if (exponent != FP64_ZERO_EXPONENT) {
                    int shift = inner_shifts[index];
                    exponent += shift;
                    lowest += shift;
                }
            }
            maximum = max(maximum, exponent);
            minimum = min(minimum, lowest);
        }
    }
    maximum = simd_max(maximum);
    minimum = simd_min(minimum);
    nonfinite = simd_max(nonfinite);
    if (lane == 0u) {
        maxima[subgroup] = maximum;
        minima[subgroup] = minimum;
        specials[subgroup] = nonfinite;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0u) {
        #pragma unroll
        for (uint index = 1u; index < FP64_ROW_SIMD_GROUPS; ++index) {
            maximum = max(maximum, maxima[index]);
            minimum = min(minimum, minima[index]);
            nonfinite |= specials[index];
        }
        bool zero = maximum == FP64_ZERO_EXPONENT;
        scales[group] = {zero ? 0 : maximum, minimum, nonfinite};
    }
}

template [[host_name("find_row_scales")]] kernel void find_row_scales<false>(device const fp64_bits_t*, device fp64_scale_t*, constant fp64_batch_parameters_t&, device const int*, uint, uint, uint, uint);
template [[host_name("find_shifted_row_scales")]] kernel void find_row_scales<true>(device const fp64_bits_t*, device fp64_scale_t*, constant fp64_batch_parameters_t&, device const int*, uint, uint, uint, uint);

/**
 * @~japanese
 * @brief 隣接する32列をまとめて走査し、各列における最大値を囲む指数、最下位の非ゼロビットの最小指数、および非有限値の有無を求める。
 * @tparam shifted 内積方向の指数の調整量を適用する場合はtrue。
 * @param[in] input 行優先で並ぶFP64のビット列。
 * @param[out] scales 各列の解析結果の出力先。
 * @param[in] parameters 行列の寸法。
 * @param[in] inner_shifts 内積方向の指数の調整量。shiftedがtrueの場合だけ参照する。
 * @param[in] group 担当する32列のまとまりの番号。
 * @param[in] lane SIMDグループ内のスレッド番号（0～31、担当する列のオフセットに対応する）。
 * @param[in] subgroup 内積方向の走査を分担するSIMDグループの番号。
 * @pre shiftedがtrueの場合、inputは有限値だけを含む行列Bであること。
 * @~english
 * @brief Scan batches of 32 adjacent columns in parallel to find each column's bounding exponent, minimum
 * least-significant-bit exponent, and whether any nonfinite value is present.
 * @tparam shifted true when applying inner-dimension exponent adjustments.
 * @param[in] input Row-major FP64 bit patterns.
 * @param[out] scales Per-column analysis output.
 * @param[in] parameters Matrix dimensions.
 * @param[in] inner_shifts Inner-dimension exponent adjustments, read only when shifted is true.
 * @param[in] group Index of the assigned 32-column batch.
 * @param[in] lane Thread index within the SIMD group (0 to 31, corresponding to the column offset).
 * @param[in] subgroup Index of the SIMD group sharing the scan along the inner dimension.
 * @pre When shifted is true, input must be matrix B and contain only finite values.
 * @~
 */
template <bool shifted>
kernel void find_column_scales(device const fp64_bits_t* input [[buffer(0)]],
                               device fp64_scale_t* scales [[buffer(1)]],
                               constant fp64_batch_parameters_t& parameters [[buffer(2)]],
                               device const int* inner_shifts [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint subgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup int maxima[FP64_COLUMN_SIMD_GROUPS][32];
    threadgroup int minima[FP64_COLUMN_SIMD_GROUPS][32];
    threadgroup uint specials[FP64_COLUMN_SIMD_GROUPS][32];
    uint column = group * 32u + lane;
    int maximum = FP64_ZERO_EXPONENT;
    int minimum = 2147483647;
    uint nonfinite = 0u;
    if (column < parameters.columns) {
        for (uint row = subgroup; row < parameters.inner; row += FP64_COLUMN_SIMD_GROUPS) {
            fp64_bits_t bits = input[ulong(row) * parameters.columns + column];
            if (!shifted && ((bits.high >> 20) & 2047u) == 2047u) nonfinite = 1u;
            else {
                int exponent, lowest;
                fp64_inspect_finite(bits, exponent, lowest);
                if constexpr (shifted) {
                    if (exponent != FP64_ZERO_EXPONENT) {
                        int shift = inner_shifts[row];
                        exponent -= shift;
                        lowest -= shift;
                    }
                }
                maximum = max(maximum, exponent);
                minimum = min(minimum, lowest);
            }
        }
    }
    maxima[subgroup][lane] = maximum;
    minima[subgroup][lane] = minimum;
    specials[subgroup][lane] = nonfinite;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (subgroup == 0u && column < parameters.columns) {
        #pragma unroll
        for (uint index = 1u; index < FP64_COLUMN_SIMD_GROUPS; ++index) {
            maximum = max(maximum, maxima[index][lane]);
            minimum = min(minimum, minima[index][lane]);
            nonfinite |= specials[index][lane];
        }
        bool zero = maximum == FP64_ZERO_EXPONENT;
        scales[column] = {zero ? 0 : maximum, minimum, nonfinite};
    }
}

template [[host_name("find_column_scales")]] kernel void find_column_scales<false>(device const fp64_bits_t*, device fp64_scale_t*, constant fp64_batch_parameters_t&, device const int*, uint, uint, uint);
template [[host_name("find_shifted_column_scales")]] kernel void find_column_scales<true>(device const fp64_bits_t*, device fp64_scale_t*, constant fp64_batch_parameters_t&, device const int*, uint, uint, uint);

/**
 * @~japanese
 * @brief 行列Aの各列と行列Bの対応する各行の最大指数から、積A_{ik} * B_{kj}を変えずに指数差を縮める調整量を求める。
 * @param[in] a 行列Aの列ごとの解析結果。
 * @param[in] b 行列Bの行ごとの解析結果。
 * @param[out] inner_shifts 行列Aの第k列へ加算し、行列Bの第k行から減算する指数の調整量。
 * @param[in] parameters 行列全体の寸法。
 * @param[in] index 内積方向の添字kに対応する1次元グリッド上のスレッド位置。
 * @pre 入力行列AとBのすべての要素が有限値であること。
 * @~english
 * @brief Compute product-preserving exponent adjustments from the maximum exponents of each column of A and the
 * corresponding row of B.
 * @param[in] a Per-column analysis of matrix A.
 * @param[in] b Per-row analysis of matrix B.
 * @param[out] inner_shifts Exponent adjustment added to column k of A and subtracted from row k of B.
 * @param[in] parameters Dimensions of the full matrices.
 * @param[in] index One-dimensional thread position corresponding to inner-dimension index k.
 * @pre All elements of input matrices A and B must be finite.
 * @~
 */
kernel void find_inner_shifts(device const fp64_scale_t* a [[buffer(0)]],
                              device const fp64_scale_t* b [[buffer(1)]],
                              device int* inner_shifts [[buffer(2)]],
                              constant fp64_batch_parameters_t& parameters [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
    if (index >= parameters.inner) return;
    int shift = 0;
    if (a[index].lowest_exponent != 2147483647 && b[index].lowest_exponent != 2147483647) {
        int difference = b[index].exponent - a[index].exponent;
        // 負の整数に対する / 2 は0方向へ丸められるため、負の奇数のときだけ1を引いて floor((b - a) / 2) に揃える。
        shift = difference / 2 - int(difference < 0 && difference % 2 != 0);
    }
    inner_shifts[index] = shift;
}

/**
 * @~japanese
 * @brief 行と列の解析結果を集計して整数幅を求め、初回解析でCRTの範囲を超える有限入力に対してのみ同一コマンドバッファー内の間接ディスパッチを有効化する。
 * @tparam shifted_pass 指数調整後の再集計として実行する場合はtrue。
 * @param[in] a 行列Aの行ごとの解析結果。
 * @param[in] b 行列Bの列ごとの解析結果。
 * @param[out] analysis 行列全体の整数幅、フラグ、および間接ディスパッチ引数の出力先。
 * @param[in] parameters 行列全体の寸法。
 * @param[in] lane SIMDグループ内のスレッド番号（0～31）。
 * @param[in] subgroup スレッドグループ内のSIMDグループ番号（0～7）。
 * @param[in] thread_index スレッドグループ内の通し番号（0～255）。
 * @~english
 * @brief Aggregate row and column scale analyses into matrix integer widths, and activate in-buffer indirect
 * dispatches for exponent adjustment only when finite inputs exceed the unadjusted CRT capacity.
 * @tparam shifted_pass true when aggregating after inner-dimension exponent adjustment.
 * @param[in] a Per-row analysis of matrix A.
 * @param[in] b Per-column analysis of matrix B.
 * @param[out] analysis Output structure receiving integer widths, flags, and indirect dispatch grids.
 * @param[in] parameters Dimensions of the full matrices.
 * @param[in] lane Thread index within the SIMD group (0 to 31).
 * @param[in] subgroup SIMD group index within the threadgroup (0 to 7).
 * @param[in] thread_index Linear thread index within the threadgroup (0 to 255).
 * @~
 */
template <bool shifted_pass>
kernel void analyse_inputs(device const fp64_scale_t* a [[buffer(0)]],
                           device const fp64_scale_t* b [[buffer(1)]],
                           device fp64_input_analysis_t* analysis [[buffer(2)]],
                           constant fp64_batch_parameters_t& parameters [[buffer(3)]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint subgroup [[simdgroup_index_in_threadgroup]],
                           uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup uint shared_pa[8], shared_pb[8], shared_nf[8];
    uint pa = 1u, pb = 1u, nonfinite = 0u;
    for (uint row = thread_index; row < parameters.rows; row += 256u) {
        pa = max(pa, uint(max(1, a[row].exponent - a[row].lowest_exponent)));
        if constexpr (!shifted_pass) nonfinite |= a[row].nonfinite;
    }
    for (uint column = thread_index; column < parameters.columns; column += 256u) {
        pb = max(pb, uint(max(1, b[column].exponent - b[column].lowest_exponent)));
        if constexpr (!shifted_pass) nonfinite |= b[column].nonfinite;
    }
    pa = simd_max(pa);
    pb = simd_max(pb);
    if constexpr (!shifted_pass) nonfinite = simd_max(nonfinite);
    if (lane == 0u) {
        shared_pa[subgroup] = pa;
        shared_pb[subgroup] = pb;
        shared_nf[subgroup] = nonfinite;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0u) {
        #pragma unroll
        for (uint index = 1u; index < 8u; ++index) {
            pa = max(pa, shared_pa[index]);
            pb = max(pb, shared_pb[index]);
            if constexpr (!shifted_pass) nonfinite |= shared_nf[index];
        }
        if constexpr (shifted_pass) {
            analysis->precision_a = pa;
            analysis->precision_b = pb;
            analysis->nonfinite = 0u;
            analysis->shifted = 1u;
        } else {
            bool needs_shift = (nonfinite == 0u) && !fp64_crt_fits_maximum(parameters.inner, pa, pb);
            if (!needs_shift) {
                analysis->precision_a = pa;
                analysis->precision_b = pb;
                analysis->nonfinite = nonfinite;
                analysis->shifted = 0u;
                #pragma unroll
                for (uint g = 0u; g < FP64_INDIRECT_DISPATCH_COUNT; ++g) {
                    analysis->indirect_grids[g][0] = 0u;
                    analysis->indirect_grids[g][1] = 0u;
                    analysis->indirect_grids[g][2] = 0u;
                }
            } else {
                analysis->indirect_grids[0][0] = (parameters.inner + 31u) / 32u;
                analysis->indirect_grids[0][1] = 1u;
                analysis->indirect_grids[0][2] = 1u;
                analysis->indirect_grids[1][0] = parameters.inner;
                analysis->indirect_grids[1][1] = 1u;
                analysis->indirect_grids[1][2] = 1u;
                analysis->indirect_grids[2][0] = (parameters.inner + 255u) / 256u;
                analysis->indirect_grids[2][1] = 1u;
                analysis->indirect_grids[2][2] = 1u;
                analysis->indirect_grids[3][0] = parameters.rows;
                analysis->indirect_grids[3][1] = 1u;
                analysis->indirect_grids[3][2] = 1u;
                analysis->indirect_grids[4][0] = (parameters.columns + 31u) / 32u;
                analysis->indirect_grids[4][1] = 1u;
                analysis->indirect_grids[4][2] = 1u;
                analysis->indirect_grids[5][0] = 1u;
                analysis->indirect_grids[5][1] = 1u;
                analysis->indirect_grids[5][2] = 1u;
            }
        }
    }
}

template [[host_name("analyse_inputs")]] kernel void analyse_inputs<false>(device const fp64_scale_t*, device const fp64_scale_t*, device fp64_input_analysis_t*, constant fp64_batch_parameters_t&, uint, uint, uint);
template [[host_name("analyse_shifted_inputs")]] kernel void analyse_inputs<true>(device const fp64_scale_t*, device const fp64_scale_t*, device fp64_input_analysis_t*, constant fp64_batch_parameters_t&, uint, uint, uint);

/**
 * @~japanese
 * @brief 整数化した1つの行または列のすべての要素に共通する、下位に続くゼロのビット数の下限（最大8）を求める。
 * @param[in] scale 行または列の解析結果。
 * @param[in] precision 整数化に使用する整数幅。
 * @return 下位に続くゼロのビット数の下限（0～8）。行または列の全要素がゼロの場合は8。
 * @~english
 * @brief Compute a lower bound (capped at 8) on the number of trailing zero bits shared by all
 * integer-converted elements in a row or column.
 * @param[in] scale Analysis result for the row or column.
 * @param[in] precision Integer width used for conversion.
 * @return Lower bound on trailing zero bits (0 to 8), or 8 if all elements in the row or column are zero.
 * @~
 */
static inline uint fp64_trailing_bits(fp64_scale_t scale, uint precision) {
    return scale.lowest_exponent == 2147483647 ? 8u
         : uint(clamp(scale.lowest_exponent + int(precision) - scale.exponent, 0, 8));
}

/**
 * @~japanese
 * @brief 有限のFP64値を、仮数の下位32ビットと、仮数上位21ビット・シフト量10ビット・符号1ビットを詰めた上位32ビットの2語へ分解する。
 * @param[in] bits 入力要素のFP64ビット列。
 * @param[in] precision 行または列に適用する整数幅（1024未満）。
 * @param[in] scale 行または列の最大値を囲む指数から、この要素に対する内積方向の調整量を引いた基準指数。
 * @return 法に依存しない整数化済みの仮数・シフト量・符号を収めた2語（値がゼロの場合は(0, 0)）。
 * @pre bitsは有限値であり、precisionはその行または列のすべての非ゼロビットを保持できる幅であること。
 * @~english
 * @brief Decompose a finite FP64 value into two 32-bit words packing the 53-bit aligned significand, 10-bit
 * power-of-two shift, and sign bit.
 * @param[in] bits FP64 bit pattern of the input element.
 * @param[in] precision Integer width applied to the row or column (less than 1024).
 * @param[in] scale Row or column bounding exponent minus the inner-dimension adjustment for this element.
 * @return Two-word packed representation of the aligned significand, shift, and sign, or (0, 0) when zero.
 * @pre bits must be finite, and precision must be wide enough to retain all nonzero bits in the row or column.
 * @~
 */
static inline uint2 fp64_pack_quantized(fp64_bits_t bits, uint precision, int scale) {
    // 値がゼロの要素はすべての法に対する余りもゼロになるため、(0, 0)として即座に返す。
    if ((bits.low | (bits.high & 0x7fffffffu)) == 0u) return uint2(0u, 0u);
    uint raw_exponent = (bits.high >> 20) & 2047u;
    fp64_bits_t mantissa = {bits.low, bits.high & 0xfffffu};
    int exponent = -1074;
    if (raw_exponent != 0u) {
        mantissa.high |= 0x100000u;
        exponent = int(raw_exponent) - 1075;
    }
    int shift = exponent + int(precision) - scale;
    if (shift < 0) mantissa = fp64_shift_right(mantissa, uint(-shift));
    if ((mantissa.low | mantissa.high) == 0u) return uint2(0u, 0u);
    return uint2(mantissa.low, mantissa.high | (uint(max(shift, 0)) << 21) | (bits.high & 0x80000000u));
}

/**
 * @~japanese
 * @brief 2語に詰めた整数化済み要素から、法256に対する対称な余り（-128～127）を求める。
 * @param[in] packed fp64_pack_quantizedが返した2語。
 * @return [-128, 127] の範囲にある法256の対称な余り。
 * @~english
 * @brief Compute the symmetric residue modulo 256 in [-128, 127] from a two-word packed quantized input.
 * @param[in] packed Two-word value returned by fp64_pack_quantized.
 * @return Symmetric residue modulo 256 in [-128, 127].
 * @~
 */
static inline short fp64_packed_residue_256(uint2 packed) {
    uint high = packed.y & 0x1fffffu;
    if ((packed.x | high) == 0u) return 0;
    return short(fp64_signed_residue_256({packed.x, high}, (packed.y & 0x80000000u) != 0u,
                                         (packed.y >> 21) & 0x3ffu));
}

/**
 * @~japanese
 * @brief 2語に詰めた整数化済み要素から、指定した法に対する対称な余りを求める。
 * @param[in] packed fp64_pack_quantizedが返した2語。
 * @param[in] powers 仮数の下位語と上位語に掛ける2のべき乗の余り。
 * @param[in] modulus 256以下の法と剰余計算用の定数。
 * @return [-floor(m / 2), ceil(m / 2) - 1] の範囲にある対称な余り。
 * @~english
 * @brief Compute the symmetric residue modulo modulus from a two-word packed quantized input.
 * @param[in] packed Two-word value returned by fp64_pack_quantized.
 * @param[in] powers Packed power-of-two residues multiplying the low and high significand words.
 * @param[in] modulus Modulus at most 256 and its reduction constants.
 * @return Symmetric residue in [-floor(m / 2), ceil(m / 2) - 1].
 * @~
 */
static inline short fp64_packed_residue(uint2 packed, uint powers, fp64_modulus_t modulus) {
    uint high = packed.y & 0x1fffffu;
    if ((packed.x | high) == 0u) return 0;
    return short(fp64_signed_residue({packed.x, high}, (packed.y & 0x80000000u) != 0u, powers, modulus));
}

/**
 * @~japanese
 * @brief 2のべき乗の余り表が共有メモリーの上限以下であれば、スレッドグループ全体で共有メモリーへ一括読込する。
 * @param[in] plan CRT定数表。
 * @param[out] shared_powers スレッドグループ共有メモリー上の剰余表。
 * @param[in] precision 対象の行列に適用する整数幅（シフト量の上限）。
 * @param[in] thread_index スレッドグループ内の通し番号。
 * @param[in] group_threads スレッドグループ内の総スレッド数。
 * @return 共有メモリーへ読み込んだ場合はtrue、上限を超えるため定数表を直接参照する場合はfalse。
 * @~english
 * @brief Cooperatively preload the active portion of the power-of-two residue table into threadgroup shared
 * memory when it fits within FP64_SHARED_POWERS_LIMIT.
 * @param[in] plan CRT constant table.
 * @param[out] shared_powers Threadgroup shared memory destination.
 * @param[in] precision Active integer width (exclusive upper bound on shift).
 * @param[in] thread_index Linear thread index within the threadgroup.
 * @param[in] group_threads Total number of threads in the threadgroup.
 * @return true if preloaded into shared_powers, false if direct table lookup should be used.
 * @~
 */
static inline bool fp64_preload_powers(device const fp64_crt_plan_t& plan,
                                       threadgroup ushort* shared_powers,
                                       uint precision,
                                       uint thread_index,
                                       uint group_threads) {
    uint total = plan.count * precision;
    if (total > FP64_SHARED_POWERS_LIMIT) return false;
    for (uint index = thread_index; index < total; index += group_threads) {
        uint t = index / precision, s = index - t * precision;
        shared_powers[index] = plan.powers[t][s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

/**
 * @~japanese
 * @brief 入力行列の各要素を整数化し、使用するすべての法に対する符号付きINT8の余りを2次元グリッドで生成する。
 * @tparam columns 行列Bを処理する場合はtrue、行列Aを処理する場合はfalse。
 * @tparam shifted 内積方向の指数の調整量を適用する場合はtrue。
 * @param[in] input 入力行列のFP64ビット列。
 * @param[in] scales 行または列ごとの解析結果。
 * @param[out] output 法ごとに連続して並ぶ符号付きINT8の余り配列。
 * @param[in] parameters 行列の寸法と整数幅。
 * @param[in] plan 使用する法と2のべき乗の余りの表。
 * @param[in] inner_shifts 内積方向の指数の調整量。shiftedがtrueの場合だけ参照する。
 * @param[in] position 処理する要素の（列, 行）位置。
 * @param[in] thread_index スレッドグループ内の通し番号（0～255）。
 * @~english
 * @brief Convert each element of an input matrix to integers on a 2D grid and generate signed INT8 residues for
 * all active moduli.
 * @tparam columns true when processing matrix B, false when processing matrix A.
 * @tparam shifted true when applying inner-dimension exponent adjustments.
 * @param[in] input FP64 bit patterns of the input matrix.
 * @param[in] scales Per-row or per-column analysis results.
 * @param[out] output Output array of signed INT8 residues stored contiguously per modulus.
 * @param[in] parameters Matrix dimensions and integer widths.
 * @param[in] plan Active moduli and power-of-two residue tables.
 * @param[in] inner_shifts Inner-dimension exponent adjustments, read only when shifted is true.
 * @param[in] position Two-dimensional (column, row) thread position.
 * @param[in] thread_index Linear thread index within the threadgroup (0 to 255).
 * @~
 */
template <bool columns, bool shifted>
kernel void make_residues(device const fp64_bits_t* input [[buffer(0)]],
                          device const fp64_scale_t* scales [[buffer(1)]],
                          device int8_t* output [[buffer(2)]],
                          constant fp64_batch_parameters_t& parameters [[buffer(3)]],
                          device const fp64_crt_plan_t& plan [[buffer(4)]],
                          device const int* inner_shifts [[buffer(5)]],
                          uint2 position [[thread_position_in_grid]],
                          uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup ushort shared_powers[FP64_SHARED_POWERS_LIMIT];
    uint width = columns ? parameters.columns : parameters.inner;
    uint height = columns ? parameters.inner : parameters.rows;
    uint precision = columns ? parameters.precision_b : parameters.precision_a;
    bool use_shared = fp64_preload_powers(plan, shared_powers, precision, thread_index, 256u);
    uint column = position.x, row = position.y;
    if (column >= width || row >= height) return;
    ulong count = ulong(height) * width;
    ulong index = ulong(row) * width + column;
    uint input_row = columns ? row : parameters.row_begin + row;
    ulong input_index = columns ? index : ulong(input_row) * width + column;
    uint scale_index = columns ? column : input_row;
    int adjustment = 0;
    if constexpr (shifted) {
        adjustment = columns ? -inner_shifts[row] : inner_shifts[column];
    }
    uint2 packed = fp64_pack_quantized(input[input_index], precision, scales[scale_index].exponent - adjustment);
    uint count_moduli = plan.count;
    if ((packed.x | (packed.y & 0x1fffffu)) == 0u) {
        for (uint t = 0u; t < count_moduli; ++t) output[ulong(t) * count + index] = 0;
        return;
    }
    uint shift = (packed.y >> 21) & 0x3ffu;
    output[index] = int8_t(fp64_packed_residue_256(packed));
    for (uint t = 1u; t < count_moduli; ++t) {
        uint powers = use_shared ? uint(shared_powers[t * precision + shift]) : uint(plan.powers[t][shift]);
        output[ulong(t) * count + index] = int8_t(fp64_packed_residue(packed, powers, plan.moduli[t]));
    }
}

template [[host_name("make_residues_a")]] kernel void make_residues<false, false>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("make_residues_b")]] kernel void make_residues<true, false>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("make_shifted_residues_a")]] kernel void make_residues<false, true>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("make_shifted_residues_b")]] kernel void make_residues<true, true>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);

/**
 * @~japanese
 * @brief 2つの対称な余りの和または差を、再び同じ対称な余りの範囲へ戻す。
 * @param[in] value 2つの対称な余りの和または差。
 * @param[in] modulus 256以下の法。
 * @return [-floor(m / 2), ceil(m / 2) - 1] の範囲にある符号付きINT8の余り。
 * @~english
 * @brief Reduce the sum or difference of two symmetric residues back into the symmetric INT8 residue range.
 * @param[in] value Sum or difference of two symmetric residues.
 * @param[in] modulus Modulus at most 256.
 * @return Signed INT8 symmetric residue in [-floor(m / 2), ceil(m / 2) - 1].
 * @~
 */
static inline int8_t fp64_balance(int value, uint modulus) {
    int upper = int((modulus + 1u) / 2u);
    if (value >= upper) value -= int(modulus);
    if (value < upper - int(modulus)) value += int(modulus);
    return int8_t(value);
}

/**
 * @~japanese
 * @brief 最大4個の対称な余りの加減算（範囲 [-2m, 2m)）を、除算命令を使わずに再び対称な余りの範囲へ戻す。
 * @param[in] value 最大4個の対称な余りの和または差。
 * @param[in] modulus 256以下の法。
 * @param[in] upper 対称範囲の上限の境界値（floor((modulus + 1) / 2)）。
 * @return [-floor(m / 2), ceil(m / 2) - 1] の範囲にある符号付きINT8の余り。
 * @~english
 * @brief Reduce a sum or difference of up to four symmetric residues (in [-2m, 2m)) back into the symmetric INT8
 * residue range without division.
 * @param[in] value Sum or difference of up to four symmetric residues.
 * @param[in] modulus Modulus at most 256.
 * @param[in] upper Exclusive positive upper bound of the symmetric range (floor((modulus + 1) / 2)).
 * @return Signed INT8 symmetric residue in [-floor(m / 2), ceil(m / 2) - 1].
 * @~
 */
static inline int8_t fp64_balance_quad(int value, int modulus, int upper) {
    int lower = upper - modulus;
    if (value >= upper) value -= modulus;
    if (value >= upper) value -= modulus;
    if (value < lower) value += modulus;
    if (value < lower) value += modulus;
    return int8_t(value);
}

/**
 * @~japanese
 * @brief 2x2ブロックの4要素に対し、指定した番号（0～6）に対応するStrassen法1段分の入力線形結合を返す。
 * @tparam columns 右側の行列Bの線形結合を求める場合はtrue、左側の行列Aの場合はfalse。
 * @param[in] operation 演算番号（0～6）。
 * @param[in] first 左上ブロックの要素値。
 * @param[in] second 右上ブロックの要素値。
 * @param[in] third 左下ブロックの要素値。
 * @param[in] fourth 右下ブロックの要素値。
 * @return 指定した演算番号に対応する整数の線形結合。
 * @~english
 * @brief Return one of the seven 1-level Strassen linear combinations for a 2x2 quadrant tuple.
 * @tparam columns true for right-hand matrix B combinations, false for left-hand matrix A combinations.
 * @param[in] operation Strassen product index (0 to 6).
 * @param[in] first Top-left element.
 * @param[in] second Top-right element.
 * @param[in] third Bottom-left element.
 * @param[in] fourth Bottom-right element.
 * @return Unreduced integer linear combination for the given product index.
 * @~
 */
template <bool columns>
static inline short fp64_strassen_pick(uint operation, short first, short second, short third, short fourth) {
    switch (operation) {
        case 0u: return first + fourth;
        case 1u: return columns ? first : short(third + fourth);
        case 2u: return columns ? short(second - fourth) : first;
        case 3u: return columns ? short(third - first) : fourth;
        case 4u: return columns ? fourth : short(first + second);
        case 5u: return columns ? short(first + second) : short(third - first);
        default: return columns ? short(third + fourth) : short(second - fourth);
    }
}

/**
 * @~japanese
 * @brief 2x2に分割した4つの入力ブロックから、1段のStrassen法の7つのブロック積に入力する和と差の余りを直接生成する。
 * @tparam columns 行列Bのブロックを処理する場合はtrue、行列Aのブロックを処理する場合はfalse。
 * @tparam shifted 内積方向の指数の調整量を適用する場合はtrue。
 * @param[in] input 入力行列のFP64ビット列。
 * @param[in] scales 行または列ごとの解析結果。
 * @param[out] output 法および7つの演算ごとに連続して並ぶ符号付きINT8の余り配列。
 * @param[in] parameters 行列の寸法と整数幅。
 * @param[in] plan 使用する法と2のべき乗の余りの表。
 * @param[in] inner_shifts 内積方向の指数の調整量。shiftedがtrueの場合だけ参照する。
 * @param[in] position 分割後の1ブロック内の（列, 行）位置。
 * @param[in] thread_index スレッドグループ内の通し番号（0～255）。
 * @~english
 * @brief Directly generate signed INT8 residue sums and differences for the seven 1-level Strassen block
 * products from four 2x2 input blocks.
 * @tparam columns true when processing blocks of matrix B, false when processing blocks of matrix A.
 * @tparam shifted true when applying inner-dimension exponent adjustments.
 * @param[in] input FP64 bit patterns of the input matrix.
 * @param[in] scales Per-row or per-column analysis results.
 * @param[out] output Output array of signed INT8 block sums and differences arranged by modulus and operation.
 * @param[in] parameters Matrix dimensions and integer widths.
 * @param[in] plan Active moduli and power-of-two residue tables.
 * @param[in] inner_shifts Inner-dimension exponent adjustments, read only when shifted is true.
 * @param[in] position Two-dimensional (column, row) position within one quarter-block.
 * @param[in] thread_index Linear thread index within the 256-thread threadgroup (0 to 255).
 * @~
 */
template <bool columns, bool shifted>
kernel void strassen_operands(device const fp64_bits_t* input [[buffer(0)]],
                              device const fp64_scale_t* scales [[buffer(1)]],
                              device int8_t* output [[buffer(2)]],
                              constant fp64_batch_parameters_t& parameters [[buffer(3)]],
                              device const fp64_crt_plan_t& plan [[buffer(4)]],
                              device const int* inner_shifts [[buffer(5)]],
                              uint2 position [[thread_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup ushort shared_powers[FP64_SHARED_POWERS_LIMIT];
    uint width = columns ? parameters.columns : parameters.inner;
    uint height = columns ? parameters.inner : parameters.rows;
    uint half_width = width >> 1, half_height = height >> 1;
    uint precision = columns ? parameters.precision_b : parameters.precision_a;
    bool use_shared = fp64_preload_powers(plan, shared_powers, precision, thread_index, 256u);
    uint column = position.x, row = position.y;
    if (column >= half_width || row >= half_height) return;
    ulong count = ulong(half_width) * half_height;
    ulong index = ulong(row) * half_width + column;
    uint top_row = columns ? row : parameters.row_begin + row;
    uint bottom_row = columns ? row + half_height : parameters.row_begin + row + (parameters.total_rows >> 1);
    ulong offset = ulong(top_row) * width + column;
    ulong lower = ulong(bottom_row) * width + column;
    uint first_scale = columns ? column : top_row;
    uint second_scale = columns ? column + half_width : bottom_row;
    int first_adjustment = 0, second_adjustment = 0;
    if constexpr (shifted) {
        first_adjustment = inner_shifts[columns ? row : column];
        second_adjustment = inner_shifts[columns ? row + half_height : column + half_width];
        if constexpr (columns) {
            first_adjustment = -first_adjustment;
            second_adjustment = -second_adjustment;
        }
    }
    uint2 q0 = fp64_pack_quantized(input[offset], precision, scales[first_scale].exponent - first_adjustment);
    uint2 q1 = fp64_pack_quantized(input[offset + half_width], precision,
                                   scales[columns ? second_scale : first_scale].exponent
                                   - (columns ? first_adjustment : second_adjustment));
    uint2 q2 = fp64_pack_quantized(input[lower], precision,
                                   scales[columns ? first_scale : second_scale].exponent
                                   - (columns ? second_adjustment : first_adjustment));
    uint2 q3 = fp64_pack_quantized(input[lower + half_width], precision, scales[second_scale].exponent - second_adjustment);

    uint count_moduli = plan.count;
    {
        // 法256では2の補数の下位8ビットがそのまま [-128, 127] の対称な余りになる。
        short e0 = fp64_packed_residue_256(q0), e1 = fp64_packed_residue_256(q1);
        short e2 = fp64_packed_residue_256(q2), e3 = fp64_packed_residue_256(q3);
        device int8_t* destination = output + index;
        #pragma unroll
        for (uint op = 0u; op < 7u; ++op)
            destination[op * count] = int8_t(uint(int(fp64_strassen_pick<columns>(op, e0, e1, e2, e3))) & 255u);
    }
    uint s0 = (q0.y >> 21) & 0x3ffu, s1 = (q1.y >> 21) & 0x3ffu;
    uint s2 = (q2.y >> 21) & 0x3ffu, s3 = (q3.y >> 21) & 0x3ffu;
    for (uint t = 1u; t < count_moduli; ++t) {
        device int8_t* destination = output + ulong(t) * 7u * count + index;
        fp64_modulus_t divisor = plan.moduli[t];
        uint base = t * precision;
        uint p0 = use_shared ? uint(shared_powers[base + s0]) : uint(plan.powers[t][s0]);
        uint p1 = use_shared ? uint(shared_powers[base + s1]) : uint(plan.powers[t][s1]);
        uint p2 = use_shared ? uint(shared_powers[base + s2]) : uint(plan.powers[t][s2]);
        uint p3 = use_shared ? uint(shared_powers[base + s3]) : uint(plan.powers[t][s3]);
        short e0 = fp64_packed_residue(q0, p0, divisor), e1 = fp64_packed_residue(q1, p1, divisor);
        short e2 = fp64_packed_residue(q2, p2, divisor), e3 = fp64_packed_residue(q3, p3, divisor);
        #pragma unroll
        for (uint op = 0u; op < 7u; ++op)
            destination[op * count] = fp64_balance(int(fp64_strassen_pick<columns>(op, e0, e1, e2, e3)), divisor.value);
    }
}

template [[host_name("strassen_operands_a")]] kernel void strassen_operands<false, false>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("strassen_operands_b")]] kernel void strassen_operands<true, false>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("strassen_shifted_operands_a")]] kernel void strassen_operands<false, true>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("strassen_shifted_operands_b")]] kernel void strassen_operands<true, true>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);

/**
 * @~japanese
 * @brief 4x4に分割した16個の入力ブロックから、2段のStrassen法の49個のブロック積に入力する余りを128バイトキャッシュライン単位で書き出す。
 * @tparam columns 行列Bのブロックを処理する場合はtrue、行列Aのブロックを処理する場合はfalse。
 * @tparam shifted 内積方向の指数の調整量を適用する場合はtrue。
 * @param[in] input 入力行列のFP64ビット列。
 * @param[in] scales 行または列ごとの解析結果。
 * @param[out] output 法および49個の演算ごとに連続して並ぶ符号付きINT8の余り配列。
 * @param[in] parameters 行列の寸法と整数幅。
 * @param[in] plan 使用する法と2のべき乗の余りの表。
 * @param[in] inner_shifts 内積方向の指数の調整量。shiftedがtrueの場合だけ参照する。
 * @param[in] group 16分割後の1ブロック内の（128列タイル番号, 行番号）。
 * @param[in] thread_index スレッドグループ内の通し番号（0～127）。
 * @~english
 * @brief Generate signed INT8 residue operands for the 49 block products of 2-level Strassen multiplication and
 * flush them in full 128-byte cache-line bursts via threadgroup staging.
 * @tparam columns true when processing blocks of matrix B, false when processing blocks of matrix A.
 * @tparam shifted true when applying inner-dimension exponent adjustments.
 * @param[in] input FP64 bit patterns of the input matrix.
 * @param[in] scales Per-row or per-column analysis results.
 * @param[out] output Output array of signed INT8 block operands arranged by modulus and operation (49 per modulus).
 * @param[in] parameters Matrix dimensions and integer widths.
 * @param[in] plan Active moduli and power-of-two residue tables.
 * @param[in] inner_shifts Inner-dimension exponent adjustments, read only when shifted is true.
 * @param[in] group Assigned (128-column tile index, row index) within one 1/16 sub-block.
 * @param[in] thread_index Linear thread index within the 128-thread threadgroup (0 to 127).
 * @~
 */
template <bool columns, bool shifted>
kernel void strassen2_operands(device const fp64_bits_t* input [[buffer(0)]],
                               device const fp64_scale_t* scales [[buffer(1)]],
                               device int8_t* output [[buffer(2)]],
                               constant fp64_batch_parameters_t& parameters [[buffer(3)]],
                               device const fp64_crt_plan_t& plan [[buffer(4)]],
                               device const int* inner_shifts [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup ushort shared_powers[FP64_SHARED_POWERS_LIMIT];
    alignas(16) threadgroup int8_t stage[49][128];
    uint width = columns ? parameters.columns : parameters.inner;
    uint height = columns ? parameters.inner : parameters.rows;
    uint quarter_width = width >> 2, quarter_height = height >> 2;
    uint row = group.y;
    if (row >= quarter_height) return;
    uint base_col = group.x * 128u;
    uint column = base_col + thread_index;
    uint precision = columns ? parameters.precision_b : parameters.precision_a;
    bool use_shared = fp64_preload_powers(plan, shared_powers, precision, thread_index, 128u);

    uint2 qv[16];
    if (column < quarter_width) {
        uint row_indices[4], scale_indices[4];
        int adjustments[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            row_indices[q] = columns ? (row + q * quarter_height)
                                     : (parameters.row_begin + row + q * (parameters.total_rows >> 2));
            scale_indices[q] = columns ? (column + q * quarter_width) : row_indices[q];
            if constexpr (shifted) {
                adjustments[q] = columns ? -inner_shifts[row_indices[q]]
                                         : inner_shifts[column + q * quarter_width];
            }
        }
        #pragma unroll
        for (uint qr = 0u; qr < 4u; ++qr) {
            ulong row_base = ulong(row_indices[qr]) * width + column;
            #pragma unroll
            for (uint qc = 0u; qc < 4u; ++qc) {
                int scale_exp = scales[columns ? scale_indices[qc] : scale_indices[qr]].exponent
                              - (columns ? adjustments[qr] : adjustments[qc]);
                qv[qr * 4u + qc] = fp64_pack_quantized(input[row_base + qc * quarter_width], precision, scale_exp);
            }
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) qv[i] = uint2(0u, 0u);
    }

    ulong count = ulong(quarter_width) * quarter_height;
    ulong row_offset = ulong(row) * quarter_width;
    bool full_tile = (base_col + 128u <= quarter_width) && ((quarter_width & 15u) == 0u);
    uint count_moduli = plan.count;

    for (uint t = 0u; t < count_moduli; ++t) {
        if (column < quarter_width) {
            short e[16];
            if (t == 0u) {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) e[i] = fp64_packed_residue_256(qv[i]);
                #pragma unroll
                for (uint outer_op = 0u; outer_op < 7u; ++outer_op) {
                    short b0 = fp64_strassen_pick<columns>(outer_op, e[0], e[2], e[8], e[10]);
                    short b1 = fp64_strassen_pick<columns>(outer_op, e[1], e[3], e[9], e[11]);
                    short b2 = fp64_strassen_pick<columns>(outer_op, e[4], e[6], e[12], e[14]);
                    short b3 = fp64_strassen_pick<columns>(outer_op, e[5], e[7], e[13], e[15]);
                    #pragma unroll
                    for (uint inner_op = 0u; inner_op < 7u; ++inner_op)
                        stage[outer_op * 7u + inner_op][thread_index] =
                            int8_t(uint(int(fp64_strassen_pick<columns>(inner_op, b0, b1, b2, b3))) & 255u);
                }
            } else {
                fp64_modulus_t divisor = plan.moduli[t];
                uint base = t * precision;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    uint s = (qv[i].y >> 21) & 0x3ffu;
                    uint p = use_shared ? uint(shared_powers[base + s]) : uint(plan.powers[t][s]);
                    e[i] = fp64_packed_residue(qv[i], p, divisor);
                }
                int mod_val = int(divisor.value), half_upper = int((divisor.value + 1u) >> 1);
                #pragma unroll
                for (uint outer_op = 0u; outer_op < 7u; ++outer_op) {
                    short b0 = fp64_strassen_pick<columns>(outer_op, e[0], e[2], e[8], e[10]);
                    short b1 = fp64_strassen_pick<columns>(outer_op, e[1], e[3], e[9], e[11]);
                    short b2 = fp64_strassen_pick<columns>(outer_op, e[4], e[6], e[12], e[14]);
                    short b3 = fp64_strassen_pick<columns>(outer_op, e[5], e[7], e[13], e[15]);
                    #pragma unroll
                    for (uint inner_op = 0u; inner_op < 7u; ++inner_op)
                        stage[outer_op * 7u + inner_op][thread_index] =
                            fp64_balance_quad(int(fp64_strassen_pick<columns>(inner_op, b0, b1, b2, b3)),
                                              mod_val, half_upper);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device int8_t* mod_base = output + ulong(t) * 49u * count + row_offset + base_col;
        if (full_tile) {
            for (uint idx = thread_index; idx < 49u * 8u; idx += 128u) {
                uint plane = idx >> 3, vec = idx & 7u;
                *(device uint4*)(mod_base + ulong(plane) * count + vec * 16u) =
                    ((threadgroup const uint4*)stage[plane])[vec];
            }
        } else {
            uint valid = quarter_width - base_col;
            if (thread_index < valid) {
                for (uint plane = 0u; plane < 49u; ++plane)
                    mod_base[ulong(plane) * count + thread_index] = stage[plane][thread_index];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("strassen2_operands_a")]] kernel void strassen2_operands<false, false>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("strassen2_operands_b")]] kernel void strassen2_operands<true, false>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("strassen2_shifted_operands_a")]] kernel void strassen2_operands<false, true>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);
template [[host_name("strassen2_shifted_operands_b")]] kernel void strassen2_operands<true, true>(device const fp64_bits_t*, device const fp64_scale_t*, device int8_t*, constant fp64_batch_parameters_t&, device const fp64_crt_plan_t&, device const int*, uint2, uint);

/**
 * @~japanese
 * @brief INT8の余りの行列積をタイルごとに計算し、法で割った非負の余り（0以上m未満）を保存する。
 * @tparam single_chunk 内積の項数がFP64_K_CHUNK（1024）以下であり、1回の行列積で厳密な内積が求まる場合はtrue。
 * @param[in] a 法（Strassen法では法と演算）ごとに並ぶ行列Aの余り。
 * @param[in] b 法（Strassen法では法と演算）ごとに並ぶ行列Bの余り。
 * @param[out] output 法（Strassen法では法と演算）ごとに並ぶ、0以上m未満の出力の余り。
 * @param[in] parameters 行列の寸法と整数幅。
 * @param[in] plan 使用する法と剰余計算用の定数。
 * @param[in] scales_a 行列Aの行ごとの解析結果（法256での下位ゼロビット数の判定に使用する）。
 * @param[in] scales_b 行列Bの列ごとの解析結果（法256での下位ゼロビット数の判定に使用する）。
 * @param[in] group 担当する出力タイル（列タイル、行タイル、法または演算の番号）。
 * @param[in] lane SIMDグループ内のスレッド番号（0～31）。
 * @param[in] thread_index スレッドグループ内の通し番号。
 * @~english
 * @brief Compute a tile of an INT8 modular matrix product and store nonnegative residues in [0, m).
 * @tparam single_chunk true when the dot-product length is at most FP64_K_CHUNK (1024) so that a single matrix
 * multiplication preserves exact integer sums.
 * @param[in] a INT8 residues of A arranged by modulus (and by Strassen operation when active).
 * @param[in] b INT8 residues of B arranged by modulus (and by Strassen operation when active).
 * @param[out] output Nonnegative output residues in [0, m) arranged by modulus (and Strassen operation).
 * @param[in] parameters Matrix dimensions and integer widths.
 * @param[in] plan Active moduli and reduction constants.
 * @param[in] scales_a Per-row analysis of A, used to check trailing zero bits for modulus 256.
 * @param[in] scales_b Per-column analysis of B, used to check trailing zero bits for modulus 256.
 * @param[in] group Assigned output tile (column tile, row tile, modulus or operation index).
 * @param[in] lane Thread index within the SIMD group (0 to 31).
 * @param[in] thread_index Linear thread index within the threadgroup.
 * @~
 */
template <bool single_chunk>
kernel void residue_matmul(device int8_t* a [[buffer(0)]],
                           device int8_t* b [[buffer(1)]],
                           device uchar* output [[buffer(2)]],
                           constant fp64_batch_parameters_t& parameters [[buffer(3)]],
                           constant fp64_crt_plan_t& plan [[buffer(4)]],
                           device const fp64_scale_t* scales_a [[buffer(5)]],
                           device const fp64_scale_t* scales_b [[buffer(6)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint thread_index [[thread_index_in_threadgroup]]) {
    uint row = group.y * FP64_TILE_ROWS, column = group.x * FP64_TILE_COLUMNS;
    uint products = parameters.strassen == 2u ? 49u : (parameters.strassen == 1u ? 7u : 1u);
    fp64_modulus_t modulus = plan.moduli[products == 1u ? group.z : group.z / products];
    if (modulus.value == 256u) {
        // 法256では、タイルおよびStrassen分割で関与するすべての行と列における下位ゼロビット数の下限の和が8以上であれば、
        // 内積のすべての項が 2^8 = 256 の倍数となるため、行列積の実行を省いて0を書き込む。
        uint parts = 1u << parameters.strassen;
        uint row_stride = parameters.total_rows >> parameters.strassen;
        uint trailing_a = 8u, trailing_b = 8u;
        for (uint index = lane; index < FP64_TILE_ROWS; index += 32u) {
            uint input_row = row + index;
            if (input_row < parameters.rows) {
                for (uint part = 0u; part < parts; ++part)
                    trailing_a = min(trailing_a, fp64_trailing_bits(scales_a[parameters.row_begin + input_row + part * row_stride], parameters.precision_a));
            }
        }
        for (uint index = lane; index < FP64_TILE_COLUMNS; index += 32u) {
            uint input_column = column + index;
            if (input_column < parameters.columns) {
                for (uint part = 0u; part < parts; ++part)
                    trailing_b = min(trailing_b, fp64_trailing_bits(scales_b[input_column + part * parameters.columns], parameters.precision_b));
            }
        }
        if (simd_min(trailing_a) + simd_min(trailing_b) >= 8u) {
            for (uint index = thread_index; index < FP64_TILE_ROWS * FP64_TILE_COLUMNS; index += 32u * FP64_SIMD_GROUPS) {
                uint output_row = row + index / FP64_TILE_COLUMNS;
                uint output_column = column + index % FP64_TILE_COLUMNS;
                if (output_row < parameters.rows && output_column < parameters.columns)
                    output[(ulong(group.z) * parameters.rows + output_row) * parameters.columns + output_column] = 0u;
            }
            return;
        }
    }
    constexpr auto descriptor = matmul2d_descriptor(FP64_TILE_ROWS, FP64_TILE_COLUMNS, int(dynamic_extent), false, false, false);
    matmul2d<descriptor, execution_simdgroups<FP64_SIMD_GROUPS>> operation;
    device int8_t* a_base = a + ulong(group.z) * parameters.rows * parameters.inner;
    device int8_t* b_base = b + ulong(group.z) * parameters.inner * parameters.columns;
    auto a_tensor = tensor(a_base, dextents<int, 2>{int(parameters.inner), int(parameters.rows)}, array<int, 2>{1, int(parameters.inner)});
    auto b_tensor = tensor(b_base, dextents<int, 2>{int(parameters.columns), int(parameters.inner)}, array<int, 2>{1, int(parameters.columns)});
    auto accumulated = operation.get_destination_cooperative_tensor<decltype(a_tensor), decltype(b_tensor), int>();
    #pragma unroll
    for (uint i = 0; i < accumulated.get_capacity(); ++i) {
        if (accumulated.is_valid_element(i)) accumulated[i] = 0;
    }
    bool interior = row + FP64_TILE_ROWS <= parameters.rows && column + FP64_TILE_COLUMNS <= parameters.columns;
    if constexpr (single_chunk) {
        if (interior && parameters.inner == FP64_K_CHUNK) {
            auto full_a = a_tensor.slice<FP64_K_CHUNK, FP64_TILE_ROWS>(0, int(row));
            auto full_b = b_tensor.slice<FP64_TILE_COLUMNS, FP64_K_CHUNK>(int(column), 0);
            operation.run(full_a, full_b, accumulated);
        } else {
            auto chunk_a = a_tensor.slice(0, int(row));
            auto chunk_b = b_tensor.slice(int(column), 0);
            operation.run(chunk_a, chunk_b, accumulated);
        }
    } else {
        for (uint begin = 0; begin < parameters.inner; begin += FP64_K_CHUNK) {
            uint length = min(FP64_K_CHUNK, parameters.inner - begin);
            auto partial = operation.get_destination_cooperative_tensor<decltype(a_tensor), decltype(b_tensor), int>();
            #pragma unroll
            for (uint i = 0; i < partial.get_capacity(); ++i) {
                if (partial.is_valid_element(i)) partial[i] = 0;
            }
            if (interior && length == FP64_K_CHUNK) {
                auto full_a = a_tensor.slice<FP64_K_CHUNK, FP64_TILE_ROWS>(int(begin), int(row));
                auto full_b = b_tensor.slice<FP64_TILE_COLUMNS, FP64_K_CHUNK>(int(column), int(begin));
                operation.run(full_a, full_b, partial);
            } else {
                auto chunk_a = tensor(a_base + begin, dextents<int, 2>{int(length), int(parameters.rows)}, array<int, 2>{1, int(parameters.inner)}).slice(0, int(row));
                auto chunk_b = tensor(b_base + ulong(begin) * parameters.columns, dextents<int, 2>{int(parameters.columns), int(length)}, array<int, 2>{1, int(parameters.columns)}).slice(int(column), 0);
                operation.run(chunk_a, chunk_b, partial);
            }
            #pragma unroll
            for (uint i = 0; i < accumulated.get_capacity(); ++i) {
                if (accumulated.is_valid_element(i)) {
                    accumulated[i] += partial[i];
                }
            }
            // 符号付き32ビット整数のオーバーフローを防ぐため、65536項ごとに法で割った余りへ戻す。
            if ((begin + length) % FP64_K_ACCUMULATE == 0 && begin + length < parameters.inner) {
                #pragma unroll
                for (uint i = 0; i < accumulated.get_capacity(); ++i) {
                    if (accumulated.is_valid_element(i)) {
                        if (modulus.value == 256u) {
                            accumulated[i] = int(uint(accumulated[i]) & 255u);
                        } else {
                            uint remainder = fp64_word_mod(uint(abs(accumulated[i])), modulus);
                            if (accumulated[i] < 0 && remainder != 0u) remainder = modulus.value - remainder;
                            accumulated[i] = int(remainder);
                        }
                    }
                }
            }
        }
    }
    device uchar* plane_output = output + ulong(group.z) * parameters.rows * parameters.columns;
    #pragma unroll
    for (uint i = 0; i < accumulated.get_capacity(); ++i) {
        if (accumulated.is_valid_element(i)) {
            auto coordinates = accumulated.get_multidimensional_index(i);
            uint output_column = column + uint(coordinates[0]);
            uint output_row = row + uint(coordinates[1]);
            if (interior || (output_column < parameters.columns && output_row < parameters.rows)) {
                uchar remainder;
                if (modulus.value == 256u) {
                    remainder = uchar(uint(accumulated[i]) & 255u);
                } else if constexpr (single_chunk) {
                    // 単一区間（1024項以下）の内積は -2^24 以上であるため、2^20 * m（>= 29 * 2^20 > 2^24）を加えて非負にし、符号分岐なしで余りを求める。
                    remainder = uchar(fp64_word_mod(uint(accumulated[i] + int(modulus.value << 20)), modulus));
                } else {
                    uint reduced = fp64_word_mod(uint(abs(accumulated[i])), modulus);
                    if (accumulated[i] < 0 && reduced != 0u) reduced = modulus.value - reduced;
                    remainder = uchar(reduced);
                }
                plane_output[ulong(output_row) * parameters.columns + output_column] = remainder;
            }
        }
    }
}

template [[host_name("residue_matmul_chunk")]] kernel void residue_matmul<true>(device int8_t*, device int8_t*, device uchar*, constant fp64_batch_parameters_t&, constant fp64_crt_plan_t&, device const fp64_scale_t*, device const fp64_scale_t*, uint3, uint, uint);
template [[host_name("residue_matmul_accumulate")]] kernel void residue_matmul<false>(device int8_t*, device int8_t*, device uchar*, constant fp64_batch_parameters_t&, constant fp64_crt_plan_t&, device const fp64_scale_t*, device const fp64_scale_t*, uint3, uint, uint);

/**
 * @~japanese
 * @brief Strassen法1段分の7つのブロック積から、2x2の4つの出力ブロックの線形結合を求める。
 * @param[in] p0 第0のブロック積。
 * @param[in] p1 第1のブロック積。
 * @param[in] p2 第2のブロック積。
 * @param[in] p3 第3のブロック積。
 * @param[in] p4 第4のブロック積。
 * @param[in] p5 第5のブロック積。
 * @param[in] p6 第6のブロック積。
 * @param[out] out 4つの出力象限の線形結合の格納先。
 * @~english
 * @brief Combine seven 1-level Strassen block products into four 2x2 output quadrant values.
 * @param[in] p0 Block product 0.
 * @param[in] p1 Block product 1.
 * @param[in] p2 Block product 2.
 * @param[in] p3 Block product 3.
 * @param[in] p4 Block product 4.
 * @param[in] p5 Block product 5.
 * @param[in] p6 Block product 6.
 * @param[out] out Destination array for the four quadrant linear combinations.
 * @~
 */
static inline void fp64_strassen_combine_step(int p0, int p1, int p2, int p3, int p4, int p5, int p6, thread int* out) {
    out[0] = p0 + p3 - p4 + p6;
    out[1] = p2 + p4;
    out[2] = p1 + p3;
    out[3] = p0 - p1 + p2 + p5;
}

/**
 * @~japanese
 * @brief 2段のStrassen法の49個のブロック積を一度の読込で合成し、4x4の16個の出力ブロックの余りを128バイトキャッシュライン単位で書き出す。
 * @param[in] residues 法および49個の演算ごとに並ぶブロック積の余り。
 * @param[out] output 法ごとに並ぶ出力行列の余り。
 * @param[in] parameters 行列の寸法。
 * @param[in] plan 使用する法と剰余計算用の定数。
 * @param[in] group 16分割後の出力サブブロック内の（128列タイル番号, 行番号）。
 * @param[in] thread_index スレッドグループ内の通し番号（0～127）。
 * @~english
 * @brief Combine the 49 block products of 2-level Strassen multiplication in a single read pass and flush the 16
 * output sub-blocks in full 128-byte cache-line bursts.
 * @param[in] residues Residues of the 49 block products arranged by modulus and operation.
 * @param[out] output Output matrix residues arranged by modulus.
 * @param[in] parameters Matrix dimensions.
 * @param[in] plan Active moduli and reduction constants.
 * @param[in] group Assigned (128-column tile index, row index) within one 1/16 output sub-block.
 * @param[in] thread_index Linear thread index within the 128-thread threadgroup (0 to 127).
 * @~
 */
kernel void strassen2_combine(device const uchar* residues [[buffer(0)]],
                              device uchar* output [[buffer(1)]],
                              constant fp64_batch_parameters_t& parameters [[buffer(2)]],
                              constant fp64_crt_plan_t& plan [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup uchar stage[16][128];
    uint quarter_columns = parameters.columns >> 2, quarter_rows = parameters.rows >> 2;
    uint row = group.y;
    if (row >= quarter_rows) return;
    uint base_col = group.x * 128u;
    uint column = base_col + thread_index;
    ulong block_count = ulong(quarter_rows) * quarter_columns;
    ulong index = ulong(row) * quarter_columns + column;
    ulong count = ulong(parameters.rows) * parameters.columns;
    bool full_tile = (base_col + 128u <= quarter_columns) && ((quarter_columns & 15u) == 0u);

    uint count_moduli = plan.count;
    for (uint t = 0u; t < count_moduli; ++t) {
        if (column < quarter_columns) {
            device const uchar* blocks = residues + ulong(t) * 49u * block_count + index;
            int middle[7][4];
            #pragma unroll
            for (uint outer_op = 0u; outer_op < 7u; ++outer_op) {
                uint base = outer_op * 7u;
                fp64_strassen_combine_step(
                    int(blocks[(base + 0u) * block_count]), int(blocks[(base + 1u) * block_count]),
                    int(blocks[(base + 2u) * block_count]), int(blocks[(base + 3u) * block_count]),
                    int(blocks[(base + 4u) * block_count]), int(blocks[(base + 5u) * block_count]),
                    int(blocks[(base + 6u) * block_count]), middle[outer_op]);
            }
            fp64_modulus_t modulus = plan.moduli[t];
            #pragma unroll
            for (uint ir = 0u; ir < 2u; ++ir) {
                #pragma unroll
                for (uint ic = 0u; ic < 2u; ++ic) {
                    uint inner_pos = ir * 2u + ic;
                    int quad[4];
                    fp64_strassen_combine_step(
                        middle[0][inner_pos], middle[1][inner_pos], middle[2][inner_pos], middle[3][inner_pos],
                        middle[4][inner_pos], middle[5][inner_pos], middle[6][inner_pos], quad);
                    #pragma unroll
                    for (uint or_ = 0u; or_ < 2u; ++or_) {
                        uint r_blk = or_ * 2u + ir;
                        #pragma unroll
                        for (uint oc = 0u; oc < 2u; ++oc) {
                            uint c_blk = oc * 2u + ic;
                            int value = quad[or_ * 2u + oc];
                            // 2段の合成で減算される項の合計は常に 6 * m 未満であるため、8 * m を加えて非負にしてから余りを求める。
                            uchar reduced = modulus.value == 256u
                                ? uchar(uint(value) & 255u)
                                : uchar(fp64_word_mod(uint(value + int(8u * modulus.value)), modulus));
                            stage[r_blk * 4u + c_blk][thread_index] = reduced;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device uchar* plane_out = output + ulong(t) * count;
        if (full_tile) {
            uint sub = thread_index >> 3, vec = thread_index & 7u;
            uint out_row = (sub >> 2) * quarter_rows + row;
            uint out_col = (sub & 3u) * quarter_columns + base_col + vec * 16u;
            *(device uint4*)(plane_out + ulong(out_row) * parameters.columns + out_col) =
                ((threadgroup const uint4*)stage[sub])[vec];
        } else {
            uint valid = quarter_columns - base_col;
            if (thread_index < valid) {
                #pragma unroll
                for (uint sub = 0u; sub < 16u; ++sub) {
                    uint out_row = (sub >> 2) * quarter_rows + row;
                    uint out_col = (sub & 3u) * quarter_columns + base_col + thread_index;
                    plane_out[ulong(out_row) * parameters.columns + out_col] = stage[sub][thread_index];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/**
 * @~japanese
 * @brief 各出力要素について法ごとの余りからCRTで厳密な内積を復元し、FP64へ丸めたビット列を書き出す。
 * @tparam limb_count 各スレッドが保持する多倍長整数の桁数。
 * @tparam fused_strassen1 1段のStrassen法の7つのブロック積を直接読み込んで合成しながら復元する場合はtrue。
 * @param[in] residues 法ごとに並ぶ出力の余り（fused_strassen1がtrueのときは法と7演算ごとに並ぶブロック積の余り）。
 * @param[in] scales_a 行列Aの行ごとの解析結果。
 * @param[in] scales_b 行列Bの列ごとの解析結果。
 * @param[out] output 出力行列のFP64ビット列。
 * @param[in] parameters 行列の寸法と整数幅。
 * @param[in] plan CRTの復元係数と法の積。
 * @param[in] position 行のまとまり内の出力要素に対応する（列, 行）位置。
 * @~english
 * @brief Reconstruct the exact dot product for each output element from its modular residues using CRT and
 * write the rounded FP64 bit pattern.
 * @tparam limb_count Number of multi-precision integer digits held by each thread.
 * @tparam fused_strassen1 true to fuse 1-level Strassen quadrant combination directly during CRT reconstruction.
 * @param[in] residues Output residues arranged by modulus (or by modulus and 7 Strassen products when fused_strassen1 is true).
 * @param[in] scales_a Per-row analysis of matrix A.
 * @param[in] scales_b Per-column analysis of matrix B.
 * @param[out] output Output FP64 bit patterns.
 * @param[in] parameters Matrix dimensions and integer widths.
 * @param[in] plan CRT reconstruction coefficients and modulus product.
 * @param[in] position Two-dimensional (column, row) thread position within the current row batch.
 * @~
 */
template <uint limb_count, bool fused_strassen1>
kernel void reconstruct(device const uchar* residues [[buffer(0)]],
                        device const fp64_scale_t* scales_a [[buffer(1)]],
                        device const fp64_scale_t* scales_b [[buffer(2)]],
                        device fp64_bits_t* output [[buffer(3)]],
                        constant fp64_batch_parameters_t& parameters [[buffer(4)]],
                        constant fp64_crt_plan_t& plan [[buffer(5)]],
                        uint2 position [[thread_position_in_grid]]) {
    uint column = position.x, row = position.y;
    if (column >= parameters.columns || row >= parameters.rows) return;

    fp64_big_uint_s<limb_count> sums = {}, value = {}, multiple = {};
    float quotient = 0.0f;
    uint count_moduli = plan.count;

    if constexpr (!fused_strassen1) {
        ulong count = ulong(parameters.rows) * parameters.columns;
        ulong index = ulong(row) * parameters.columns + column;
        for (uint t = 0u; t < count_moduli; ++t) {
            uint residue = residues[ulong(t) * count + index];
            quotient += float(residue) * plan.ratios[t];
            #pragma unroll
            for (uint digit = 0u; digit < limb_count; ++digit)
                sums.digits[digit] += residue * plan.coefficients[t].digits[digit];
        }
    } else {
        uint half_columns = parameters.columns >> 1, half_rows = parameters.rows >> 1;
        uint quadrant = (row >= half_rows ? 2u : 0u) + (column >= half_columns ? 1u : 0u);
        uint sub_row = row >= half_rows ? row - half_rows : row;
        uint sub_col = column >= half_columns ? column - half_columns : column;
        ulong block_count = ulong(half_rows) * half_columns;
        ulong sub_index = ulong(sub_row) * half_columns + sub_col;
        for (uint t = 0u; t < count_moduli; ++t) {
            device const uchar* blocks = residues + ulong(t) * 7u * block_count + sub_index;
            int combined;
            switch (quadrant) {
                case 0u: combined = int(blocks[0u * block_count]) + int(blocks[3u * block_count])
                                  - int(blocks[4u * block_count]) + int(blocks[6u * block_count]); break;
                case 1u: combined = int(blocks[2u * block_count]) + int(blocks[4u * block_count]); break;
                case 2u: combined = int(blocks[1u * block_count]) + int(blocks[3u * block_count]); break;
                default: combined = int(blocks[0u * block_count]) - int(blocks[1u * block_count])
                                  + int(blocks[2u * block_count]) + int(blocks[5u * block_count]); break;
            }
            fp64_modulus_t modulus = plan.moduli[t];
            uint residue = t == 0u ? (uint(combined) & 255u)
                                   : fp64_word_mod(uint(combined + int(2u * modulus.value)), modulus);
            quotient += float(residue) * plan.ratios[t];
            #pragma unroll
            for (uint digit = 0u; digit < limb_count; ++digit)
                sums.digits[digit] += residue * plan.coefficients[t].digits[digit];
        }
    }

    uint multiplier = uint(quotient + 0.5f), carry = 0u, product_carry = 0u;
    #pragma unroll
    for (uint digit = 0u; digit < limb_count; ++digit) {
        uint total = sums.digits[digit] + carry;
        value.digits[digit] = total & FP64_DIGIT_MASK;
        carry = total >> FP64_DIGIT_BITS;
        total = multiplier * plan.product.digits[digit] + product_carry;
        multiple.digits[digit] = total & FP64_DIGIT_MASK;
        product_carry = total >> FP64_DIGIT_BITS;
    }
    // FP32の比から求めた近似商 multiplier の誤差は 0.1 未満であるため、差 |value - multiple| は必ず P 未満になる。
    // その差が P / 2 を超える場合は P を1回引いて対称な範囲 [-P / 2, P / 2) の絶対値と符号を確定する。
    bool negative = fp64_big_compare(value, multiple, limb_count) < 0;
    value = negative ? fp64_big_subtract(multiple, value, limb_count)
                     : fp64_big_subtract(value, multiple, limb_count);
    if (fp64_big_compare_constant(value, &plan.half_product, limb_count) > 0) {
        value = fp64_big_subtract_from_constant(&plan.product, value, limb_count);
        negative = !negative;
    }
    uint out_row = fp64_input_row(parameters, row);
    int scale = scales_a[out_row].exponent + scales_b[column].exponent
              - int(parameters.precision_a) - int(parameters.precision_b);
    output[ulong(out_row) * parameters.columns + column] = fp64_pack_fp64(value, negative, scale, limb_count);
}

/**
 * @~japanese
 * @brief 指定した多倍長整数の桁数で直接復元用および1段Strassen融合復元用の両カーネルを実体化する補助マクロ。
 * @param[in] name Metalライブラリー内のカーネル名の接尾辞。
 * @param[in] size 各スレッドが保持する多倍長整数の桁数。
 * @~english
 * @brief Helper macro instantiating both direct and fused 1-level Strassen CRT reconstruction kernels for a
 * specified digit capacity.
 * @param[in] name Kernel name suffix in the Metal library.
 * @param[in] size Number of multi-precision integer digits held by each thread.
 * @~
 */
#define FP64_RECONSTRUCTION_KERNEL(name, size) \
    template [[host_name("reconstruct_" #name)]] kernel void reconstruct<size, false>(device const uchar*, device const fp64_scale_t*, device const fp64_scale_t*, device fp64_bits_t*, constant fp64_batch_parameters_t&, constant fp64_crt_plan_t&, uint2); \
    template [[host_name("reconstruct_strassen_" #name)]] kernel void reconstruct<size, true>(device const uchar*, device const fp64_scale_t*, device const fp64_scale_t*, device fp64_bits_t*, constant fp64_batch_parameters_t&, constant fp64_crt_plan_t&, uint2);
FP64_RECONSTRUCTION_KERNELS(FP64_RECONSTRUCTION_KERNEL)
#undef FP64_RECONSTRUCTION_KERNEL

/**
 * @~japanese
 * @brief スレッドグループ共有メモリーに32x16および16x32の分解済みタイルを読み込み、各スレッドが2x2のレジスタータイルを担当してFP64の積和演算で行列積を求める。
 * @tparam finite_inputs 行列AとBの両方が有限値だけを含むと分かっている場合はtrue。
 * @param[in] a 行列AのFP64ビット列。
 * @param[in] b 行列BのFP64ビット列。
 * @param[out] output 出力行列のFP64ビット列。
 * @param[in] parameters 行列全体の寸法。
 * @param[in] group 担当する32x32の出力タイル（列タイル、行タイル）。
 * @param[in] local 16x16スレッドブロック内のスレッド位置（列オフセット、行オフセット）。
 * @~english
 * @brief Load 32x16 and 16x32 unpacked input tiles into threadgroup shared memory and compute a 32x32 output
 * tile (2x2 outputs per thread) using integer-based FP64 fused multiply-add on the GPU.
 * @tparam finite_inputs true when both input matrices A and B are known to contain only finite values.
 * @param[in] a FP64 bit patterns of matrix A.
 * @param[in] b FP64 bit patterns of matrix B.
 * @param[out] output Output FP64 bit patterns.
 * @param[in] parameters Dimensions of the full matrices.
 * @param[in] group Assigned 32x32 output tile (column tile, row tile).
 * @param[in] local Thread coordinates within the 16x16 threadgroup (column offset, row offset).
 * @~
 */
template <bool finite_inputs>
kernel void floating_matmul(device const fp64_bits_t* a [[buffer(0)]],
                            device const fp64_bits_t* b [[buffer(1)]],
                            device fp64_bits_t* output [[buffer(2)]],
                            constant fp64_batch_parameters_t& parameters [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 local [[thread_position_in_threadgroup]]) {
    threadgroup fp64_fma_operand_t tile_a[32 * 16], tile_b[16 * 32];
    uint row0 = group.y * 32u + local.y * 2u, row1 = row0 + 1u;
    uint col0 = group.x * 32u + local.x * 2u, col1 = col0 + 1u;
    uint thread_index = local.y * 16u + local.x;
    fp64_bits_t sum00 = {0u, 0u}, sum01 = {0u, 0u}, sum10 = {0u, 0u}, sum11 = {0u, 0u};
    for (uint begin = 0u; begin < parameters.inner;) {
        uint length = min(16u, parameters.inner - begin);
        #pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            uint index = thread_index + step * 256u;
            uint ar = group.y * 32u + (index >> 4), ak = index & 15u;
            uint bk = index >> 5, bc = group.x * 32u + (index & 31u);
            tile_a[index] = fp64_unpack_operand(ar < parameters.rows && ak < length ? a[ulong(ar) * parameters.inner + begin + ak] : fp64_bits_t{0u, 0u});
            tile_b[index] = fp64_unpack_operand(bc < parameters.columns && bk < length ? b[ulong(begin + bk) * parameters.columns + bc] : fp64_bits_t{0u, 0u});
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint a_base0 = (local.y * 2u) * 16u, a_base1 = a_base0 + 16u;
        uint b_col0 = local.x * 2u;
        for (uint index = 0u; index < length; ++index) {
            fp64_fma_operand_t a0 = tile_a[a_base0 + index], a1 = tile_a[a_base1 + index];
            fp64_fma_operand_t b0 = tile_b[index * 32u + b_col0], b1 = tile_b[index * 32u + b_col0 + 1u];
            sum00 = fp64_fused_multiply_add(a0, b0, sum00, finite_inputs);
            sum01 = fp64_fused_multiply_add(a0, b1, sum01, finite_inputs);
            sum10 = fp64_fused_multiply_add(a1, b0, sum10, finite_inputs);
            sum11 = fp64_fused_multiply_add(a1, b1, sum11, finite_inputs);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        begin += length;
    }
    if (row0 < parameters.rows) {
        if (col0 < parameters.columns) output[ulong(row0) * parameters.columns + col0] = sum00;
        if (col1 < parameters.columns) output[ulong(row0) * parameters.columns + col1] = sum01;
    }
    if (row1 < parameters.rows) {
        if (col0 < parameters.columns) output[ulong(row1) * parameters.columns + col0] = sum10;
        if (col1 < parameters.columns) output[ulong(row1) * parameters.columns + col1] = sum11;
    }
}

template [[host_name("floating_matmul_finite")]] kernel void floating_matmul<true>(device const fp64_bits_t*, device const fp64_bits_t*, device fp64_bits_t*, constant fp64_batch_parameters_t&, uint2, uint2);
template [[host_name("floating_matmul_general")]] kernel void floating_matmul<false>(device const fp64_bits_t*, device const fp64_bits_t*, device fp64_bits_t*, constant fp64_batch_parameters_t&, uint2, uint2);
