#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "apple_fp64/matmul.h"
#include "arithmetic.h"
#include "timing.h"

#include <assert.h>
#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define FP64_ZERO_COPY_MIN_BYTES ((size_t)2097152u) /**< @~japanese 入力配列を複製せず直接Metalバッファーとして共有する最小バイト数（2 MiB）。これ未満では事前確保済みの共有バッファーへの複製の方がページ登録より速い。
                                                     * @~english Minimum input byte size (2 MiB) for zero-copy Metal
                                                     * buffer wrapping; smaller inputs copy faster into a pre-pinned
                                                     * workspace buffer than pinning and unpinning pages per call.
                                                     * @~
                                                     */
#define FP64_EVENT_SPIN_LIMIT (4096u) /**< @~japanese GPU入力解析の完了通知（MTLSharedEvent）をスレッド休止前にポーリングする最大反復回数。
                                       * @~english Maximum yield-loop iterations polling MTLSharedEvent after GPU
                                       * input analysis before blocking in waitUntilCompleted.
                                       * @~
                                       */
#define FP64_MIN_COUNTER_SAMPLES (96u) /**< @~japanese GPUタイムスタンプ採取用バッファーの初期サンプル容量（最大16バッチ分）。
                                        * @~english Initial sample capacity of the GPU stage-boundary timestamp buffer
                                        * (covering up to 16 row batches without reallocation).
                                        * @~
                                        */

/**
 * @~japanese
 * @brief 計算器が保持して再利用するMetalバッファーの用途。
 * @~english
 * @brief Roles of the Metal workspace buffers retained and reused by the multiplier.
 * @~
 */
typedef enum fp64_workspace_e {
    FP64_PLAN, /**< @~japanese 入力の具体的な要素値に依存しないCRTの定数表。
                * @~english CRT constant tables independent of specific input element values.
                * @~
                */
    FP64_ANALYSIS, /**< @~japanese GPUでの入力解析で求めた整数幅、フラグ、および間接ディスパッチ引数。
                    * @~english Integer widths, flags, and indirect dispatch grids written by GPU input analysis.
                    * @~
                    */
    FP64_INPUT_A, /**< @~japanese 直接共有しない場合に入力行列Aを複製して保持するFP64ビット列。
                   * @~english Replicated FP64 bit patterns of input matrix A when zero-copy sharing is not used.
                   * @~
                   */
    FP64_INPUT_B, /**< @~japanese 直接共有しない場合に入力行列Bを複製して保持するFP64ビット列。
                   * @~english Replicated FP64 bit patterns of input matrix B when zero-copy sharing is not used.
                   * @~
                   */
    FP64_SCALES_A, /**< @~japanese 行列Aの解析結果。内積方向の調整量を求めるときは各列の解析結果を、それ以外のときは各行の解析結果を格納する。
                    * @~english Analysis of matrix A: stores per-column results when computing inner-dimension
                    * adjustments, and per-row results otherwise.
                    * @~
                    */
    FP64_SCALES_B, /**< @~japanese 行列Bの解析結果。内積方向の調整量を求めるときは各行の解析結果を、それ以外のときは各列の解析結果を格納する。
                    * @~english Analysis of matrix B: stores per-row results when computing inner-dimension
                    * adjustments, and per-column results otherwise.
                    * @~
                    */
    FP64_INNER_SHIFTS, /**< @~japanese 内積方向の指数の調整量。
                        * @~english Exponent adjustments along the inner dimension.
                        * @~
                        */
    FP64_RESIDUES_A, /**< @~japanese 行列Aの1つの行のまとまりに対するINT8の余り。
                      * @~english INT8 residues for one row batch of matrix A.
                      * @~
                      */
    FP64_RESIDUES_B, /**< @~japanese 行列B全体に対するINT8の余り。
                      * @~english INT8 residues for the entire matrix B.
                      * @~
                      */
    FP64_RESIDUES_C, /**< @~japanese INT8の行列積が出力した法ごとの余り。
                      * @~english Per-modulus output residues produced by INT8 matrix multiplication.
                      * @~
                      */
    FP64_OPERANDS_A, /**< @~japanese Strassen法で使う行列Aのブロック線形結合の余り。
                      * @~english Residue linear combinations of matrix A blocks for Strassen multiplication.
                      * @~
                      */
    FP64_OPERANDS_B, /**< @~japanese Strassen法で使う行列Bのブロック線形結合の余り。
                      * @~english Residue linear combinations of matrix B blocks for Strassen multiplication.
                      * @~
                      */
    FP64_COMBINED_C, /**< @~japanese 2段のStrassen法の49個のブロック積から組み立てた出力ブロックの余り。
                      * @~english Output block residues assembled from the 49 block products of 2-level Strassen
                      * multiplication.
                      * @~
                      */
    FP64_WORKSPACE_COUNT /**< @~japanese 計算器が管理する作業領域バッファーの種類数。
                          * @~english Number of workspace buffer roles managed by the multiplier.
                          * @~
                          */
} fp64_workspace_t;

/**
 * @~japanese
 * @brief 計算器が所有するMetalのパイプライン、同期・計測資源、および作業領域バッファー。
 * @~english
 * @brief Metal pipelines, synchronization and timing resources, and workspace buffers owned by the multiplier.
 * @~
 */
@interface AppleFP64Multiplier : NSObject {
@public
    id<MTLDevice> device; /**< @~japanese 計算を実行するMetalデバイス。
                           * @~english Metal device executing the computations.
                           * @~
                           */
    id<MTLCommandQueue> queue; /**< @~japanese コマンドバッファーを投入順に実行するコマンドキュー。
                                * @~english Command queue executing command buffers in submission order.
                                * @~
                                */
    id<MTLSharedEvent> event; /**< @~japanese GPU入力解析の完了を低遅延でCPUへ通知する共有イベント。
                               * @~english Shared event notifying the CPU of GPU input-analysis completion with low
                               * latency.
                               * @~
                               */
    uint64_t event_value; /**< @~japanese 共有イベントへ最後に割り当てた単調増加の通知番号。
                           * @~english Monotonically increasing signal value most recently assigned to the shared
                           * event.
                           * @~
                           */
    id<MTLCounterSet> timestamp_set; /**< @~japanese ステージ境界でのGPUタイムスタンプ採取に使うカウンターセット。非対応環境ではnil。
                                      * @~english Counter set used for stage-boundary GPU timestamp sampling, or nil if
                                      * unsupported.
                                      * @~
                                      */
    id<MTLCounterSampleBuffer> counter_buffer; /**< @~japanese 単一コマンドバッファー内の各エンコーダー開始・終了時刻を記録するサンプルバッファー。
                                                * @~english Sample buffer recording start and end GPU timestamps for
                                                * each encoder within a single command buffer.
                                                * @~
                                                */
    MTLTimestamp cpu_timestamp_base; /**< @~japanese 計算器作成時に採取したCPU基準時刻（ナノ秒）。
                                      * @~english Reference CPU timestamp (in nanoseconds) sampled when creating the
                                      * multiplier.
                                      * @~
                                      */
    MTLTimestamp gpu_timestamp_base; /**< @~japanese 計算器作成時に採取したGPU基準タイムスタンプ。
                                      * @~english Reference GPU timestamp sampled when creating the multiplier.
                                      * @~
                                      */
    id<MTLComputePipelineState> row_scales[2]; /**< @~japanese 行ごとの指数を解析するパイプライン。添字0は調整なし、添字1は内積方向の指数調整あり。
                                                * @~english Pipelines for per-row exponent analysis: index 0 is
                                                * unadjusted, index 1 applies inner-dimension adjustments.
                                                * @~
                                                */
    id<MTLComputePipelineState> column_scales[2]; /**< @~japanese 列ごとの指数を解析するパイプライン。添字0は調整なし、添字1は内積方向の指数調整あり。
                                                   * @~english Pipelines for per-column exponent analysis: index 0 is
                                                   * unadjusted, index 1 applies inner-dimension adjustments.
                                                   * @~
                                                   */
    id<MTLComputePipelineState> inner_shifts; /**< @~japanese 内積方向の指数の調整量を求めるパイプライン。
                                               * @~english Pipeline computing exponent adjustments along the inner
                                               * dimension.
                                               * @~
                                               */
    id<MTLComputePipelineState> analysis[2]; /**< @~japanese 行と列の解析結果から全体の整数幅を集計するパイプライン。添字0は初回判定・間接ディスパッチ設定用、添字1は指数調整後の再集計用。
                                              * @~english Pipelines aggregating per-row and per-column analyses into
                                              * matrix integer widths: index 0 configures conditional indirect
                                              * dispatches, index 1 aggregates adjusted scales.
                                              * @~
                                              */
    id<MTLComputePipelineState> floating[2]; /**< @~japanese GPUの整数演算によるFP64の積和演算パイプライン。添字0はNaNや無限大を含む一般入力用、添字1は有限値専用。
                                              * @~english Integer-based FP64 fused multiply-add pipelines: index 0
                                              * supports general inputs including NaN/Inf, index 1 is specialized for
                                              * finite inputs.
                                              * @~
                                              */
    id<MTLComputePipelineState> residues[2][2]; /**< @~japanese 入力要素からINT8の余りを生成するパイプライン。第1添字は指数調整の有無、第2添字はA（0）またはB（1）。
                                                 * @~english Pipelines generating INT8 residues from inputs, indexed by
                                                 * [shifted][is_matrix_b].
                                                 * @~
                                                 */
    id<MTLComputePipelineState> operands[2][2]; /**< @~japanese 1段のStrassen法の7つのブロック演算の入力を生成するパイプライン。第1添字は指数調整の有無、第2添字はA（0）またはB（1）。
                                                 * @~english Pipelines generating inputs for the seven 1-level Strassen
                                                 * block products, indexed by [shifted][is_matrix_b].
                                                 * @~
                                                 */
    id<MTLComputePipelineState> operands2[2][2]; /**< @~japanese 2段のStrassen法の49個のブロック演算の入力を生成するパイプライン。第1添字は指数調整の有無、第2添字はA（0）またはB（1）。
                                                  * @~english Pipelines generating inputs for the 49 2-level Strassen
                                                  * block products, indexed by [shifted][is_matrix_b].
                                                  * @~
                                                  */
    id<MTLComputePipelineState> product[2]; /**< @~japanese INT8の余りの行列積パイプライン。添字0は単一区間（1024項以下）用、添字1は複数区間の加算用。
                                             * @~english INT8 modular matrix multiplication pipelines: index 0 for a
                                             * single chunk (at most 1024 terms), index 1 for accumulating multiple
                                             * chunks.
                                             * @~
                                             */
    id<MTLComputePipelineState> combine2; /**< @~japanese 2段のStrassen法の49個のブロック積から16個の出力サブブロックの余りを組み立てるパイプライン。
                                           * @~english Pipeline assembling 16 output sub-blocks from the 49 block
                                           * products of 2-level Strassen multiplication.
                                           * @~
                                           */
    id<MTLComputePipelineState> reconstruct[2][FP64_RECONSTRUCTION_COUNT]; /**< @~japanese 多倍長整数の桁数ごとに用意したCRT復元とFP64丸めのパイプライン。第1添字0は通常（および2段Strassen合成後）用、1は1段Strassen融合用。
                                                                            * @~english CRT reconstruction and FP64
                                                                            * rounding pipelines indexed by
                                                                            * [fused_strassen1][digit_capacity_index].
                                                                            * @~
                                                                            */
    uint32_t plan_inner; /**< @~japanese 現在のCRT定数表を作成したときの内積の項数。未作成の場合は0。
                          * @~english Dot-product length for which the current CRT constant table was built, or 0 if
                          * none has been built yet.
                          * @~
                          */
    uint32_t plan_precision_a; /**< @~japanese 現在のCRT定数表を作成したときの行列Aの整数幅。
                                * @~english Integer width of matrix A for which the current CRT constant table was
                                * built.
                                * @~
                                */
    uint32_t plan_precision_b; /**< @~japanese 現在のCRT定数表を作成したときの行列Bの整数幅。
                                * @~english Integer width of matrix B for which the current CRT constant table was
                                * built.
                                * @~
                                */
    char *device_name; /**< @~japanese 計算器が所有するUTF-8のデバイス名文字列。
                        * @~english UTF-8 device name string owned by the multiplier.
                        * @~
                        */
    id<MTLBuffer> workspace[FP64_WORKSPACE_COUNT]; /**< @~japanese 用途ごとに確保して再利用するMetalバッファー。
                                                    * @~english Metal buffers allocated and reused for each workspace
                                                    * role.
                                                    * @~
                                                    */
}
@end

@implementation AppleFP64Multiplier

/**
 * @~japanese
 * @brief Objective-CのARC管理対象外であるC文字列のデバイス名を解放する。
 * @~english
 * @brief Free the C-string device name not managed by Objective-C ARC.
 * @~
 */
- (void)dealloc
{
    free(device_name);
}

@end

/**
 * @~japanese
 * @brief 失敗時の診断メッセージを複製してerrorへ格納し、状態コードを返す。
 * @param[out] error 診断メッセージの格納先。NULLを指定した場合はメッセージを格納しない。
 * @param[in] status 返す失敗の状態コード。
 * @param[in] message UTF-8の診断メッセージ文字列。
 * @return 引数のstatus。ただし診断メッセージのメモリー確保に失敗した場合はAPPLE_FP64_OUT_OF_MEMORY。
 * @~english
 * @brief Duplicate a diagnostic message into error and return the failure status code.
 * @param[out] error Destination for the diagnostic message, or NULL if no message is requested.
 * @param[in] status Failure status code to return.
 * @param[in] message UTF-8 diagnostic message string.
 * @return status, or APPLE_FP64_OUT_OF_MEMORY if duplicating the message fails.
 * @~
 */
static apple_fp64_status_t fp64_fail(apple_fp64_error_t *error,
                                    apple_fp64_status_t status, const char *message)
{
    if (error != NULL) {
        error->message = strdup(message);
        if (error->message == NULL) return APPLE_FP64_OUT_OF_MEMORY;
    }
    return status;
}

/**
 * @~japanese
 * @brief 行数、列数、および1要素あたりのバイト数の積を、size_tのオーバーフローを検査しながら求める。
 * @param[in] rows 行数。
 * @param[in] columns 列数。
 * @param[in] element_bytes 1要素あたりのバイト数。
 * @param[out] bytes 算出した合計バイト数の格納先。
 * @return 積がsize_tの範囲内に収まる場合はtrue、オーバーフローする場合はfalse。
 * @~english
 * @brief Compute rows * columns * element_bytes while checking for size_t overflow.
 * @param[in] rows Number of rows.
 * @param[in] columns Number of columns.
 * @param[in] element_bytes Number of bytes per element.
 * @param[out] bytes Destination for the total byte count.
 * @return true if the product fits in size_t, false on overflow.
 * @~
 */
static bool fp64_checked_size(size_t rows, size_t columns, size_t element_bytes, size_t *bytes)
{
    if (columns != 0 && rows > SIZE_MAX / columns) return false;
    size_t count = rows * columns;
    if (element_bytes != 0 && count > SIZE_MAX / element_bytes) return false;
    *bytes = count * element_bytes;
    return true;
}

/**
 * @~japanese
 * @brief 指定された仮想アドレス範囲のすべてのページが読み書き可能としてマップされているかを検査する。
 * @param[in] begin ページ境界に揃えた開始アドレス。
 * @param[in] length ページサイズの整数倍で表した検査バイト数（1以上）。
 * @return 全範囲が隙間なくVM_PROT_READ | VM_PROT_WRITEを持つ場合はtrue、読み取り専用ページまたは未マップ領域を含む場合はfalse。
 * @~english
 * @brief Check whether every virtual memory page in the given range is mapped with read-write permissions.
 * @param[in] begin Page-aligned starting virtual address.
 * @param[in] length Positive byte length rounded to a multiple of the page size.
 * @return true if the entire range is contiguously mapped with VM_PROT_READ | VM_PROT_WRITE, otherwise false.
 * @~
 */
static bool fp64_is_writable_range(uintptr_t begin, size_t length)
{
    mach_vm_address_t cursor = (mach_vm_address_t)begin;
    mach_vm_address_t limit = cursor + (mach_vm_address_t)length;
    if (limit < cursor) return false;
    // MTLResourceStorageModeShared の newBufferWithBytesNoCopy: は読み取り専用セグメント（__DATA_CONST など）を渡すと
    // GPU 実行時にバスエラーを起こすため、全ページが書き込み可能であることを事前に確かめる。
    while (cursor < limit) {
        mach_vm_address_t region_address = cursor;
        mach_vm_size_t region_size = 0;
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object_name = MACH_PORT_NULL;
        kern_return_t kr = mach_vm_region(mach_task_self(), &region_address, &region_size,
                                          VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info,
                                          &info_count, &object_name);
        if (MACH_PORT_VALID(object_name))
            mach_port_deallocate(mach_task_self(), object_name);
        if (kr != KERN_SUCCESS || region_address > cursor || region_size == 0)
            return false;
        if ((info.protection & (VM_PROT_READ | VM_PROT_WRITE)) != (VM_PROT_READ | VM_PROT_WRITE))
            return false;
        if (region_size >= limit - region_address)
            return true;
        cursor = region_address + region_size;
    }
    return true;
}

/**
 * @~japanese
 * @brief 内積の項数と整数幅から、必要な法の組み合わせとCRT復元用の定数表を作成する。
 * @param[in] k 内積の項数（1以上）。
 * @param[in] precision_a 行列Aの整数幅。
 * @param[in] precision_b 行列Bの整数幅。
 * @param[out] plan 作成したCRT定数表の格納先。
 * @return 利用可能な法の積で内積の数値範囲を表現できる場合はtrue、表現範囲を超える場合はfalse。
 * @~english
 * @brief Build the active modulus set and CRT constant tables for the given dot-product length and integer
 * widths.
 * @param[in] k Positive number of terms in each dot product.
 * @param[in] precision_a Integer width of matrix A.
 * @param[in] precision_b Integer width of matrix B.
 * @param[out] plan Destination for the constructed CRT constant tables.
 * @return true if the product of available moduli covers the required dot-product range, otherwise false.
 * @~
 */
static bool fp64_make_plan(uint32_t k, uint32_t precision_a, uint32_t precision_b,
                           fp64_crt_plan_t *plan)
{
    uint64_t precision = (uint64_t)precision_a + precision_b;
    if (precision + fp64_word_bit_length(k) + 1 > FP64_MAX_LIMBS * FP64_DIGIT_BITS)
        return false;
    // 符号付きの厳密な内積は [-K * 2^(p_A + p_B), K * 2^(p_A + p_B)] に収まるため、
    // 法の積 P が bound = 2 * K * 2^(p_A + p_B) を超えるまで大きい順から法を追加する。
    fp64_big_uint_t bound = {0};
    for (fp64_word_t bit = 0; bit < 32; ++bit) {
        if ((k >> bit) & 1u) {
            fp64_word_t position = (fp64_word_t)precision + 1 + bit;
            bound.digits[position / FP64_DIGIT_BITS] |= 1u << (position % FP64_DIGIT_BITS);
        }
    }
    memset(plan, 0, sizeof(*plan));
    plan->product.digits[0] = 1;
    for (fp64_word_t index = 0; index < FP64_MAX_MODULI; ++index) {
        fp64_word_t value = FP64_CRT_MODULI[index];
        fp64_modulus_t modulus = {value, (fp64_word_t)((1ull << 32) / value),
                                 (fp64_word_t)((1ull << 32) % value)};
        fp64_word_t t = plan->count++;
        plan->moduli[t] = modulus;
        fp64_big_add_scaled(&plan->product, plan->product, value - 1, FP64_MAX_LIMBS);
        if (fp64_big_compare(plan->product, bound, FP64_MAX_LIMBS) > 0) {
            plan->limbs = (fp64_big_bit_length(plan->product, FP64_MAX_LIMBS)
                           + fp64_word_bit_length(plan->count * 255u) + FP64_DIGIT_BITS - 1) / FP64_DIGIT_BITS;
            fp64_word_t carry = 0;
            for (int i = (int)plan->limbs - 1; i >= 0; --i) {
                plan->half_product.digits[i] = (plan->product.digits[i] >> 1)
                                               | (carry << (FP64_DIGIT_BITS - 1));
                carry = plan->product.digits[i] & 1u;
            }
            fp64_word_t precision_limit = precision_a > precision_b ? precision_a : precision_b;
            for (fp64_word_t m_index = 0; m_index < plan->count; ++m_index) {
                fp64_modulus_t active = plan->moduli[m_index];
                fp64_big_uint_t basis = {0};
                fp64_word_t remainder = 0;
                for (int digit = (int)plan->limbs - 1; digit >= 0; --digit) {
                    fp64_word_t dividend = (remainder << FP64_DIGIT_BITS) | plan->product.digits[digit];
                    basis.digits[digit] = dividend / active.value;
                    remainder = dividend % active.value;
                }
                assert(remainder == 0);
                remainder = fp64_big_mod(basis, active, plan->limbs);
                fp64_word_t inverse = 1;
                while (fp64_word_mod(remainder * inverse, active) != 1) ++inverse;
                fp64_big_add_scaled(&plan->coefficients[m_index], basis, inverse, plan->limbs);
                plan->ratios[m_index] = (float)((double)inverse / active.value);
                fp64_word_t low = 1, high = active.word_weight;
                for (fp64_word_t exponent = 0; exponent < precision_limit; ++exponent) {
                    plan->powers[m_index][exponent] = (unsigned short)(low | (high << 8));
                    low *= 2;
                    if (low >= active.value) low -= active.value;
                    high *= 2;
                    if (high >= active.value) high -= active.value;
                }
            }
            return true;
        }
    }
    return false;
}

/**
 * @~japanese
 * @brief 指定された容量以上のMetalバッファーを計算器の作業領域から再利用するか、新しく確保する。
 * @param[in,out] backend 作業領域を所有する計算器。
 * @param[in] kind 確保または再利用するバッファーの用途。
 * @param[in] bytes 必要な最小バイト数。
 * @param[in,out] measurement 確保したバッファー容量を加算する測定値。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 成功した場合はAPPLE_FP64_SUCCESS、失敗した場合はAPPLE_FP64_METAL_ERROR。
 * @~english
 * @brief Reuse an existing Metal workspace buffer of sufficient capacity or allocate a new one.
 * @param[in,out] backend Multiplier owning the workspace buffers.
 * @param[in] kind Workspace buffer role.
 * @param[in] bytes Minimum required capacity in bytes.
 * @param[in,out] measurement Measurement structure to which the buffer's capacity is added.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return APPLE_FP64_SUCCESS on success, or APPLE_FP64_METAL_ERROR on failure.
 * @~
 */
static apple_fp64_status_t fp64_reserve_buffer(AppleFP64Multiplier *backend, fp64_workspace_t kind,
                                              size_t bytes, apple_fp64_measurement_t *measurement,
                                              apple_fp64_error_t *error)
{
    if (bytes > backend->device.maxBufferLength)
        return fp64_fail(error, APPLE_FP64_METAL_ERROR, "作業領域がMetalデバイスのバッファー上限を超えます。");
    id<MTLBuffer> buffer = backend->workspace[kind];
    if (buffer == nil || buffer.length < bytes) {
        // CPUとやり取りする定数表・解析結果・入力行列はSharedモード、GPU内部だけで使う中間領域はPrivateモードで確保する。
        MTLResourceOptions storage = kind <= FP64_INPUT_B ? MTLResourceStorageModeShared
                                                         : MTLResourceStorageModePrivate;
        buffer = [backend->device newBufferWithLength:bytes options:storage];
        if (buffer == nil)
            return fp64_fail(error, APPLE_FP64_METAL_ERROR, "Metalの作業領域を確保できません。");
        backend->workspace[kind] = buffer;
    }
    measurement->workspace_bytes += buffer.length;
    return APPLE_FP64_SUCCESS;
}

/**
 * @~japanese
 * @brief 入力行列のポインターをユニファイドメモリー上で直接Metalバッファーとして共有するか、作業領域へ複製する。
 * @param[in,out] backend デバイスと作業領域を所有する計算器。
 * @param[in] fallback_kind 直接共有しない場合に複製先として使う作業領域（FP64_INPUT_AまたはFP64_INPUT_B）。
 * @param[in] values 入力行列の要素配列。
 * @param[in] bytes 入力行列のバイト数（1以上）。
 * @param[out] out_buffer GPUカーネルへ渡すMetalバッファーの格納先。
 * @param[out] out_offset out_buffer先頭から入力データ開始位置までのバイトオフセット。
 * @param[in,out] measurement 使用するバッファー容量を加算する測定値。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 成功した場合はAPPLE_FP64_SUCCESS、失敗した場合はAPPLE_FP64_METAL_ERROR。
 * @~english
 * @brief Wrap an input matrix directly in a zero-copy Metal buffer when profitable and writable, or copy it into
 * a retained workspace buffer.
 * @param[in,out] backend Multiplier owning the device and workspace buffers.
 * @param[in] fallback_kind Workspace role (FP64_INPUT_A or FP64_INPUT_B) used when copying.
 * @param[in] values Input matrix element array.
 * @param[in] bytes Positive byte size of the input matrix.
 * @param[out] out_buffer Destination for the Metal buffer bound to GPU kernels.
 * @param[out] out_offset Byte offset from the start of out_buffer to values.
 * @param[in,out] measurement Measurement structure accumulating used Metal buffer capacity.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return APPLE_FP64_SUCCESS on success, or APPLE_FP64_METAL_ERROR on failure.
 * @~
 */
static apple_fp64_status_t fp64_bind_input(AppleFP64Multiplier *backend, fp64_workspace_t fallback_kind,
                                          const double *values, size_t bytes,
                                          id<MTLBuffer> *out_buffer, NSUInteger *out_offset,
                                          apple_fp64_measurement_t *measurement, apple_fp64_error_t *error)
{
    uintptr_t address = (uintptr_t)values;
    if (bytes >= FP64_ZERO_COPY_MIN_BYTES && (address % sizeof(fp64_bits_t)) == 0) {
        size_t page_size = (size_t)getpagesize();
        uintptr_t page_base = address & ~(uintptr_t)(page_size - 1);
        size_t offset = (size_t)(address - page_base);
        if (bytes <= SIZE_MAX - offset - (page_size - 1)) {
            size_t mapped_bytes = (offset + bytes + page_size - 1) & ~(page_size - 1);
            if (mapped_bytes <= backend->device.maxBufferLength
                && fp64_is_writable_range(page_base, mapped_bytes)) {
                id<MTLBuffer> shared = [backend->device newBufferWithBytesNoCopy:(void *)page_base
                                                                          length:mapped_bytes
                                                                         options:MTLResourceStorageModeShared
                                                                     deallocator:nil];
                if (shared != nil) {
                    *out_buffer = shared;
                    *out_offset = (NSUInteger)offset;
                    measurement->workspace_bytes += shared.length;
                    return APPLE_FP64_SUCCESS;
                }
            }
        }
    }
    apple_fp64_status_t status = fp64_reserve_buffer(backend, fallback_kind, bytes, measurement, error);
    if (status != APPLE_FP64_SUCCESS) return status;
    id<MTLBuffer> buffer = backend->workspace[fallback_kind];
    memcpy(buffer.contents, values, bytes);
    *out_buffer = buffer;
    *out_offset = 0;
    return APPLE_FP64_SUCCESS;
}

/**
 * @~japanese
 * @brief 入力解析で得られた整数幅に対応するCRT定数表を再利用するか、新しく作成してMetalバッファーへ書き込む。
 * @param[in,out] backend CRT定数表を保持する計算器。
 * @param[in] inner 内積の項数。
 * @param[in] analysis GPUが求めた整数幅と非有限値の有無。
 * @param[out] modular CRTによる行列積を実行できる場合はtrue、範囲外または非有限値を含む場合はfalse。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return バッファー確保の成否。整数幅がCRTの範囲を超える場合も関数自体はAPPLE_FP64_SUCCESSを返し、*modularをfalseにする。
 * @~english
 * @brief Reuse or build the CRT constant table matching the analyzed integer widths and copy it into the Metal
 * buffer.
 * @param[in,out] backend Multiplier retaining the CRT constant table.
 * @param[in] inner Number of terms in each dot product.
 * @param[in] analysis GPU analysis containing the required integer widths and nonfinite flag.
 * @param[out] modular Set to true if modular CRT multiplication is usable, or false if out of range or
 * nonfinite.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Buffer allocation status. Exceeding the CRT range is not an error and returns APPLE_FP64_SUCCESS with
 * *modular set to false.
 * @~
 */
static apple_fp64_status_t fp64_prepare_plan(AppleFP64Multiplier *backend, uint32_t inner,
                                            const fp64_input_analysis_t *analysis, bool *modular,
                                            apple_fp64_error_t *error)
{
    *modular = analysis->nonfinite == 0;
    if (!*modular || (backend->plan_inner == inner && backend->plan_precision_a == analysis->precision_a
                                                  && backend->plan_precision_b == analysis->precision_b))
        return APPLE_FP64_SUCCESS;
    fp64_crt_plan_t coefficients;
    *modular = fp64_make_plan(inner, analysis->precision_a, analysis->precision_b, &coefficients);
    if (!*modular) return APPLE_FP64_SUCCESS;
    apple_fp64_measurement_t allocation_measurement = {0};
    apple_fp64_status_t status = fp64_reserve_buffer(backend, FP64_PLAN, sizeof(coefficients),
                                                    &allocation_measurement, error);
    if (status != APPLE_FP64_SUCCESS) return status;
    memcpy(backend->workspace[FP64_PLAN].contents, &coefficients, sizeof(coefficients));
    backend->plan_inner = inner;
    backend->plan_precision_a = analysis->precision_a;
    backend->plan_precision_b = analysis->precision_b;
    return APPLE_FP64_SUCCESS;
}

/**
 * @~japanese
 * @brief 指定されたサンプル数以上のGPUタイムスタンプ用サンプルバッファーを再利用または確保する。
 * @param[in,out] backend カウンターセットとサンプルバッファーを所有する計算器。
 * @param[in] sample_count 必要なサンプル数。
 * @param[out] status 失敗したときの状態コードの格納先。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 利用可能なサンプルバッファー。ステージ境界サンプリング非対応環境ではnil（statusはAPPLE_FP64_SUCCESSのまま）。
 * @~english
 * @brief Reuse or allocate a GPU timestamp counter sample buffer holding at least sample_count entries.
 * @param[in,out] backend Multiplier owning the counter set and sample buffer.
 * @param[in] sample_count Required number of timestamp samples.
 * @param[out] status Destination for the failure status code.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Usable counter sample buffer, or nil when stage-boundary counter sampling is unsupported.
 * @~
 */
static id<MTLCounterSampleBuffer> fp64_prepare_counters(AppleFP64Multiplier *backend, size_t sample_count,
                                                        apple_fp64_status_t *status, apple_fp64_error_t *error)
{
    if (backend->timestamp_set == nil) return nil;
    if (backend->counter_buffer == nil || backend->counter_buffer.sampleCount < sample_count) {
        size_t capacity = sample_count < FP64_MIN_COUNTER_SAMPLES ? FP64_MIN_COUNTER_SAMPLES : sample_count;
        MTLCounterSampleBufferDescriptor *descriptor = [MTLCounterSampleBufferDescriptor new];
        descriptor.counterSet = backend->timestamp_set;
        descriptor.storageMode = MTLStorageModeShared;
        descriptor.sampleCount = capacity;
        NSError *detail = nil;
        id<MTLCounterSampleBuffer> buffer = [backend->device newCounterSampleBufferWithDescriptor:descriptor
                                                                                            error:&detail];
        if (buffer == nil) {
            *status = fp64_fail(error, APPLE_FP64_METAL_ERROR,
                                [NSString stringWithFormat:@"Metalのタイムスタンプバッファーを確保できません: %@",
                                                           detail.localizedDescription].UTF8String);
            return nil;
        }
        backend->counter_buffer = buffer;
    }
    return backend->counter_buffer;
}

/**
 * @~japanese
 * @brief コンパイル済みのMetalライブラリーから指定した名前のカーネルを取得し、計算パイプラインを作成する。
 * @param[in] backend デバイスを所有する計算器。
 * @param[in] library 読み込み済みのMetalライブラリー。
 * @param[in] name 取得するカーネルの関数名。
 * @param[out] status 失敗したときの状態コードの格納先。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 作成した計算パイプライン。失敗した場合はnil。
 * @~english
 * @brief Look up a kernel function by name in the compiled Metal library and create a compute pipeline state.
 * @param[in] backend Multiplier owning the Metal device.
 * @param[in] library Loaded Metal library.
 * @param[in] name Kernel function name.
 * @param[out] status Destination for the failure status code.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Created compute pipeline state, or nil on failure.
 * @~
 */
static id<MTLComputePipelineState> fp64_pipeline(AppleFP64Multiplier *backend, id<MTLLibrary> library,
                                               NSString *name, apple_fp64_status_t *status,
                                               apple_fp64_error_t *error)
{
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (function == nil) {
        *status = fp64_fail(error, APPLE_FP64_METAL_ERROR,
                           [NSString stringWithFormat:@"Metalカーネルを取得できません: %@", name].UTF8String);
        return nil;
    }
    NSError *detail = nil;
    id<MTLComputePipelineState> pipeline = [backend->device newComputePipelineStateWithFunction:function
                                                                                          error:&detail];
    if (pipeline == nil)
        *status = fp64_fail(error, APPLE_FP64_METAL_ERROR,
                           [NSString stringWithFormat:@"Metalパイプラインを作成できません: %@",
                                                      detail.localizedDescription].UTF8String);
    return pipeline;
}

/**
 * @~japanese
 * @brief コマンドキューから未保持参照型の新しい未投入Metalコマンドバッファーを作成する。
 * @param[in] backend コマンドキューを所有する計算器。
 * @param[out] status 失敗したときの状態コードの格納先。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 作成したコマンドバッファー。失敗した場合はnil。
 * @pre コマンドバッファーへ記録したすべてのMetal資源は、waitUntilCompletedが完了するまで呼び出し側で強参照を保持すること。
 * @~english
 * @brief Create a new uncommitted Metal command buffer with unretained references from the command queue.
 * @param[in] backend Multiplier owning the command queue.
 * @param[out] status Destination for the failure status code.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Created command buffer, or nil on failure.
 * @pre The caller must keep strong references to all encoded Metal resources until waitUntilCompleted finishes.
 * @~
 */
static id<MTLCommandBuffer> fp64_command(AppleFP64Multiplier *backend, apple_fp64_status_t *status,
                                        apple_fp64_error_t *error)
{
    id<MTLCommandBuffer> command = [backend->queue commandBufferWithUnretainedReferences];
    if (command == nil) *status = fp64_fail(error, APPLE_FP64_METAL_ERROR, "Metalの実行指示を作成できません。");
    return command;
}

/**
 * @~japanese
 * @brief 指定したディスパッチ方式と任意のステージ境界タイムスタンプ記録を備えたMetal計算エンコーダーを作成する。
 * @param[in] command エンコーダーを作成するコマンドバッファー。
 * @param[in] dispatch_type エンコーダー内のカーネルを直列（Serial）または並行（Concurrent）のどちらで実行するかの指定。
 * @param[in] counters 開始・終了時刻を記録するサンプルバッファー。記録しない場合はnil。
 * @param[in] sample_begin counters内で開始時刻を書き込むサンプル番号（終了時刻はsample_begin + 1）。
 * @param[out] status 失敗したときの状態コードの格納先。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 作成した計算エンコーダー。失敗した場合はnil。
 * @~english
 * @brief Create a Metal compute command encoder with optional stage-boundary timestamp sampling.
 * @param[in] command Command buffer from which to create the encoder.
 * @param[in] dispatch_type Serial or concurrent dispatch execution mode within the encoder.
 * @param[in] counters Counter sample buffer recording encoder start and end timestamps, or nil to skip sampling.
 * @param[in] sample_begin Sample index for the start timestamp (end timestamp uses sample_begin + 1).
 * @param[out] status Destination for the failure status code.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Created compute command encoder, or nil on failure.
 * @~
 */
static id<MTLComputeCommandEncoder> fp64_stage_encoder(id<MTLCommandBuffer> command,
                                                       MTLDispatchType dispatch_type,
                                                       id<MTLCounterSampleBuffer> counters,
                                                       NSUInteger sample_begin,
                                                       apple_fp64_status_t *status,
                                                       apple_fp64_error_t *error)
{
    id<MTLComputeCommandEncoder> encoder;
    if (counters != nil) {
        MTLComputePassDescriptor *pass = [MTLComputePassDescriptor computePassDescriptor];
        pass.dispatchType = dispatch_type;
        MTLComputePassSampleBufferAttachmentDescriptor *attachment = pass.sampleBufferAttachments[0];
        attachment.sampleBuffer = counters;
        attachment.startOfEncoderSampleIndex = sample_begin;
        attachment.endOfEncoderSampleIndex = sample_begin + 1;
        encoder = [command computeCommandEncoderWithDescriptor:pass];
    } else {
        encoder = [command computeCommandEncoderWithDispatchType:dispatch_type];
    }
    if (encoder == nil)
        *status = fp64_fail(error, APPLE_FP64_METAL_ERROR, "Metalの計算エンコーダーを作成できません。");
    return encoder;
}

/**
 * @~japanese
 * @brief 行ごとまたは列ごとの指数の範囲を調べるカーネルを計算エンコーダーへ設定し、直接または間接ディスパッチを記録する。
 * @param[in] backend パイプラインと作業領域を所有する計算器。
 * @param[in] encoder コマンドを記録する計算エンコーダー。
 * @param[in] input 解析対象の入力行列バッファー。
 * @param[in] input_offset input内のバイトオフセット。
 * @param[in] parameters 行列全体の寸法。
 * @param[in] input_b 行列Bを解析する場合はtrue、行列Aを解析する場合はfalse。
 * @param[in] inner_axis 内積方向の調整量を求めるためにAの列またはBの行を解析する場合はtrue、通常のAの行またはBの列を解析する場合はfalse。
 * @param[in] indirect_slot 間接ディスパッチを使う場合のindirect_grids内の番号（0以上）。直接ディスパッチの場合は負の値。
 * @~english
 * @brief Bind a row-scale or column-scale analysis kernel and encode either a direct or an indirect dispatch.
 * @param[in] backend Multiplier owning the pipelines and workspace buffers.
 * @param[in] encoder Compute command encoder recording the dispatch.
 * @param[in] input Metal buffer containing the matrix to analyze.
 * @param[in] input_offset Byte offset within input.
 * @param[in] parameters Dimensions of the full matrices.
 * @param[in] input_b true when analyzing matrix B, false when analyzing matrix A.
 * @param[in] inner_axis true when analyzing columns of A or rows of B to compute inner-dimension adjustments,
 * false when analyzing rows of A or columns of B.
 * @param[in] indirect_slot Slot index in indirect_grids for indirect dispatch, or negative for direct dispatch.
 * @~
 */
static void fp64_encode_scales(AppleFP64Multiplier *backend, id<MTLComputeCommandEncoder> encoder,
                               id<MTLBuffer> input, NSUInteger input_offset,
                               fp64_batch_parameters_t parameters, bool input_b, bool inner_axis,
                               int indirect_slot)
{
    bool columns = input_b != inner_axis;
    bool shifted = parameters.shifted != 0 && !inner_axis;
    // 内積方向の調整量を求める準備（inner_axis == true）ではAの列とBの行を走査するため、寸法のフィールドをカーネルの走査方向へ入れ替える。
    if (inner_axis) {
        if (input_b) {
            parameters.rows = parameters.inner;
            parameters.inner = parameters.columns;
        } else {
            parameters.columns = parameters.inner;
            parameters.inner = parameters.rows;
        }
    }
    [encoder setComputePipelineState:columns ? backend->column_scales[shifted] : backend->row_scales[shifted]];
    [encoder setBuffer:input offset:input_offset atIndex:0];
    [encoder setBuffer:backend->workspace[input_b ? FP64_SCALES_B : FP64_SCALES_A] offset:0 atIndex:1];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:2];
    [encoder setBuffer:backend->workspace[FP64_INNER_SHIFTS] offset:0 atIndex:3];
    MTLSize group_threads = MTLSizeMake(columns ? 32 * FP64_COLUMN_SIMD_GROUPS : 32 * FP64_ROW_SIMD_GROUPS, 1, 1);
    if (indirect_slot >= 0) {
        NSUInteger grid_offset = offsetof(fp64_input_analysis_t, indirect_grids)
                               + (NSUInteger)indirect_slot * 3u * sizeof(fp64_word_t);
        [encoder dispatchThreadgroupsWithIndirectBuffer:backend->workspace[FP64_ANALYSIS]
                                   indirectBufferOffset:grid_offset
                                  threadsPerThreadgroup:group_threads];
    } else {
        [encoder dispatchThreadgroups:MTLSizeMake(columns ? (parameters.columns + 31) / 32 : parameters.rows, 1, 1)
               threadsPerThreadgroup:group_threads];
    }
}

/**
 * @~japanese
 * @brief GPUで入力の指数範囲と条件付き指数調整を単一のコマンドバッファーで実行し、FP64_ANALYSISバッファーへ結果を取得する。
 * @param[in,out] backend パイプライン、イベント、作業領域を所有する計算器。
 * @param[in] input_a 行列AのMetalバッファー。
 * @param[in] offset_a input_a内のバイトオフセット。
 * @param[in] input_b 行列BのMetalバッファー。
 * @param[in] offset_b input_b内のバイトオフセット。
 * @param[in] parameters 行列全体の寸法。
 * @param[out] out_command 投入した解析コマンドバッファーの格納先（最終完了確認とGPU実行時間取得に使用する）。
 * @param[in,out] measurement CPUの待機時間を加算する測定値。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 解析の投入および結果待機の成否。
 * @~english
 * @brief Execute input exponent analysis and conditional inner-dimension exponent adjustment in a single GPU
 * command buffer and populate FP64_ANALYSIS.
 * @param[in,out] backend Multiplier owning pipelines, shared event, and workspace buffers.
 * @param[in] input_a Metal buffer for matrix A.
 * @param[in] offset_a Byte offset within input_a.
 * @param[in] input_b Metal buffer for matrix B.
 * @param[in] offset_b Byte offset within input_b.
 * @param[in] parameters Full-matrix dimensions.
 * @param[out] out_command Destination for the committed analysis command buffer.
 * @param[in,out] measurement Measurement structure accumulating CPU wait time.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Status of submitting and waiting for the analysis results.
 * @~
 */
static apple_fp64_status_t fp64_analyse_inputs(AppleFP64Multiplier *backend,
                                              id<MTLBuffer> input_a, NSUInteger offset_a,
                                              id<MTLBuffer> input_b, NSUInteger offset_b,
                                              fp64_batch_parameters_t parameters,
                                              id<MTLCommandBuffer> *out_command,
                                              apple_fp64_measurement_t *measurement,
                                              apple_fp64_error_t *error)
{
    *out_command = nil;
    apple_fp64_status_t status = APPLE_FP64_SUCCESS;
    id<MTLCommandBuffer> command = fp64_command(backend, &status, error);
    if (command == nil) return status;
    id<MTLComputeCommandEncoder> encoder = fp64_stage_encoder(command, MTLDispatchTypeConcurrent,
                                                             nil, 0, &status, error);
    if (encoder == nil) return status;

    fp64_encode_scales(backend, encoder, input_a, offset_a, parameters, false, false, -1);
    fp64_encode_scales(backend, encoder, input_b, offset_b, parameters, true, false, -1);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [encoder setComputePipelineState:backend->analysis[0]];
    [encoder setBuffer:backend->workspace[FP64_SCALES_A] offset:0 atIndex:0];
    [encoder setBuffer:backend->workspace[FP64_SCALES_B] offset:0 atIndex:1];
    [encoder setBuffer:backend->workspace[FP64_ANALYSIS] offset:0 atIndex:2];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 初回の集計で有限入力が49個の法の積を超えた場合だけ、analyse_inputs カーネルが indirect_grids[0..5] に非ゼロのグリッドを書き込み、
    // CPUとの往復なしに同一エンコーダー内で内積方向の指数調整と再集計を続けて実行する。
    fp64_encode_scales(backend, encoder, input_a, offset_a, parameters, false, true, 0);
    fp64_encode_scales(backend, encoder, input_b, offset_b, parameters, true, true, 1);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [encoder setComputePipelineState:backend->inner_shifts];
    [encoder setBuffer:backend->workspace[FP64_SCALES_A] offset:0 atIndex:0];
    [encoder setBuffer:backend->workspace[FP64_SCALES_B] offset:0 atIndex:1];
    [encoder setBuffer:backend->workspace[FP64_INNER_SHIFTS] offset:0 atIndex:2];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
    [encoder dispatchThreadgroupsWithIndirectBuffer:backend->workspace[FP64_ANALYSIS]
                               indirectBufferOffset:offsetof(fp64_input_analysis_t, indirect_grids) + 2u * 3u * sizeof(fp64_word_t)
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    fp64_batch_parameters_t shifted_parameters = parameters;
    shifted_parameters.shifted = 1;
    fp64_encode_scales(backend, encoder, input_a, offset_a, shifted_parameters, false, false, 3);
    fp64_encode_scales(backend, encoder, input_b, offset_b, shifted_parameters, true, false, 4);
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [encoder setComputePipelineState:backend->analysis[1]];
    [encoder setBuffer:backend->workspace[FP64_SCALES_A] offset:0 atIndex:0];
    [encoder setBuffer:backend->workspace[FP64_SCALES_B] offset:0 atIndex:1];
    [encoder setBuffer:backend->workspace[FP64_ANALYSIS] offset:0 atIndex:2];
    [encoder setBytes:&shifted_parameters length:sizeof(shifted_parameters) atIndex:3];
    [encoder dispatchThreadgroupsWithIndirectBuffer:backend->workspace[FP64_ANALYSIS]
                               indirectBufferOffset:offsetof(fp64_input_analysis_t, indirect_grids) + 5u * 3u * sizeof(fp64_word_t)
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder endEncoding];

    *out_command = command;
    if (backend->event != nil) {
        uint64_t target = ++backend->event_value;
        [command encodeSignalEvent:backend->event value:target];
        [command commit];
        double wait_start = fp64_monotonic_seconds();
        for (unsigned spin = 0; spin < FP64_EVENT_SPIN_LIMIT && backend->event.signaledValue < target; ++spin)
            __builtin_arm_yield();
        if (backend->event.signaledValue < target)
            [command waitUntilCompleted];
        measurement->wait_seconds += fp64_monotonic_seconds() - wait_start;
    } else {
        [command commit];
        double wait_start = fp64_monotonic_seconds();
        [command waitUntilCompleted];
        measurement->wait_seconds += fp64_monotonic_seconds() - wait_start;
    }
    if (command.status == MTLCommandBufferStatusError)
        return fp64_fail(error, APPLE_FP64_METAL_ERROR,
                         [NSString stringWithFormat:@"Metalの入力解析に失敗しました: %@",
                                                    command.error.localizedDescription].UTF8String);
    return APPLE_FP64_SUCCESS;
}

/**
 * @~japanese
 * @brief 行列の寸法とデバイスのバッファー上限からStrassen法の再帰段数（0、1、または2）を選び、必要な中間バッファー容量を計算する。
 * @param[in] m 行列Aの行数。
 * @param[in] n 行列Bの列数。
 * @param[in] k 内積の項数。
 * @param[in] modulus_count 使用する法の個数。
 * @param[in] max_buffer デバイスが単一バッファーに許可する最大バイト数。
 * @param[in,out] batch_rows 行のまとまりの大きさ（選択した段数に応じて2または4の倍数へ切り下げる）。
 * @param[in,out] bytes 用途ごとの必要バイト数配列。
 * @param[out] out_strassen 選択したStrassen段数（0、1、または2）の格納先。
 * @return 中間バッファーのバイト数がsize_tに収まる場合はtrue、オーバーフローする場合はfalse。
 * @~english
 * @brief Select the Strassen recursion depth (0, 1, or 2) based on matrix dimensions and device buffer limits,
 * and compute the required intermediate buffer sizes.
 * @param[in] m Number of rows in matrix A.
 * @param[in] n Number of columns in matrix B.
 * @param[in] k Number of dot-product terms.
 * @param[in] modulus_count Number of active moduli.
 * @param[in] max_buffer Maximum single-buffer byte length supported by the Metal device.
 * @param[in,out] batch_rows Row batch height (rounded down to a multiple of 2 or 4 when Strassen is selected).
 * @param[in,out] bytes Per-role workspace byte counts.
 * @param[out] out_strassen Destination for the selected Strassen depth (0, 1, or 2).
 * @return true if the required buffer sizes fit in size_t, false on overflow.
 * @~
 */
static bool fp64_select_strassen(uint32_t m, uint32_t n, uint32_t k, uint32_t modulus_count,
                                 size_t max_buffer, uint32_t *batch_rows,
                                 size_t bytes[FP64_WORKSPACE_COUNT], uint32_t *out_strassen)
{
    uint32_t requested = *batch_rows;
    if (m >= 2048u && n >= 2048u && k >= 1024u && m % 4u == 0u && n % 256u == 0u
        && k % 128u == 0u && requested >= 256u) {
        uint32_t aligned = (requested / 4u) * 4u;
        size_t op_a, op_b, res_c, comb_c;
        if (fp64_checked_size(aligned / 4u, k / 4u, 49u * (size_t)modulus_count, &op_a)
            && fp64_checked_size(k / 4u, n / 4u, 49u * (size_t)modulus_count, &op_b)
            && fp64_checked_size(aligned / 4u, n / 4u, 49u * (size_t)modulus_count, &res_c)
            && fp64_checked_size(aligned, n, modulus_count, &comb_c)
            && op_a <= max_buffer && op_b <= max_buffer && res_c <= max_buffer && comb_c <= max_buffer) {
            bytes[FP64_OPERANDS_A] = op_a;
            bytes[FP64_OPERANDS_B] = op_b;
            bytes[FP64_RESIDUES_C] = res_c;
            bytes[FP64_COMBINED_C] = comb_c;
            *batch_rows = aligned;
            *out_strassen = 2u;
            return true;
        }
    }
    if (m >= 1024u && n >= 1024u && k >= 512u && m % 2u == 0u && n % 128u == 0u
        && k % 64u == 0u && requested >= 128u) {
        uint32_t aligned = (requested / 2u) * 2u;
        size_t op_a, op_b, res_c;
        if (fp64_checked_size(aligned / 2u, k / 2u, 7u * (size_t)modulus_count, &op_a)
            && fp64_checked_size(k / 2u, n / 2u, 7u * (size_t)modulus_count, &op_b)
            && fp64_checked_size(aligned / 2u, n / 2u, 7u * (size_t)modulus_count, &res_c)
            && op_a <= max_buffer && op_b <= max_buffer && res_c <= max_buffer) {
            bytes[FP64_OPERANDS_A] = op_a;
            bytes[FP64_OPERANDS_B] = op_b;
            bytes[FP64_RESIDUES_C] = res_c;
            *batch_rows = aligned;
            *out_strassen = 1u;
            return true;
        }
    }
    *out_strassen = 0u;
    return fp64_checked_size(requested, k, modulus_count, &bytes[FP64_RESIDUES_A])
        && fp64_checked_size(k, n, modulus_count, &bytes[FP64_RESIDUES_B])
        && fp64_checked_size(requested, n, modulus_count, &bytes[FP64_RESIDUES_C]);
}

/**
 * @~japanese
 * @brief 入力行列からINT8の余り（または1段・2段Strassen法のブロック線形結合の余り）を生成するディスパッチを計算エンコーダーへ記録する。
 * @param[in] backend パイプラインと作業領域を所有する計算器。
 * @param[in] encoder ディスパッチを記録する計算エンコーダー。
 * @param[in] input 変換元の入力行列バッファー。
 * @param[in] input_offset input内のバイトオフセット。
 * @param[in] parameters 行列の寸法、整数幅、およびStrassen段数・指数調整の有無。
 * @param[in] columns 行列Bを変換する場合は1、行列Aの行のまとまりを変換する場合は0。
 * @~english
 * @brief Encode a dispatch converting an input matrix into INT8 residues (or 1-level / 2-level Strassen block
 * operands) into an open compute encoder.
 * @param[in] backend Multiplier owning the pipelines and workspace buffers.
 * @param[in] encoder Open compute command encoder recording the dispatch.
 * @param[in] input Metal buffer holding the source input matrix.
 * @param[in] input_offset Byte offset within input.
 * @param[in] parameters Matrix dimensions, integer widths, and Strassen/exponent-adjustment flags.
 * @param[in] columns One when converting matrix B, zero when converting a row batch of matrix A.
 * @~
 */
static void fp64_encode_prepare_dispatch(AppleFP64Multiplier *backend, id<MTLComputeCommandEncoder> encoder,
                                         id<MTLBuffer> input, NSUInteger input_offset,
                                         fp64_batch_parameters_t parameters, fp64_word_t columns)
{
    id<MTLBuffer> scales = backend->workspace[columns ? FP64_SCALES_B : FP64_SCALES_A];
    id<MTLBuffer> output = backend->workspace[parameters.strassen != 0
        ? (columns ? FP64_OPERANDS_B : FP64_OPERANDS_A)
        : (columns ? FP64_RESIDUES_B : FP64_RESIDUES_A)];
    id<MTLComputePipelineState> pipeline = parameters.strassen == 2u
        ? backend->operands2[parameters.shifted][columns]
        : (parameters.strassen == 1u ? backend->operands[parameters.shifted][columns]
                                     : backend->residues[parameters.shifted][columns]);
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:input offset:input_offset atIndex:0];
    [encoder setBuffer:scales offset:0 atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
    [encoder setBuffer:backend->workspace[FP64_PLAN] offset:0 atIndex:4];
    [encoder setBuffer:backend->workspace[FP64_INNER_SHIFTS] offset:0 atIndex:5];
    uint32_t width = (columns ? parameters.columns : parameters.inner) >> parameters.strassen;
    uint32_t height = (columns ? parameters.inner : parameters.rows) >> parameters.strassen;
    uint32_t group_width = parameters.strassen == 2u || width >= 128u ? 128u : 32u;
    uint32_t group_height = parameters.strassen == 2u ? 1u : (256u / group_width);
    [encoder dispatchThreadgroups:MTLSizeMake((width + group_width - 1u) / group_width,
                                             (height + group_height - 1u) / group_height, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, group_height, 1)];
}

/**
 * @~japanese
 * @brief 使用するすべての法（Strassen法ではすべての法と7個または49個のブロック積）に対するINT8の行列積ステージを記録する。
 * @param[in] backend パイプラインと作業領域を所有する計算器。
 * @param[in] command 記録先の未投入コマンドバッファー。
 * @param[in] counters ステージ境界のタイムスタンプを記録するサンプルバッファー（非対応時はnil）。
 * @param[in] sample_begin counters内で開始時刻を書き込むサンプル番号。
 * @param[in] parameters 行のまとまりの寸法と整数幅。
 * @param[in] count 使用する法の個数。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 記録の成否。
 * @~english
 * @brief Encode the INT8 modular matrix multiplication stage across all active moduli (and all 7 or 49 Strassen
 * block products when active).
 * @param[in] backend Multiplier owning the pipelines and workspace buffers.
 * @param[in] command Uncommitted command buffer to record into.
 * @param[in] counters Counter sample buffer recording stage timestamps, or nil.
 * @param[in] sample_begin Starting sample index in counters.
 * @param[in] parameters Row-batch dimensions and integer widths.
 * @param[in] count Number of active moduli.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Status of encoding the stage.
 * @~
 */
static apple_fp64_status_t fp64_encode_product(AppleFP64Multiplier *backend, id<MTLCommandBuffer> command,
                                              id<MTLCounterSampleBuffer> counters, NSUInteger sample_begin,
                                              fp64_batch_parameters_t parameters, fp64_word_t count,
                                              apple_fp64_error_t *error)
{
    apple_fp64_status_t status = APPLE_FP64_SUCCESS;
    id<MTLComputeCommandEncoder> encoder = fp64_stage_encoder(command, MTLDispatchTypeSerial,
                                                             counters, sample_begin, &status, error);
    if (encoder == nil) return status;
    bool strassen = parameters.strassen != 0;
    if (strassen) {
        parameters.rows >>= parameters.strassen;
        parameters.columns >>= parameters.strassen;
        parameters.inner >>= parameters.strassen;
        count *= parameters.strassen == 2u ? 49u : 7u;
    }
    id<MTLComputePipelineState> pipeline = backend->product[parameters.inner <= FP64_K_CHUNK ? 0 : 1];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:backend->workspace[strassen ? FP64_OPERANDS_A : FP64_RESIDUES_A] offset:0 atIndex:0];
    [encoder setBuffer:backend->workspace[strassen ? FP64_OPERANDS_B : FP64_RESIDUES_B] offset:0 atIndex:1];
    [encoder setBuffer:backend->workspace[FP64_RESIDUES_C] offset:0 atIndex:2];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
    [encoder setBuffer:backend->workspace[FP64_PLAN] offset:0 atIndex:4];
    [encoder setBuffer:backend->workspace[FP64_SCALES_A] offset:0 atIndex:5];
    [encoder setBuffer:backend->workspace[FP64_SCALES_B] offset:0 atIndex:6];
    [encoder dispatchThreadgroups:MTLSizeMake((parameters.columns + FP64_TILE_COLUMNS - 1) / FP64_TILE_COLUMNS,
                                             (parameters.rows + FP64_TILE_ROWS - 1) / FP64_TILE_ROWS, count)
           threadsPerThreadgroup:MTLSizeMake(32 * FP64_SIMD_GROUPS, 1, 1)];
    [encoder endEncoding];
    return APPLE_FP64_SUCCESS;
}

/**
 * @~japanese
 * @brief CRTによる多倍長整数の復元とFP64への丸め（1段Strassen融合または2段Strassenブロック合成を含む）ステージを記録する。
 * @param[in] backend パイプラインと作業領域を所有する計算器。
 * @param[in] command 記録先の未投入コマンドバッファー。
 * @param[in] counters ステージ境界のタイムスタンプを記録するサンプルバッファー（非対応時はnil）。
 * @param[in] sample_begin counters内で開始時刻を書き込むサンプル番号。
 * @param[in] parameters 行のまとまりの寸法と整数幅。
 * @param[in] limbs CRTの復元に要する多倍長整数の桁数。
 * @param[out] output 呼び出し側へ返す出力配列とメモリーを共有するMetalバッファー。
 * @param[out] error 失敗時の診断メッセージの格納先。NULLを指定できる。
 * @return 記録の成否。
 * @~english
 * @brief Encode the CRT reconstruction and FP64 rounding stage (including fused 1-level Strassen combination or
 * 2-level Strassen block assembly).
 * @param[in] backend Multiplier owning the pipelines and workspace buffers.
 * @param[in] command Uncommitted command buffer to record into.
 * @param[in] counters Counter sample buffer recording stage timestamps, or nil.
 * @param[in] sample_begin Starting sample index in counters.
 * @param[in] parameters Row-batch dimensions and integer widths.
 * @param[in] limbs Number of multi-precision integer digits required for CRT reconstruction.
 * @param[out] output Metal buffer sharing memory with the output array returned to the caller.
 * @param[out] error Destination for the failure diagnostic message. May be NULL.
 * @return Status of encoding the stage.
 * @~
 */
static apple_fp64_status_t fp64_encode_reconstruct(AppleFP64Multiplier *backend, id<MTLCommandBuffer> command,
                                                  id<MTLCounterSampleBuffer> counters, NSUInteger sample_begin,
                                                  fp64_batch_parameters_t parameters, fp64_word_t limbs,
                                                  id<MTLBuffer> output, apple_fp64_error_t *error)
{
    apple_fp64_status_t status = APPLE_FP64_SUCCESS;
    id<MTLComputeCommandEncoder> encoder = fp64_stage_encoder(command, MTLDispatchTypeSerial,
                                                             counters, sample_begin, &status, error);
    if (encoder == nil) return status;
    if (parameters.strassen == 2u) {
        uint32_t quarter_columns = parameters.columns >> 2, quarter_rows = parameters.rows >> 2;
        [encoder setComputePipelineState:backend->combine2];
        [encoder setBuffer:backend->workspace[FP64_RESIDUES_C] offset:0 atIndex:0];
        [encoder setBuffer:backend->workspace[FP64_COMBINED_C] offset:0 atIndex:1];
        [encoder setBytes:&parameters length:sizeof(parameters) atIndex:2];
        [encoder setBuffer:backend->workspace[FP64_PLAN] offset:0 atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((quarter_columns + 127u) / 128u, quarter_rows, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    size_t index = 0;
    while (limbs > FP64_RECONSTRUCTION_CAPACITIES[index]) ++index;
    bool fused_strassen1 = parameters.strassen == 1u;
    id<MTLComputePipelineState> pipeline = backend->reconstruct[fused_strassen1][index];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:backend->workspace[parameters.strassen == 2u ? FP64_COMBINED_C : FP64_RESIDUES_C]
                offset:0 atIndex:0];
    [encoder setBuffer:backend->workspace[FP64_SCALES_A] offset:0 atIndex:1];
    [encoder setBuffer:backend->workspace[FP64_SCALES_B] offset:0 atIndex:2];
    [encoder setBuffer:output offset:0 atIndex:3];
    [encoder setBytes:&parameters length:sizeof(parameters) atIndex:4];
    [encoder setBuffer:backend->workspace[FP64_PLAN] offset:0 atIndex:5];
    uint32_t group_width = parameters.columns >= 128u ? 128u : 32u;
    uint32_t group_height = 256u / group_width;
    [encoder dispatchThreadgroups:MTLSizeMake((parameters.columns + group_width - 1u) / group_width,
                                             (parameters.rows + group_height - 1u) / group_height, 1)
           threadsPerThreadgroup:MTLSizeMake(group_width, group_height, 1)];
    [encoder endEncoding];
    return APPLE_FP64_SUCCESS;
}

/**
 * @~japanese
 * @brief 完了した計算コマンドバッファーのタイムスタンプサンプルを解決し、ステージごとのGPU実行時間を測定値へ加算する。
 * @param[in] backend 基準タイムスタンプを保持する計算器。
 * @param[in] command 完了済みの計算コマンドバッファー。
 * @param[in] counters タイムスタンプを記録したサンプルバッファー（非使用時はnil）。
 * @param[in] batch_count 記録した行のまとまりの個数。
 * @param[in,out] measurement 各ステージのGPU実行時間を加算する測定値。
 * @~english
 * @brief Resolve stage-boundary GPU timestamps from a completed compute command buffer and accumulate per-stage
 * GPU execution times.
 * @param[in] backend Multiplier holding reference CPU/GPU timestamps.
 * @param[in] command Completed compute command buffer.
 * @param[in] counters Sample buffer holding stage timestamps, or nil.
 * @param[in] batch_count Number of encoded row batches.
 * @param[in,out] measurement Measurement structure receiving per-stage GPU durations.
 * @~
 */
static void fp64_accumulate_stage_times(AppleFP64Multiplier *backend, id<MTLCommandBuffer> command,
                                        id<MTLCounterSampleBuffer> counters, size_t batch_count,
                                        apple_fp64_measurement_t *measurement)
{
    size_t sample_count = batch_count * 6u;
    if (counters != nil && sample_count != 0) {
        NSData *resolved = [counters resolveCounterRange:NSMakeRange(0, sample_count)];
        if (resolved != nil && resolved.length >= sample_count * sizeof(MTLCounterResultTimestamp)) {
            MTLTimestamp cpu_now = 0, gpu_now = 0;
            [backend->device sampleTimestamps:&cpu_now gpuTimestamp:&gpu_now];
            double seconds_per_tick = gpu_now > backend->gpu_timestamp_base
                ? ((double)(cpu_now - backend->cpu_timestamp_base) * 1e-9)
                  / (double)(gpu_now - backend->gpu_timestamp_base)
                : 1e-9;
            const MTLCounterResultTimestamp *samples = (const MTLCounterResultTimestamp *)resolved.bytes;
            bool valid = true;
            double prepare = 0, product = 0, reconstruct = 0;
            for (size_t batch = 0; batch < batch_count; ++batch) {
                const MTLCounterResultTimestamp *base = samples + batch * 6u;
                for (size_t slot = 0; slot < 6u; ++slot) {
                    if (base[slot].timestamp == MTLCounterErrorValue) valid = false;
                }
                if (!valid) break;
                if (base[1].timestamp > base[0].timestamp)
                    prepare += (double)(base[1].timestamp - base[0].timestamp) * seconds_per_tick;
                if (base[3].timestamp > base[2].timestamp)
                    product += (double)(base[3].timestamp - base[2].timestamp) * seconds_per_tick;
                if (base[5].timestamp > base[4].timestamp)
                    reconstruct += (double)(base[5].timestamp - base[4].timestamp) * seconds_per_tick;
            }
            if (valid) {
                measurement->prepare_seconds += prepare;
                measurement->product_seconds += product;
                measurement->reconstruct_seconds += reconstruct;
                return;
            }
        }
    }
    measurement->product_seconds += command.GPUEndTime - command.GPUStartTime;
}

apple_fp64_options_t apple_fp64_default_options(void)
{
    return (apple_fp64_options_t){256};
}

apple_fp64_status_t apple_fp64_multiplier_create(const char *library_path,
                                                apple_fp64_multiplier_t **multiplier, apple_fp64_error_t *error)
{
    assert(library_path != NULL && multiplier != NULL);
    *multiplier = NULL;
    if (error != NULL) error->message = NULL;
    @autoreleasepool {
        NSString *path = [NSString stringWithUTF8String:library_path];
        if (path == nil)
            return fp64_fail(error, APPLE_FP64_INVALID_ARGUMENT, "MetalライブラリーのパスはUTF-8で指定してください。");
        AppleFP64Multiplier *backend = [AppleFP64Multiplier new];
        if (backend == nil) return APPLE_FP64_OUT_OF_MEMORY;
        backend->device = MTLCreateSystemDefaultDevice();
        if (backend->device == nil)
            return fp64_fail(error, APPLE_FP64_METAL_ERROR, "Metalのデバイスを取得できません。");
        backend->queue = [backend->device newCommandQueue];
        if (backend->queue == nil)
            return fp64_fail(error, APPLE_FP64_METAL_ERROR, "Metalの実行待ち行列を作成できません。");
        backend->event = [backend->device newSharedEvent];
        if ([backend->device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
            for (id<MTLCounterSet> set in backend->device.counterSets) {
                if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                    backend->timestamp_set = set;
                    [backend->device sampleTimestamps:&backend->cpu_timestamp_base
                                         gpuTimestamp:&backend->gpu_timestamp_base];
                    break;
                }
            }
        }
        backend->device_name = strdup(backend->device.name.UTF8String);
        if (backend->device_name == NULL) return APPLE_FP64_OUT_OF_MEMORY;
        NSError *detail = nil;
        id<MTLLibrary> library = [backend->device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&detail];
        if (library == nil)
            return fp64_fail(error, APPLE_FP64_METAL_ERROR,
                             [NSString stringWithFormat:@"Metalライブラリーを読み込めません: %@",
                                                        detail.localizedDescription].UTF8String);
        apple_fp64_status_t status = APPLE_FP64_SUCCESS;
        for (unsigned shifted = 0; shifted < 2; ++shifted) {
            backend->row_scales[shifted] = fp64_pipeline(backend, library,
                shifted ? @"find_shifted_row_scales" : @"find_row_scales", &status, error);
            if (backend->row_scales[shifted] == nil) return status;
            backend->column_scales[shifted] = fp64_pipeline(backend, library,
                shifted ? @"find_shifted_column_scales" : @"find_column_scales", &status, error);
            if (backend->column_scales[shifted] == nil) return status;
            backend->residues[shifted][0] = fp64_pipeline(backend, library,
                shifted ? @"make_shifted_residues_a" : @"make_residues_a", &status, error);
            if (backend->residues[shifted][0] == nil) return status;
            backend->residues[shifted][1] = fp64_pipeline(backend, library,
                shifted ? @"make_shifted_residues_b" : @"make_residues_b", &status, error);
            if (backend->residues[shifted][1] == nil) return status;
            backend->operands[shifted][0] = fp64_pipeline(backend, library,
                shifted ? @"strassen_shifted_operands_a" : @"strassen_operands_a", &status, error);
            if (backend->operands[shifted][0] == nil) return status;
            backend->operands[shifted][1] = fp64_pipeline(backend, library,
                shifted ? @"strassen_shifted_operands_b" : @"strassen_operands_b", &status, error);
            if (backend->operands[shifted][1] == nil) return status;
            backend->operands2[shifted][0] = fp64_pipeline(backend, library,
                shifted ? @"strassen2_shifted_operands_a" : @"strassen2_operands_a", &status, error);
            if (backend->operands2[shifted][0] == nil) return status;
            backend->operands2[shifted][1] = fp64_pipeline(backend, library,
                shifted ? @"strassen2_shifted_operands_b" : @"strassen2_operands_b", &status, error);
            if (backend->operands2[shifted][1] == nil) return status;
        }
        backend->inner_shifts = fp64_pipeline(backend, library, @"find_inner_shifts", &status, error);
        if (backend->inner_shifts == nil) return status;
        backend->analysis[0] = fp64_pipeline(backend, library, @"analyse_inputs", &status, error);
        if (backend->analysis[0] == nil) return status;
        backend->analysis[1] = fp64_pipeline(backend, library, @"analyse_shifted_inputs", &status, error);
        if (backend->analysis[1] == nil) return status;
        backend->floating[0] = fp64_pipeline(backend, library, @"floating_matmul_general", &status, error);
        if (backend->floating[0] == nil) return status;
        backend->floating[1] = fp64_pipeline(backend, library, @"floating_matmul_finite", &status, error);
        if (backend->floating[1] == nil) return status;
        backend->product[0] = fp64_pipeline(backend, library, @"residue_matmul_chunk", &status, error);
        if (backend->product[0] == nil) return status;
        backend->product[1] = fp64_pipeline(backend, library, @"residue_matmul_accumulate", &status, error);
        if (backend->product[1] == nil) return status;
        backend->combine2 = fp64_pipeline(backend, library, @"strassen2_combine", &status, error);
        if (backend->combine2 == nil) return status;
        for (size_t index = 0; index < FP64_RECONSTRUCTION_COUNT; ++index) {
            NSString *direct = [NSString stringWithUTF8String:FP64_RECONSTRUCTION_NAMES[index]];
            backend->reconstruct[0][index] = fp64_pipeline(backend, library, direct, &status, error);
            if (backend->reconstruct[0][index] == nil) return status;
            NSString *fused = [NSString stringWithUTF8String:FP64_STRASSEN_RECONSTRUCTION_NAMES[index]];
            backend->reconstruct[1][index] = fp64_pipeline(backend, library, fused, &status, error);
            if (backend->reconstruct[1][index] == nil) return status;
        }
        *multiplier = (__bridge_retained apple_fp64_multiplier_t *)backend;
        return APPLE_FP64_SUCCESS;
    }
}

void apple_fp64_multiplier_destroy(apple_fp64_multiplier_t *multiplier)
{
    @autoreleasepool {
        id owner = (__bridge_transfer id)multiplier;
        (void)owner;
    }
}

const char *apple_fp64_device_name(const apple_fp64_multiplier_t *multiplier)
{
    assert(multiplier != NULL);
    AppleFP64Multiplier *backend = (__bridge AppleFP64Multiplier *)multiplier;
    return backend->device_name;
}

apple_fp64_status_t apple_fp64_multiply(apple_fp64_multiplier_t *multiplier,
                                      const double *a, size_t a_count, const double *b, size_t b_count,
                                      uint32_t m, uint32_t n, uint32_t k, apple_fp64_options_t options,
                                      apple_fp64_result_t *result, apple_fp64_error_t *error)
{
    assert(multiplier != NULL && result != NULL);
    assert((a != NULL || a_count == 0) && (b != NULL || b_count == 0));
    *result = (apple_fp64_result_t){0};
    if (error != NULL) error->message = NULL;
    @autoreleasepool {
        double start = fp64_monotonic_seconds();
        if (m > INT_MAX || n > INT_MAX || k > INT_MAX)
            return fp64_fail(error, APPLE_FP64_INVALID_ARGUMENT,
                             "行列の次元はMetalの符号付き32ビット整数の範囲で指定してください。");
        if (a_count != (size_t)m * k || b_count != (size_t)k * n)
            return fp64_fail(error, APPLE_FP64_INVALID_ARGUMENT, "入力配列の長さが行列の寸法と一致しません。");
        if (options.batch_rows == 0)
            return fp64_fail(error, APPLE_FP64_INVALID_ARGUMENT,
                             "行のまとまりの大きさは正の値で指定してください。");
        size_t output_bytes;
        if (!fp64_checked_size(m, n, sizeof(double), &output_bytes))
            return fp64_fail(error, APPLE_FP64_INVALID_ARGUMENT, "行列のサイズがsize_tの範囲を超えます。");
        if (m == 0 || n == 0 || k == 0) {
            if (output_bytes != 0) {
                result->values = calloc(1, output_bytes);
                if (result->values == NULL) return APPLE_FP64_OUT_OF_MEMORY;
            }
            result->count = output_bytes / sizeof(double);
            result->measurement.total_seconds = fp64_monotonic_seconds() - start;
            return APPLE_FP64_SUCCESS;
        }
        AppleFP64Multiplier *backend = (__bridge AppleFP64Multiplier *)multiplier;
        apple_fp64_status_t status = APPLE_FP64_SUCCESS;
        apple_fp64_measurement_t measurement = {0};
        size_t bytes[FP64_WORKSPACE_COUNT] = {0};
        bytes[FP64_ANALYSIS] = sizeof(fp64_input_analysis_t);
        if (!fp64_checked_size(m, k, sizeof(double), &bytes[FP64_INPUT_A])
            || !fp64_checked_size(k, n, sizeof(double), &bytes[FP64_INPUT_B])
            || !fp64_checked_size(m > k ? m : k, 1, sizeof(fp64_scale_t), &bytes[FP64_SCALES_A])
            || !fp64_checked_size(n > k ? n : k, 1, sizeof(fp64_scale_t), &bytes[FP64_SCALES_B])
            || !fp64_checked_size(k, 1, sizeof(int), &bytes[FP64_INNER_SHIFTS]))
            return fp64_fail(error, APPLE_FP64_INVALID_ARGUMENT, "行列のサイズがsize_tの範囲を超えます。");

        size_t alignment = (size_t)getpagesize();
        if (output_bytes > (backend->device.maxBufferLength & ~(alignment - 1)))
            return fp64_fail(error, APPLE_FP64_METAL_ERROR, "出力がMetalデバイスのバッファー上限を超えます。");
        size_t buffer_bytes = (output_bytes + alignment - 1) & ~(alignment - 1);

        status = fp64_reserve_buffer(backend, FP64_ANALYSIS, bytes[FP64_ANALYSIS], &measurement, error);
        if (status != APPLE_FP64_SUCCESS) return status;
        for (fp64_workspace_t kind = FP64_SCALES_A; kind <= FP64_INNER_SHIFTS; ++kind) {
            status = fp64_reserve_buffer(backend, kind, bytes[kind], &measurement, error);
            if (status != APPLE_FP64_SUCCESS) return status;
        }

        double *values = NULL;
        // 失敗時に values や呼び出し側の入力領域を参照するゼロコピー Metal バッファーを、関数の終了前に内側の autoreleasepool で確実に破棄する。
        @autoreleasepool {
            id<MTLBuffer> input_a = nil, input_b = nil, output = nil;
            NSUInteger offset_a = 0, offset_b = 0;
            id<MTLCommandBuffer> analyse_command = nil, compute_command = nil;
            id<MTLCounterSampleBuffer> counters = nil;
            size_t batch_count = 0;
            bool modular = false;

            status = fp64_bind_input(backend, FP64_INPUT_A, a, bytes[FP64_INPUT_A],
                                     &input_a, &offset_a, &measurement, error);
            if (status != APPLE_FP64_SUCCESS) goto finish;
            status = fp64_bind_input(backend, FP64_INPUT_B, b, bytes[FP64_INPUT_B],
                                     &input_b, &offset_b, &measurement, error);
            if (status != APPLE_FP64_SUCCESS) goto finish;

            fp64_batch_parameters_t parameters = {m, n, k, 0, 1, 1, m, 0, 0};
            status = fp64_analyse_inputs(backend, input_a, offset_a, input_b, offset_b,
                                         parameters, &analyse_command, &measurement, error);
            if (status != APPLE_FP64_SUCCESS) goto finish;

            const fp64_input_analysis_t *analysis = backend->workspace[FP64_ANALYSIS].contents;
            status = fp64_prepare_plan(backend, k, analysis, &modular, error);
            if (status != APPLE_FP64_SUCCESS) goto finish;

            parameters.precision_a = analysis->precision_a;
            parameters.precision_b = analysis->precision_b;
            parameters.shifted = analysis->shifted;
            const fp64_crt_plan_t *plan = modular ? backend->workspace[FP64_PLAN].contents : NULL;
            measurement.modulus_count = modular ? plan->count : 0;

            uint32_t batch_rows = m < options.batch_rows ? m : options.batch_rows;
            uint32_t strassen = 0;
            if (modular) {
                bytes[FP64_PLAN] = sizeof(*plan);
                if (!fp64_select_strassen(m, n, k, plan->count, backend->device.maxBufferLength,
                                          &batch_rows, bytes, &strassen)) {
                    status = fp64_fail(error, APPLE_FP64_INVALID_ARGUMENT,
                                       "行列のサイズがsize_tの範囲を超えます。");
                    goto finish;
                }
            }
            uint32_t row_limit = m >> strassen;
            uint32_t row_step = batch_rows >> strassen;
            batch_count = modular ? (((size_t)row_limit + row_step - 1u) / row_step) : 0u;

            void *allocation = NULL;
            if (posix_memalign(&allocation, alignment, buffer_bytes) != 0) {
                status = APPLE_FP64_OUT_OF_MEMORY;
                goto finish;
            }
            values = allocation;
            output = [backend->device newBufferWithBytesNoCopy:values length:buffer_bytes
                                                       options:MTLResourceStorageModeShared deallocator:nil];
            if (output == nil) {
                status = fp64_fail(error, APPLE_FP64_METAL_ERROR, "Metalの出力バッファーを作成できません。");
                goto finish;
            }
            measurement.workspace_bytes += buffer_bytes;

            for (fp64_workspace_t kind = FP64_PLAN; kind < FP64_WORKSPACE_COUNT; ++kind) {
                if (bytes[kind] == 0 || (kind >= FP64_ANALYSIS && kind <= FP64_INNER_SHIFTS)) continue;
                status = fp64_reserve_buffer(backend, kind, bytes[kind], &measurement, error);
                if (status != APPLE_FP64_SUCCESS) goto finish;
            }

            if (modular) {
                counters = fp64_prepare_counters(backend, batch_count * 6u, &status, error);
                if (status != APPLE_FP64_SUCCESS) goto finish;
            }

            compute_command = fp64_command(backend, &status, error);
            if (compute_command == nil) goto finish;

            if (!modular) {
                id<MTLComputeCommandEncoder> encoder = fp64_stage_encoder(compute_command, MTLDispatchTypeSerial,
                                                                         nil, 0, &status, error);
                if (encoder == nil) goto finish;
                [encoder setComputePipelineState:backend->floating[analysis->nonfinite == 0]];
                [encoder setBuffer:input_a offset:offset_a atIndex:0];
                [encoder setBuffer:input_b offset:offset_b atIndex:1];
                [encoder setBuffer:output offset:0 atIndex:2];
                [encoder setBytes:&parameters length:sizeof(parameters) atIndex:3];
                [encoder dispatchThreadgroups:MTLSizeMake((n + 31u) / 32u, (m + 31u) / 32u, 1)
                       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [encoder endEncoding];
                [compute_command commit];
                goto finish;
            }

            parameters.strassen = strassen;
            size_t batch_index = 0;
            for (uint32_t row = 0; row < row_limit; ++batch_index) {
                NSUInteger sample_base = (NSUInteger)(batch_index * 6u);
                parameters.row_begin = row;
                uint32_t rows = row_step < row_limit - row ? row_step : row_limit - row;
                parameters.rows = rows << strassen;

                // 初回のまとまりでは行列B全体と行列Aの最初のまとまりの出力先が互いに独立しているため、単一の並行エンコーダーで重ねて変換する。
                MTLDispatchType prepare_dispatch = row == 0 ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
                id<MTLComputeCommandEncoder> prepare_encoder = fp64_stage_encoder(
                    compute_command, prepare_dispatch, counters, sample_base, &status, error);
                if (prepare_encoder == nil) goto finish;
                if (row == 0)
                    fp64_encode_prepare_dispatch(backend, prepare_encoder, input_b, offset_b, parameters, 1);
                fp64_encode_prepare_dispatch(backend, prepare_encoder, input_a, offset_a, parameters, 0);
                [prepare_encoder endEncoding];

                status = fp64_encode_product(backend, compute_command, counters, sample_base + 2u,
                                             parameters, plan->count, error);
                if (status != APPLE_FP64_SUCCESS) goto finish;

                status = fp64_encode_reconstruct(backend, compute_command, counters, sample_base + 4u,
                                                 parameters, plan->limbs, output, error);
                if (status != APPLE_FP64_SUCCESS) goto finish;
                row += rows;
            }
            [compute_command commit];

        finish:
            if (compute_command != nil && compute_command.status >= MTLCommandBufferStatusCommitted) {
                double wait_start = fp64_monotonic_seconds();
                [compute_command waitUntilCompleted];
                measurement.wait_seconds += fp64_monotonic_seconds() - wait_start;
            }
            if (analyse_command != nil)
                [analyse_command waitUntilCompleted];
            if (status == APPLE_FP64_SUCCESS) {
                if (analyse_command.status != MTLCommandBufferStatusCompleted) {
                    status = fp64_fail(error, APPLE_FP64_METAL_ERROR,
                                       [NSString stringWithFormat:@"Metalの入力解析に失敗しました: %@",
                                                                  analyse_command.error.localizedDescription].UTF8String);
                } else if (compute_command.status != MTLCommandBufferStatusCompleted) {
                    status = fp64_fail(error, APPLE_FP64_METAL_ERROR,
                                       [NSString stringWithFormat:@"Metalの実行に失敗しました: %@",
                                                                  compute_command.error.localizedDescription].UTF8String);
                } else {
                    measurement.prepare_seconds += analyse_command.GPUEndTime - analyse_command.GPUStartTime;
                    if (!modular)
                        measurement.product_seconds += compute_command.GPUEndTime - compute_command.GPUStartTime;
                    else
                        fp64_accumulate_stage_times(backend, compute_command, counters, batch_count, &measurement);
                    result->values = values;
                    result->count = output_bytes / sizeof(double);
                    measurement.total_seconds = fp64_monotonic_seconds() - start;
                    result->measurement = measurement;
                }
            }
        }
        if (status != APPLE_FP64_SUCCESS) free(values);
        return status;
    }
}

void apple_fp64_result_destroy(apple_fp64_result_t *result)
{
    assert(result != NULL);
    free(result->values);
    *result = (apple_fp64_result_t){0};
}

void apple_fp64_error_destroy(apple_fp64_error_t *error)
{
    assert(error != NULL);
    free(error->message);
    error->message = NULL;
}
