// Native RPLU for rank-two Cauchy-like matrices.
//
// Rakau supplies the certified row-norm upper bounds.  Rejection sampling,
// exact pivot-row evaluation, column sampling, and the generator update all
// remain in native C++ and use the same timing boundary as native RGP.

#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

extern "C" {
void *rakau_gb_ub_plan_create_2d_r2(
    const double *, const double *, std::size_t,
    const double *, const double *, std::size_t,
    double, std::size_t, int *);
int rakau_gb_ub_plan_compute_2d_r2(
    void *, const double *, const double *,
    const double *, const double *, double *);
void rakau_gb_ub_plan_destroy(void *);
}

namespace {

constexpr std::size_t block_size = 4096;
constexpr std::size_t parallel_threshold = 4096;

inline void enable_flush_to_zero() {
#if defined(__aarch64__)
    std::uint64_t fpcr;
    asm volatile("mrs %0, fpcr" : "=r"(fpcr));
    fpcr |= std::uint64_t{1} << 24;
    asm volatile("msr fpcr, %0" : : "r"(fpcr));
#elif defined(__x86_64__)
    unsigned int mxcsr;
    asm volatile("stmxcsr %0" : "=m"(mxcsr));
    mxcsr |= (1u << 15) | (1u << 6);
    asm volatile("ldmxcsr %0" : : "m"(mxcsr));
#endif
}

template <typename Function>
inline void for_blocks(std::size_t count, bool parallel, Function &&function) {
    if (!parallel || count == 1) {
        enable_flush_to_zero();
        for (std::size_t block = 0; block < count; ++block) {
            function(block);
        }
        return;
    }
    tbb::parallel_for(
        tbb::blocked_range<std::size_t>(0, count, 1),
        [&](const auto &range) {
            enable_flush_to_zero();
            for (std::size_t block = range.begin(); block != range.end(); ++block) {
                function(block);
            }
        },
        tbb::static_partitioner());
}

inline std::size_t begin_of(std::size_t block) {
    return block * block_size;
}

inline std::size_t end_of(std::size_t block, std::size_t n) {
    return std::min(begin_of(block + 1), n);
}

inline std::size_t sample_weighted(
    const std::vector<double> &weights,
    const std::vector<double> &block_sums,
    std::mt19937_64 &rng) {
    double total = 0.0;
    for (double value : block_sums) {
        total += value;
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        return weights.size();
    }
    const double draw = std::generate_canonical<double, 53>(rng) * total;
    double accumulated = 0.0;
    std::size_t selected_block = block_sums.size() - 1;
    for (std::size_t block = 0; block < block_sums.size(); ++block) {
        if (draw < accumulated + block_sums[block]) {
            selected_block = block;
            break;
        }
        accumulated += block_sums[block];
    }
    const std::size_t begin = begin_of(selected_block);
    const std::size_t end = end_of(selected_block, weights.size());
    std::size_t last_positive = begin;
    for (std::size_t index = begin; index < end; ++index) {
        if (weights[index] > 0.0) {
            last_positive = index;
        }
        accumulated += weights[index];
        if (draw < accumulated) {
            return index;
        }
    }
    return last_positive;
}

struct PlanOwner {
    void *pointer = nullptr;
    ~PlanOwner() {
        if (pointer) {
            rakau_gb_ub_plan_destroy(pointer);
        }
    }
};

} // namespace

extern "C" int loewner_rplu_native(
    const double *c_interleaved,
    const double *q_interleaved,
    const double *g_interleaved,
    const double *b_interleaved,
    std::size_t n,
    int rank,
    std::uint64_t seed,
    int thread_count,
    double bound_factor,
    std::size_t max_leaf,
    std::int32_t *row_pivots,
    std::int32_t *column_pivots,
    std::uint64_t *candidate_count) {
    if (!c_interleaved || !q_interleaved || !g_interleaved || !b_interleaved ||
        !row_pivots || !column_pivots || n == 0 || rank < 0 ||
        !(bound_factor >= 1.0)) {
        return -1;
    }

    const std::size_t blocks = (n + block_size - 1) / block_size;
    const bool parallel = n >= parallel_threshold && thread_count != 1;
    tbb::global_control control(
        tbb::global_control::max_allowed_parallelism,
        thread_count > 0 ? static_cast<std::size_t>(thread_count)
                         : tbb::global_control::active_value(
                               tbb::global_control::max_allowed_parallelism));

    std::vector<double> cr(n), ci(n), qr(n), qi(n);
    std::vector<double> gr(2 * n), gi(2 * n), br(2 * n), bi(2 * n);
    bool real_data = true;
    for (std::size_t index = 0; index < n; ++index) {
        cr[index] = c_interleaved[2 * index];
        ci[index] = c_interleaved[2 * index + 1];
        qr[index] = q_interleaved[2 * index];
        qi[index] = q_interleaved[2 * index + 1];
        const std::size_t offset = 4 * index;
        gr[2 * index] = g_interleaved[offset];
        gi[2 * index] = g_interleaved[offset + 1];
        gr[2 * index + 1] = g_interleaved[offset + 2];
        gi[2 * index + 1] = g_interleaved[offset + 3];
        br[2 * index] = b_interleaved[offset];
        bi[2 * index] = b_interleaved[offset + 1];
        br[2 * index + 1] = b_interleaved[offset + 2];
        bi[2 * index + 1] = b_interleaved[offset + 3];
        real_data = real_data && ci[index] == 0.0 && qi[index] == 0.0 &&
                    gi[2 * index] == 0.0 && gi[2 * index + 1] == 0.0 &&
                    bi[2 * index] == 0.0 && bi[2 * index + 1] == 0.0;
    }

    int plan_error = 0;
    PlanOwner plan;
    plan.pointer = rakau_gb_ub_plan_create_2d_r2(
        cr.data(), ci.data(), n, qr.data(), qi.data(), n,
        bound_factor, max_leaf, &plan_error);
    if (!plan.pointer) {
        return -10 - plan_error;
    }

    std::vector<double> upper_bounds(n), row_re(n), row_im(n), column_weights(n);
    std::vector<double> row_block_sums(blocks), column_block_sums(blocks);
    std::vector<std::uint8_t> chosen_rows(n, 0), chosen_columns(n, 0);
    std::mt19937_64 rng(seed);
    std::uint64_t candidates = 0;
    int completed = 0;

    for (; completed < rank; ++completed) {
        if (rakau_gb_ub_plan_compute_2d_r2(
                plan.pointer, gr.data(), gi.data(), br.data(), bi.data(),
                upper_bounds.data()) != 0) {
            break;
        }
        for_blocks(blocks, parallel, [&](std::size_t block) {
            double sum = 0.0;
            const std::size_t begin = begin_of(block);
            const std::size_t end = end_of(block, n);
            for (std::size_t index = begin; index < end; ++index) {
                double value = chosen_rows[index] ? 0.0 : upper_bounds[index];
                value = value > 0.0 ? value : 0.0;
                upper_bounds[index] = value;
                sum += value;
            }
            row_block_sums[block] = sum;
        });

        std::size_t pivot_row = n;
        bool accepted = false;
        for (std::size_t attempt = 0; attempt < 10000 && !accepted; ++attempt) {
            pivot_row = sample_weighted(upper_bounds, row_block_sums, rng);
            if (pivot_row == n) {
                break;
            }
            ++candidates;
            const double gp0r = gr[2 * pivot_row];
            const double gp0i = gi[2 * pivot_row];
            const double gp1r = gr[2 * pivot_row + 1];
            const double gp1i = gi[2 * pivot_row + 1];
            for_blocks(blocks, parallel, [&](std::size_t block) {
                double sum = 0.0;
                const std::size_t begin = begin_of(block);
                const std::size_t end = end_of(block, n);
#pragma clang loop vectorize(enable) interleave(enable)
                for (std::size_t j = begin; j < end; ++j) {
                    double rr;
                    double ri;
                    if (real_data) {
                        rr = (gp0r * br[2 * j] + gp1r * br[2 * j + 1]) /
                             (cr[pivot_row] - qr[j]);
                        ri = 0.0;
                    } else {
                        const double b0r = br[2 * j];
                        const double b0i = bi[2 * j];
                        const double b1r = br[2 * j + 1];
                        const double b1i = bi[2 * j + 1];
                        const double nr =
                            gp0r * b0r - gp0i * b0i +
                            gp1r * b1r - gp1i * b1i;
                        const double ni =
                            gp0r * b0i + gp0i * b0r +
                            gp1r * b1i + gp1i * b1r;
                        const double dr = cr[pivot_row] - qr[j];
                        const double di = ci[pivot_row] - qi[j];
                        const double inverse_norm = 1.0 / (dr * dr + di * di);
                        rr = (nr * dr + ni * di) * inverse_norm;
                        ri = (ni * dr - nr * di) * inverse_norm;
                    }
                    row_re[j] = rr;
                    row_im[j] = ri;
                    double weight = rr * rr + ri * ri;
                    weight = chosen_columns[j] ? 0.0 : weight;
                    column_weights[j] = weight;
                    sum += weight;
                }
                column_block_sums[block] = sum;
            });
            double exact_norm = 0.0;
            for (double value : column_block_sums) {
                exact_norm += value;
            }
            accepted = std::generate_canonical<double, 53>(rng) *
                           upper_bounds[pivot_row] <=
                       exact_norm;
        }
        if (!accepted || pivot_row == n) {
            break;
        }

        const std::size_t pivot_column =
            sample_weighted(column_weights, column_block_sums, rng);
        if (pivot_column == n) {
            break;
        }
        row_pivots[completed] = static_cast<std::int32_t>(pivot_row);
        column_pivots[completed] = static_cast<std::int32_t>(pivot_column);
        chosen_rows[pivot_row] = 1;
        chosen_columns[pivot_column] = 1;

        const double gp0r = gr[2 * pivot_row];
        const double gp0i = gi[2 * pivot_row];
        const double gp1r = gr[2 * pivot_row + 1];
        const double gp1i = gi[2 * pivot_row + 1];
        const double bp0r = br[2 * pivot_column];
        const double bp0i = bi[2 * pivot_column];
        const double bp1r = br[2 * pivot_column + 1];
        const double bp1i = bi[2 * pivot_column + 1];
        const double pivot_re = row_re[pivot_column];
        const double pivot_im = row_im[pivot_column];
        const double pivot_norm = pivot_re * pivot_re + pivot_im * pivot_im;
        if (!(pivot_norm > 0.0) || !std::isfinite(pivot_norm)) {
            break;
        }
        const double inverse_pivot_norm = 1.0 / pivot_norm;

        for_blocks(blocks, parallel, [&](std::size_t block) {
            const std::size_t begin = begin_of(block);
            const std::size_t end = end_of(block, n);
#pragma clang loop vectorize(enable) interleave(enable)
            for (std::size_t index = begin; index < end; ++index) {
                if (real_data) {
                    const double g0 = gr[2 * index];
                    const double g1 = gr[2 * index + 1];
                    const double column =
                        (g0 * bp0r + g1 * bp1r) /
                        (cr[index] - qr[pivot_column]);
                    const double tg = column / pivot_re;
                    gr[2 * index] = g0 - tg * gp0r;
                    gr[2 * index + 1] = g1 - tg * gp1r;
                    const double tb = row_re[index] / pivot_re;
                    br[2 * index] -= tb * bp0r;
                    br[2 * index + 1] -= tb * bp1r;
                } else {
                    const double g0r = gr[2 * index];
                    const double g0i = gi[2 * index];
                    const double g1r = gr[2 * index + 1];
                    const double g1i = gi[2 * index + 1];
                    const double nr =
                        g0r * bp0r - g0i * bp0i +
                        g1r * bp1r - g1i * bp1i;
                    const double ni =
                        g0r * bp0i + g0i * bp0r +
                        g1r * bp1i + g1i * bp1r;
                    const double dr = cr[index] - qr[pivot_column];
                    const double di = ci[index] - qi[pivot_column];
                    const double inverse_denominator = 1.0 / (dr * dr + di * di);
                    const double column_re = (nr * dr + ni * di) * inverse_denominator;
                    const double column_im = (ni * dr - nr * di) * inverse_denominator;
                    const double tg_re =
                        (column_re * pivot_re + column_im * pivot_im) *
                        inverse_pivot_norm;
                    const double tg_im =
                        (column_im * pivot_re - column_re * pivot_im) *
                        inverse_pivot_norm;
                    gr[2 * index] =
                        g0r - (tg_re * gp0r - tg_im * gp0i);
                    gi[2 * index] =
                        g0i - (tg_re * gp0i + tg_im * gp0r);
                    gr[2 * index + 1] =
                        g1r - (tg_re * gp1r - tg_im * gp1i);
                    gi[2 * index + 1] =
                        g1i - (tg_re * gp1i + tg_im * gp1r);

                    const double rowr = row_re[index];
                    const double rowi = row_im[index];
                    const double tb_re =
                        (rowr * pivot_re + rowi * pivot_im) * inverse_pivot_norm;
                    const double tb_im =
                        (rowi * pivot_re - rowr * pivot_im) * inverse_pivot_norm;
                    const double b0r = br[2 * index];
                    const double b0i = bi[2 * index];
                    const double b1r = br[2 * index + 1];
                    const double b1i = bi[2 * index + 1];
                    br[2 * index] = b0r - (tb_re * bp0r - tb_im * bp0i);
                    bi[2 * index] = b0i - (tb_re * bp0i + tb_im * bp0r);
                    br[2 * index + 1] = b1r - (tb_re * bp1r - tb_im * bp1i);
                    bi[2 * index + 1] = b1i - (tb_re * bp1i + tb_im * bp1r);
                }
            }
        });

        gr[2 * pivot_row] = gr[2 * pivot_row + 1] = 0.0;
        gi[2 * pivot_row] = gi[2 * pivot_row + 1] = 0.0;
        br[2 * pivot_column] = br[2 * pivot_column + 1] = 0.0;
        bi[2 * pivot_column] = bi[2 * pivot_column + 1] = 0.0;
    }

    if (candidate_count) {
        *candidate_count = candidates;
    }
    return completed;
}
