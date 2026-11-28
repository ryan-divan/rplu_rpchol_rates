// Native random-generator pivoting for rank-two Cauchy-like matrices.
//
// The hot loops use a structure-of-arrays layout and explicit complex
// arithmetic.  Large problems are split into fixed contiguous blocks, as in
// the Rakau/Barnes--Hut kernels, and scheduled with TBB.  Block sums also make
// weighted sampling cheap: only the selected block is scanned serially.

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

namespace {

constexpr std::size_t block_size = 4096;
constexpr std::size_t parallel_threshold = 4096;

struct ComplexSoA {
    std::vector<double> re;
    std::vector<double> im;

    explicit ComplexSoA(std::size_t n) : re(n), im(n) {}
};

struct Generators {
    ComplexSoA g0, g1, b0, b1;

    explicit Generators(std::size_t n) : g0(n), g1(n), b0(n), b1(n) {}
};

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

inline double refined_reciprocal(double value) {
    double inverse = static_cast<double>(1.0f / static_cast<float>(value));
    inverse *= 2.0 - value * inverse;
    inverse *= 2.0 - value * inverse;
    return inverse;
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

inline std::size_t block_begin(std::size_t block) {
    return block * block_size;
}

inline std::size_t block_end(std::size_t block, std::size_t n) {
    return std::min(block_begin(block + 1), n);
}

struct BlockSample {
    std::size_t block;
    double target;
};

inline BlockSample sample_block(
    const std::vector<double> &block_sums,
    std::mt19937_64 &rng) {
    double total = 0.0;
    for (double value : block_sums) {
        total += value;
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        return {block_sums.size(), 0.0};
    }
    double target = std::generate_canonical<double, 53>(rng) * total;
    for (std::size_t block = 0; block < block_sums.size(); ++block) {
        if (target < block_sums[block]) {
            return {block, target};
        }
        target -= block_sums[block];
    }
    return {block_sums.size() - 1, block_sums.back()};
}

inline void load_complex_vector(const double *input, ComplexSoA &output) {
    const std::size_t n = output.re.size();
    for (std::size_t i = 0; i < n; ++i) {
        output.re[i] = input[2 * i];
        output.im[i] = input[2 * i + 1];
    }
}

inline void load_generators(const double *g, const double *b, Generators &work) {
    const std::size_t n = work.g0.re.size();
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t offset = 4 * i;
        work.g0.re[i] = g[offset];
        work.g0.im[i] = g[offset + 1];
        work.g1.re[i] = g[offset + 2];
        work.g1.im[i] = g[offset + 3];
        work.b0.re[i] = b[offset];
        work.b0.im[i] = b[offset + 1];
        work.b1.re[i] = b[offset + 2];
        work.b1.im[i] = b[offset + 3];
    }
}

struct GramPartial {
    double m00 = 0.0;
    double m11 = 0.0;
    double m01_re = 0.0;
    double m01_im = 0.0;
};

struct RealGenerators {
    std::vector<double> g0, g1, b0, b1;

    explicit RealGenerators(std::size_t n)
        : g0(n), g1(n), b0(n), b1(n) {}
};

int real_rgp(
    const double *c_interleaved,
    const double *q_interleaved,
    const double *g_interleaved,
    const double *b_interleaved,
    std::size_t n,
    int rank,
    std::uint64_t seed,
    int thread_count,
    bool exact_conditional,
    std::int32_t *row_pivots,
    std::int32_t *column_pivots) {
    const std::size_t blocks = (n + block_size - 1) / block_size;
    const bool parallel = n >= parallel_threshold && thread_count != 1;
    tbb::global_control control(
        tbb::global_control::max_allowed_parallelism,
        thread_count > 0 ? static_cast<std::size_t>(thread_count)
                         : tbb::global_control::active_value(
                               tbb::global_control::max_allowed_parallelism));

    std::vector<double> c(n), q(n), numerator(n);
    RealGenerators work(n);
    for (std::size_t i = 0; i < n; ++i) {
        c[i] = c_interleaved[2 * i];
        q[i] = q_interleaved[2 * i];
        const std::size_t offset = 4 * i;
        work.g0[i] = g_interleaved[offset];
        work.g1[i] = g_interleaved[offset + 2];
        work.b0[i] = b_interleaved[offset];
        work.b1[i] = b_interleaved[offset + 2];
    }

    std::vector<double> row_block_sums(blocks), column_block_sums(blocks);
    std::vector<GramPartial> gram_partials(blocks);
    std::mt19937_64 rng(seed);

    for_blocks(blocks, parallel, [&](std::size_t block) {
        GramPartial partial;
        const std::size_t begin = block_begin(block);
        const std::size_t end = block_end(block, n);
        for (std::size_t j = begin; j < end; ++j) {
            const double b0 = work.b0[j];
            const double b1 = work.b1[j];
            partial.m00 += b0 * b0;
            partial.m11 += b1 * b1;
            partial.m01_re += b0 * b1;
        }
        gram_partials[block] = partial;
    });
    GramPartial gram;
    for (const auto &partial : gram_partials) {
        gram.m00 += partial.m00;
        gram.m11 += partial.m11;
        gram.m01_re += partial.m01_re;
    }

    int completed = 0;
    for (; completed < rank; ++completed) {
        for_blocks(blocks, parallel, [&](std::size_t block) {
            double sum = 0.0;
            const std::size_t begin = block_begin(block);
            const std::size_t end = block_end(block, n);
            for (std::size_t i = begin; i < end; ++i) {
                const double g0 = work.g0[i];
                const double g1 = work.g1[i];
                double weight =
                    gram.m00 * g0 * g0 + gram.m11 * g1 * g1 +
                    2.0 * gram.m01_re * g0 * g1;
                weight = weight > 0.0 ? weight : 0.0;
                sum += weight;
            }
            row_block_sums[block] = sum;
        });
        const BlockSample row_sample = sample_block(row_block_sums, rng);
        std::size_t pivot_row = n;
        if (row_sample.block != blocks) {
            double accumulated = 0.0;
            const std::size_t begin = block_begin(row_sample.block);
            const std::size_t end = block_end(row_sample.block, n);
            for (std::size_t i = begin; i < end; ++i) {
                const double g0 = work.g0[i];
                const double g1 = work.g1[i];
                double weight =
                    gram.m00 * g0 * g0 + gram.m11 * g1 * g1 +
                    2.0 * gram.m01_re * g0 * g1;
                weight = weight > 0.0 ? weight : 0.0;
                accumulated += weight;
                if (row_sample.target < accumulated) {
                    pivot_row = i;
                    break;
                }
            }
        }
        if (pivot_row == n) {
            break;
        }

        const double gp0 = work.g0[pivot_row];
        const double gp1 = work.g1[pivot_row];
        for_blocks(blocks, parallel, [&](std::size_t block) {
            double sum = 0.0;
            const std::size_t begin = block_begin(block);
            const std::size_t end = block_end(block, n);
            for (std::size_t j = begin; j < end; ++j) {
                const double value = gp0 * work.b0[j] + gp1 * work.b1[j];
                numerator[j] = value;
                double weight = value * value;
                if (exact_conditional) {
                    const double denominator = c[pivot_row] - q[j];
                    weight /= denominator * denominator;
                }
                sum += weight;
            }
            column_block_sums[block] = sum;
        });
        const BlockSample column_sample = sample_block(column_block_sums, rng);
        std::size_t pivot_column = n;
        if (column_sample.block != blocks) {
            double accumulated = 0.0;
            const std::size_t begin = block_begin(column_sample.block);
            const std::size_t end = block_end(column_sample.block, n);
            for (std::size_t j = begin; j < end; ++j) {
                double weight = numerator[j] * numerator[j];
                if (exact_conditional) {
                    const double denominator = c[pivot_row] - q[j];
                    weight /= denominator * denominator;
                }
                accumulated += weight;
                if (column_sample.target < accumulated) {
                    pivot_column = j;
                    break;
                }
            }
        }
        if (pivot_column == n) {
            break;
        }
        row_pivots[completed] = static_cast<std::int32_t>(pivot_row);
        column_pivots[completed] = static_cast<std::int32_t>(pivot_column);

        const double bp0 = work.b0[pivot_column];
        const double bp1 = work.b1[pivot_column];
        const double pivot = numerator[pivot_column] /
                             (c[pivot_row] - q[pivot_column]);
        if (pivot == 0.0 || !std::isfinite(pivot)) {
            break;
        }
        const double inverse_pivot = 1.0 / pivot;

        for_blocks(blocks, parallel, [&](std::size_t block) {
            GramPartial next_gram;
            const std::size_t begin = block_begin(block);
            const std::size_t end = block_end(block, n);
#pragma clang loop vectorize(enable) interleave(enable)
            for (std::size_t index = begin; index < end; ++index) {
                const double g0 = work.g0[index];
                const double g1 = work.g1[index];
                const double column =
                    (g0 * bp0 + g1 * bp1) /
                    (c[index] - q[pivot_column]);
                const double tg = column * inverse_pivot;
                double next_g0 = g0 - tg * gp0;
                double next_g1 = g1 - tg * gp1;
                if (index == pivot_row) {
                    next_g0 = next_g1 = 0.0;
                }
                work.g0[index] = next_g0;
                work.g1[index] = next_g1;

                const double row = numerator[index] /
                                   (c[pivot_row] - q[index]);
                const double tb = row * inverse_pivot;
                double next_b0 = work.b0[index] - tb * bp0;
                double next_b1 = work.b1[index] - tb * bp1;
                if (index == pivot_column) {
                    next_b0 = next_b1 = 0.0;
                }
                work.b0[index] = next_b0;
                work.b1[index] = next_b1;
                next_gram.m00 += next_b0 * next_b0;
                next_gram.m11 += next_b1 * next_b1;
                next_gram.m01_re += next_b0 * next_b1;
            }
            gram_partials[block] = next_gram;
        });
        gram = {};
        for (const auto &partial : gram_partials) {
            gram.m00 += partial.m00;
            gram.m11 += partial.m11;
            gram.m01_re += partial.m01_re;
        }
    }
    return completed;
}

} // namespace

static int loewner_rgp_native_impl(
    const double *c_interleaved,
    const double *q_interleaved,
    const double *g_interleaved,
    const double *b_interleaved,
    std::size_t n,
    int rank,
    std::uint64_t seed,
    int thread_count,
    bool exact_conditional,
    std::int32_t *row_pivots,
    std::int32_t *column_pivots) {
    if (!c_interleaved || !q_interleaved || !g_interleaved || !b_interleaved ||
        !row_pivots || !column_pivots || n == 0 || rank < 0) {
        return -1;
    }

    bool real_data = true;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t generator_offset = 4 * i;
        if (c_interleaved[2 * i + 1] != 0.0 ||
            q_interleaved[2 * i + 1] != 0.0 ||
            g_interleaved[generator_offset + 1] != 0.0 ||
            g_interleaved[generator_offset + 3] != 0.0 ||
            b_interleaved[generator_offset + 1] != 0.0 ||
            b_interleaved[generator_offset + 3] != 0.0) {
            real_data = false;
            break;
        }
    }
    if (real_data) {
        return real_rgp(
            c_interleaved, q_interleaved, g_interleaved, b_interleaved,
            n, rank, seed, thread_count, exact_conditional,
            row_pivots, column_pivots);
    }

    const std::size_t blocks = (n + block_size - 1) / block_size;
    const bool parallel = n >= parallel_threshold && thread_count != 1;
    tbb::global_control control(
        tbb::global_control::max_allowed_parallelism,
        thread_count > 0 ? static_cast<std::size_t>(thread_count)
                         : tbb::global_control::active_value(
                               tbb::global_control::max_allowed_parallelism));

    ComplexSoA c(n), q(n), numerator(n);
    Generators work(n);
    load_complex_vector(c_interleaved, c);
    load_complex_vector(q_interleaved, q);
    load_generators(g_interleaved, b_interleaved, work);

    std::vector<double> row_block_sums(blocks), column_block_sums(blocks);
    std::vector<GramPartial> gram_partials(blocks);
    std::mt19937_64 rng(seed);

    for_blocks(blocks, parallel, [&](std::size_t block) {
        GramPartial partial;
        const std::size_t begin = block_begin(block);
        const std::size_t end = block_end(block, n);
        for (std::size_t j = begin; j < end; ++j) {
            const double b0r = work.b0.re[j];
            const double b0i = work.b0.im[j];
            const double b1r = work.b1.re[j];
            const double b1i = work.b1.im[j];
            partial.m00 += b0r * b0r + b0i * b0i;
            partial.m11 += b1r * b1r + b1i * b1i;
            partial.m01_re += b0r * b1r + b0i * b1i;
            partial.m01_im += b0i * b1r - b0r * b1i;
        }
        gram_partials[block] = partial;
    });
    GramPartial gram;
    for (const auto &partial : gram_partials) {
        gram.m00 += partial.m00;
        gram.m11 += partial.m11;
        gram.m01_re += partial.m01_re;
        gram.m01_im += partial.m01_im;
    }

    int completed = 0;
    for (; completed < rank; ++completed) {
        for_blocks(blocks, parallel, [&](std::size_t block) {
            double sum = 0.0;
            const std::size_t begin = block_begin(block);
            const std::size_t end = block_end(block, n);
            for (std::size_t i = begin; i < end; ++i) {
                const double g0r = work.g0.re[i];
                const double g0i = work.g0.im[i];
                const double g1r = work.g1.re[i];
                const double g1i = work.g1.im[i];
                const double product_re =
                    g0r * gram.m01_re - g0i * gram.m01_im;
                const double product_im =
                    g0r * gram.m01_im + g0i * gram.m01_re;
                double weight =
                    gram.m00 * (g0r * g0r + g0i * g0i) +
                    gram.m11 * (g1r * g1r + g1i * g1i) +
                    2.0 * (product_re * g1r + product_im * g1i);
                weight = weight > 0.0 ? weight : 0.0;
                sum += weight;
            }
            row_block_sums[block] = sum;
        });

        const BlockSample row_sample = sample_block(row_block_sums, rng);
        std::size_t pivot_row = n;
        if (row_sample.block != blocks) {
            double accumulated = 0.0;
            const std::size_t begin = block_begin(row_sample.block);
            const std::size_t end = block_end(row_sample.block, n);
            for (std::size_t i = begin; i < end; ++i) {
                const double g0r = work.g0.re[i];
                const double g0i = work.g0.im[i];
                const double g1r = work.g1.re[i];
                const double g1i = work.g1.im[i];
                const double product_re =
                    g0r * gram.m01_re - g0i * gram.m01_im;
                const double product_im =
                    g0r * gram.m01_im + g0i * gram.m01_re;
                double weight =
                    gram.m00 * (g0r * g0r + g0i * g0i) +
                    gram.m11 * (g1r * g1r + g1i * g1i) +
                    2.0 * (product_re * g1r + product_im * g1i);
                weight = weight > 0.0 ? weight : 0.0;
                accumulated += weight;
                if (row_sample.target < accumulated) {
                    pivot_row = i;
                    break;
                }
            }
        }
        if (pivot_row == n) {
            break;
        }

        const double gp0r = work.g0.re[pivot_row];
        const double gp0i = work.g0.im[pivot_row];
        const double gp1r = work.g1.re[pivot_row];
        const double gp1i = work.g1.im[pivot_row];
        for_blocks(blocks, parallel, [&](std::size_t block) {
            double sum = 0.0;
            const std::size_t begin = block_begin(block);
            const std::size_t end = block_end(block, n);
            for (std::size_t j = begin; j < end; ++j) {
                const double b0r = work.b0.re[j];
                const double b0i = work.b0.im[j];
                const double b1r = work.b1.re[j];
                const double b1i = work.b1.im[j];
                const double n0r = gp0r * b0r - gp0i * b0i;
                const double n0i = gp0r * b0i + gp0i * b0r;
                const double n1r = gp1r * b1r - gp1i * b1i;
                const double n1i = gp1r * b1i + gp1i * b1r;
                const double nr = n0r + n1r;
                const double ni = n0i + n1i;
                numerator.re[j] = nr;
                numerator.im[j] = ni;
                double weight = nr * nr + ni * ni;
                if (exact_conditional) {
                    const double dr = c.re[pivot_row] - q.re[j];
                    const double di = c.im[pivot_row] - q.im[j];
                    weight /= dr * dr + di * di;
                }
                sum += weight;
            }
            column_block_sums[block] = sum;
        });

        const BlockSample column_sample = sample_block(column_block_sums, rng);
        std::size_t pivot_column = n;
        if (column_sample.block != blocks) {
            double accumulated = 0.0;
            const std::size_t begin = block_begin(column_sample.block);
            const std::size_t end = block_end(column_sample.block, n);
            for (std::size_t j = begin; j < end; ++j) {
                const double nr = numerator.re[j];
                const double ni = numerator.im[j];
                double weight = nr * nr + ni * ni;
                if (exact_conditional) {
                    const double dr = c.re[pivot_row] - q.re[j];
                    const double di = c.im[pivot_row] - q.im[j];
                    weight /= dr * dr + di * di;
                }
                accumulated += weight;
                if (column_sample.target < accumulated) {
                    pivot_column = j;
                    break;
                }
            }
        }
        if (pivot_column == n) {
            break;
        }
        row_pivots[completed] = static_cast<std::int32_t>(pivot_row);
        column_pivots[completed] = static_cast<std::int32_t>(pivot_column);

        const double bp0r = work.b0.re[pivot_column];
        const double bp0i = work.b0.im[pivot_column];
        const double bp1r = work.b1.re[pivot_column];
        const double bp1i = work.b1.im[pivot_column];

        const double pivot_denominator_re =
            c.re[pivot_row] - q.re[pivot_column];
        const double pivot_denominator_im =
            c.im[pivot_row] - q.im[pivot_column];
        const double pivot_denominator_norm =
            pivot_denominator_re * pivot_denominator_re +
            pivot_denominator_im * pivot_denominator_im;
        const double pivot_re =
            (numerator.re[pivot_column] * pivot_denominator_re +
             numerator.im[pivot_column] * pivot_denominator_im) /
            pivot_denominator_norm;
        const double pivot_im =
            (numerator.im[pivot_column] * pivot_denominator_re -
             numerator.re[pivot_column] * pivot_denominator_im) /
            pivot_denominator_norm;
        const double pivot_norm = pivot_re * pivot_re + pivot_im * pivot_im;
        if (!(pivot_norm > 0.0) || !std::isfinite(pivot_norm)) {
            break;
        }
        const double inverse_pivot_re = pivot_re / pivot_norm;
        const double inverse_pivot_im = -pivot_im / pivot_norm;

        for_blocks(blocks, parallel, [&](std::size_t block) {
            GramPartial next_gram;
            const std::size_t begin = block_begin(block);
            const std::size_t end = block_end(block, n);
#pragma clang loop vectorize(enable) interleave(enable)
            for (std::size_t index = begin; index < end; ++index) {
                // The pivot column of the Cauchy-like residual.
                const double g0r = work.g0.re[index];
                const double g0i = work.g0.im[index];
                const double g1r = work.g1.re[index];
                const double g1i = work.g1.im[index];
                const double cn0r = g0r * bp0r - g0i * bp0i;
                const double cn0i = g0r * bp0i + g0i * bp0r;
                const double cn1r = g1r * bp1r - g1i * bp1i;
                const double cn1i = g1r * bp1i + g1i * bp1r;
                const double cdr = c.re[index] - q.re[pivot_column];
                const double cdi = c.im[index] - q.im[pivot_column];
                const double cdn = cdr * cdr + cdi * cdi;
                const double inverse_cdn = refined_reciprocal(cdn);
                const double colr =
                    ((cn0r + cn1r) * cdr + (cn0i + cn1i) * cdi) * inverse_cdn;
                const double coli =
                    ((cn0i + cn1i) * cdr - (cn0r + cn1r) * cdi) * inverse_cdn;
                const double tg_re =
                    colr * inverse_pivot_re - coli * inverse_pivot_im;
                const double tg_im =
                    colr * inverse_pivot_im + coli * inverse_pivot_re;
                double next_g0r = g0r - (tg_re * gp0r - tg_im * gp0i);
                double next_g0i = g0i - (tg_re * gp0i + tg_im * gp0r);
                double next_g1r = g1r - (tg_re * gp1r - tg_im * gp1i);
                double next_g1i = g1i - (tg_re * gp1i + tg_im * gp1r);
                if (index == pivot_row) {
                    next_g0r = next_g0i = next_g1r = next_g1i = 0.0;
                }
                work.g0.re[index] = next_g0r;
                work.g0.im[index] = next_g0i;
                work.g1.re[index] = next_g1r;
                work.g1.im[index] = next_g1i;
            }
#pragma clang loop vectorize(enable) interleave(enable)
            for (std::size_t index = begin; index < end; ++index) {
                // The pivot row, whose numerator was saved in the preceding pass.
                const double rdr = c.re[pivot_row] - q.re[index];
                const double rdi = c.im[pivot_row] - q.im[index];
                const double rdn = rdr * rdr + rdi * rdi;
                const double inverse_rdn = refined_reciprocal(rdn);
                const double rowr =
                    (numerator.re[index] * rdr + numerator.im[index] * rdi) *
                    inverse_rdn;
                const double rowi =
                    (numerator.im[index] * rdr - numerator.re[index] * rdi) *
                    inverse_rdn;
                const double tb_re =
                    rowr * inverse_pivot_re - rowi * inverse_pivot_im;
                const double tb_im =
                    rowr * inverse_pivot_im + rowi * inverse_pivot_re;
                const double b0r = work.b0.re[index];
                const double b0i = work.b0.im[index];
                const double b1r = work.b1.re[index];
                const double b1i = work.b1.im[index];
                double next_b0r = b0r - (tb_re * bp0r - tb_im * bp0i);
                double next_b0i = b0i - (tb_re * bp0i + tb_im * bp0r);
                double next_b1r = b1r - (tb_re * bp1r - tb_im * bp1i);
                double next_b1i = b1i - (tb_re * bp1i + tb_im * bp1r);
                if (index == pivot_column) {
                    next_b0r = next_b0i = next_b1r = next_b1i = 0.0;
                }
                work.b0.re[index] = next_b0r;
                work.b0.im[index] = next_b0i;
                work.b1.re[index] = next_b1r;
                work.b1.im[index] = next_b1i;
                next_gram.m00 += next_b0r * next_b0r + next_b0i * next_b0i;
                next_gram.m11 += next_b1r * next_b1r + next_b1i * next_b1i;
                next_gram.m01_re += next_b0r * next_b1r + next_b0i * next_b1i;
                next_gram.m01_im += next_b0i * next_b1r - next_b0r * next_b1i;
            }
            gram_partials[block] = next_gram;
        });

        gram = {};
        for (const auto &partial : gram_partials) {
            gram.m00 += partial.m00;
            gram.m11 += partial.m11;
            gram.m01_re += partial.m01_re;
            gram.m01_im += partial.m01_im;
        }
    }
    return completed;
}

extern "C" int loewner_rgp_native(
    const double *c_interleaved,
    const double *q_interleaved,
    const double *g_interleaved,
    const double *b_interleaved,
    std::size_t n,
    int rank,
    std::uint64_t seed,
    int thread_count,
    std::int32_t *row_pivots,
    std::int32_t *column_pivots) {
    return loewner_rgp_native_impl(
        c_interleaved, q_interleaved, g_interleaved, b_interleaved,
        n, rank, seed, thread_count, false, row_pivots, column_pivots);
}

extern "C" int loewner_hybrid_rgp_native(
    const double *c_interleaved,
    const double *q_interleaved,
    const double *g_interleaved,
    const double *b_interleaved,
    std::size_t n,
    int rank,
    std::uint64_t seed,
    int thread_count,
    std::int32_t *row_pivots,
    std::int32_t *column_pivots) {
    return loewner_rgp_native_impl(
        c_interleaved, q_interleaved, g_interleaved, b_interleaved,
        n, rank, seed, thread_count, true, row_pivots, column_pivots);
}
