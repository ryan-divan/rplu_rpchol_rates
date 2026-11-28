// Native randomized SVD for rank-two Cauchy-like matrices.
//
// Matrix applications use the same ZFMM kernel as the RPLU repository's
// pyfmmlib2d comparator.  The random range finder, QR, compressed SVD, and
// assembly of the singular vectors all remain in native code.

#include <Accelerate/Accelerate.h>
#include <dlfcn.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace {

using Complex = std::complex<double>;
using FmmFunction = void (*)(
    int *, int *, int *, double *, Complex *,
    int *, Complex *, int *, Complex *, int *, Complex *,
    int *, double *, int *, Complex *, int *, Complex *, int *, Complex *);

inline __CLPK_doublecomplex *lapack(Complex *pointer) {
    return reinterpret_cast<__CLPK_doublecomplex *>(pointer);
}

class CauchyFMM {
public:
    CauchyFMM(
        const char *library_path,
        const Complex *c,
        const Complex *q,
        const Complex *g,
        const Complex *b,
        int n,
        int precision)
        : n_(n), precision_(precision), c_(2 * n), q_(2 * n),
          c_conjugate_(2 * n), q_conjugate_(2 * n), g_(2 * n), b_(2 * n),
          charges_(n), potential_(n), source_potential_(n),
          gradient_(2 * n), hessian_(3 * n) {
        handle_ = dlopen(library_path, RTLD_LAZY | RTLD_LOCAL);
        if (!handle_) {
            return;
        }
        function_ = reinterpret_cast<FmmFunction>(
            dlsym(handle_, "zfmm2dparttarg_"));
        for (int index = 0; index < n; ++index) {
            c_[2 * index] = c[index].real();
            c_[2 * index + 1] = c[index].imag();
            q_[2 * index] = q[index].real();
            q_[2 * index + 1] = q[index].imag();
            c_conjugate_[2 * index] = c[index].real();
            c_conjugate_[2 * index + 1] = -c[index].imag();
            q_conjugate_[2 * index] = q[index].real();
            q_conjugate_[2 * index + 1] = -q[index].imag();
            g_[2 * index] = g[2 * index];
            g_[2 * index + 1] = g[2 * index + 1];
            b_[2 * index] = b[2 * index];
            b_[2 * index + 1] = b[2 * index + 1];
        }
    }

    ~CauchyFMM() {
        if (handle_) {
            dlclose(handle_);
        }
    }

    explicit operator bool() const {
        return function_ != nullptr;
    }

    int multiply(const Complex *x, Complex *y, bool adjoint) {
        std::fill(y, y + n_, Complex{});
        for (int generator = 0; generator < 2; ++generator) {
            if (adjoint) {
                for (int index = 0; index < n_; ++index) {
                    charges_[index] =
                        std::conj(g_[2 * index + generator]) * x[index];
                }
                const int error = evaluate(
                    c_conjugate_, q_conjugate_, charges_, potential_);
                if (error != 0) {
                    return error;
                }
                for (int index = 0; index < n_; ++index) {
                    y[index] -=
                        std::conj(b_[2 * index + generator]) * potential_[index];
                }
            } else {
                for (int index = 0; index < n_; ++index) {
                    charges_[index] = b_[2 * index + generator] * x[index];
                }
                const int error = evaluate(q_, c_, charges_, potential_);
                if (error != 0) {
                    return error;
                }
                for (int index = 0; index < n_; ++index) {
                    y[index] += g_[2 * index + generator] * potential_[index];
                }
            }
        }
        return 0;
    }

    int multiply_matrix(
        const Complex *x, Complex *y, int columns, bool adjoint) {
        for (int column = 0; column < columns; ++column) {
            const int error = multiply(
                x + static_cast<std::size_t>(column) * n_,
                y + static_cast<std::size_t>(column) * n_, adjoint);
            if (error != 0) {
                return error;
            }
        }
        return 0;
    }

private:
    int evaluate(
        std::vector<double> &sources,
        std::vector<double> &targets,
        std::vector<Complex> &charges,
        std::vector<Complex> &target_potential) {
        int error = 0;
        int source_count = n_;
        int target_count = n_;
        int no = 0;
        int yes = 1;
        function_(
            &error, &precision_, &source_count, sources.data(), charges.data(),
            &no, source_potential_.data(), &no, gradient_.data(),
            &no, hessian_.data(), &target_count, targets.data(),
            &yes, target_potential.data(), &no, gradient_.data(),
            &no, hessian_.data());
        return error;
    }

    int n_;
    int precision_;
    void *handle_ = nullptr;
    FmmFunction function_ = nullptr;
    std::vector<double> c_, q_, c_conjugate_, q_conjugate_;
    std::vector<Complex> g_, b_, charges_, potential_, source_potential_;
    std::vector<Complex> gradient_, hessian_;
};

using BatchedFmmFunction = void (*)(
    int *, double *, int *, double *, Complex *, int *, double *, Complex *,
    int *);

double legacy_tolerance(int precision) {
    switch (precision) {
    case -2: return 0.5;
    case -1: return 0.05;
    case 0: return 0.005;
    case 1: return 0.0005;
    case 2: return 0.5e-6;
    case 3: return 0.5e-9;
    case 4: return 0.5e-12;
    default: return 0.5e-15;
    }
}

class BatchedCauchyFMM {
public:
    BatchedCauchyFMM(
        const char *library_path,
        const Complex *c,
        const Complex *q,
        const Complex *g,
        const Complex *b,
        int n,
        int precision)
        : n_(n), tolerance_(legacy_tolerance(precision)), c_(2 * n), q_(2 * n),
          c_conjugate_(2 * n), q_conjugate_(2 * n), g_(g, g + 2 * n),
          b_(b, b + 2 * n) {
        handle_ = dlopen(library_path, RTLD_LAZY | RTLD_LOCAL);
        if (!handle_) {
            return;
        }
        function_ = reinterpret_cast<BatchedFmmFunction>(
            dlsym(handle_, "cfmm2d_t_d_p_vec_"));
        for (int index = 0; index < n; ++index) {
            c_[2 * index] = c[index].real();
            c_[2 * index + 1] = c[index].imag();
            q_[2 * index] = q[index].real();
            q_[2 * index + 1] = q[index].imag();
            c_conjugate_[2 * index] = c[index].real();
            c_conjugate_[2 * index + 1] = -c[index].imag();
            q_conjugate_[2 * index] = q[index].real();
            q_conjugate_[2 * index + 1] = -q[index].imag();
        }
    }

    ~BatchedCauchyFMM() {
        if (handle_) {
            dlclose(handle_);
        }
    }

    explicit operator bool() const {
        return function_ != nullptr;
    }

    int multiply_matrix(
        const Complex *x, Complex *y, int columns, bool adjoint) {
        int density_count = 2 * columns;
        charges_.resize(static_cast<std::size_t>(density_count) * n_);
        potentials_.resize(static_cast<std::size_t>(density_count) * n_);

        tbb::parallel_for(
            tbb::blocked_range<int>(0, n_),
            [&](const tbb::blocked_range<int> &range) {
                for (int index = range.begin(); index != range.end(); ++index) {
                    Complex *destination = charges_.data() +
                        static_cast<std::size_t>(density_count) * index;
                    for (int column = 0; column < columns; ++column) {
                        const Complex value =
                            x[index + static_cast<std::size_t>(column) * n_];
                        if (adjoint) {
                            destination[2 * column] =
                                std::conj(g_[2 * index]) * value;
                            destination[2 * column + 1] =
                                std::conj(g_[2 * index + 1]) * value;
                        } else {
                            destination[2 * column] =
                                b_[2 * index] * value;
                            destination[2 * column + 1] =
                                b_[2 * index + 1] * value;
                        }
                    }
                }
            });

        int error = 0;
        int source_count = n_;
        int target_count = n_;
        function_(
            &density_count, &tolerance_, &source_count,
            adjoint ? c_conjugate_.data() : q_.data(), charges_.data(),
            &target_count, adjoint ? q_conjugate_.data() : c_.data(),
            potentials_.data(), &error);
        if (error != 0) {
            return error;
        }

        tbb::parallel_for(
            tbb::blocked_range<int>(0, n_),
            [&](const tbb::blocked_range<int> &range) {
                for (int index = range.begin(); index != range.end(); ++index) {
                    const Complex *source = potentials_.data() +
                        static_cast<std::size_t>(density_count) * index;
                    for (int column = 0; column < columns; ++column) {
                        Complex value;
                        if (adjoint) {
                            value =
                                -std::conj(b_[2 * index]) * source[2 * column]
                                -std::conj(b_[2 * index + 1]) *
                                    source[2 * column + 1];
                        } else {
                            value =
                                g_[2 * index] * source[2 * column]
                                + g_[2 * index + 1] *
                                    source[2 * column + 1];
                        }
                        y[index + static_cast<std::size_t>(column) * n_] = value;
                    }
                }
            });
        return 0;
    }

private:
    int n_;
    double tolerance_;
    void *handle_ = nullptr;
    BatchedFmmFunction function_ = nullptr;
    std::vector<double> c_, q_, c_conjugate_, q_conjugate_;
    std::vector<Complex> g_, b_, charges_, potentials_;
};

int orthonormalize(std::vector<Complex> &matrix, int rows, int columns) {
    int info = 0;
    int work_size = -1;
    Complex query;
    std::vector<Complex> tau(columns);
    zgeqrf_(
        &rows, &columns, lapack(matrix.data()), &rows, lapack(tau.data()),
        lapack(&query), &work_size, &info);
    if (info != 0) {
        return info;
    }
    work_size = std::max(1, static_cast<int>(query.real()));
    std::vector<Complex> work(work_size);
    zgeqrf_(
        &rows, &columns, lapack(matrix.data()), &rows, lapack(tau.data()),
        lapack(work.data()), &work_size, &info);
    if (info != 0) {
        return info;
    }

    work_size = -1;
    zungqr_(
        &rows, &columns, &columns, lapack(matrix.data()), &rows,
        lapack(tau.data()), lapack(&query), &work_size, &info);
    if (info != 0) {
        return info;
    }
    work_size = std::max(1, static_cast<int>(query.real()));
    work.resize(work_size);
    zungqr_(
        &rows, &columns, &columns, lapack(matrix.data()), &rows,
        lapack(tau.data()), lapack(work.data()), &work_size, &info);
    return info;
}

int compressed_svd(
    std::vector<Complex> &matrix,
    int rows,
    int columns,
    std::vector<double> &singular_values,
    std::vector<Complex> &left_vectors,
    std::vector<Complex> &right_vectors) {
    char job = 'S';
    int info = 0;
    int leading_dimension = rows;
    int work_size = -1;
    Complex query;
    std::vector<double> real_work(
        std::max(1, 5 * rows * rows + 7 * rows));
    std::vector<int> integer_work(std::max(1, 8 * rows));
    zgesdd_(
        &job, &rows, &columns, lapack(matrix.data()), &leading_dimension,
        singular_values.data(), lapack(left_vectors.data()), &rows,
        lapack(right_vectors.data()), &rows, lapack(&query), &work_size,
        real_work.data(), integer_work.data(), &info);
    if (info != 0) {
        return info;
    }
    work_size = std::max(1, static_cast<int>(query.real()));
    std::vector<Complex> work(work_size);
    zgesdd_(
        &job, &rows, &columns, lapack(matrix.data()), &leading_dimension,
        singular_values.data(), lapack(left_vectors.data()), &rows,
        lapack(right_vectors.data()), &rows, lapack(work.data()), &work_size,
        real_work.data(), integer_work.data(), &info);
    return info;
}

template <typename Operator>
int randomized_svd(
    Operator &fmm,
    int n,
    int rank,
    int oversampling,
    int batch_size,
    std::uint64_t seed,
    Complex *u,
    double *singular_values,
    Complex *vh) {
    const int sample_count = std::min(n, rank + oversampling);
    const int maximum_batch = std::min(sample_count, batch_size);
    std::mt19937_64 generator(seed);
    std::normal_distribution<double> normal;
    std::vector<Complex> work(
        static_cast<std::size_t>(n) * maximum_batch);
    std::vector<Complex> basis(static_cast<std::size_t>(n) * sample_count);

    for (int begin = 0; begin < sample_count; begin += maximum_batch) {
        const int columns = std::min(maximum_batch, sample_count - begin);
        for (int column = 0; column < columns; ++column) {
            for (int row = 0; row < n; ++row) {
                work[row + static_cast<std::size_t>(column) * n] =
                    Complex(normal(generator), normal(generator));
            }
        }
        const int error = fmm.multiply_matrix(
            work.data(),
            basis.data() + static_cast<std::size_t>(begin) * n,
            columns, false);
        if (error != 0) {
            return -100 - error;
        }
    }
    const int qr_error = orthonormalize(basis, n, sample_count);
    if (qr_error != 0) {
        return -200 - qr_error;
    }

    std::vector<Complex> compressed(
        static_cast<std::size_t>(sample_count) * n);
    for (int begin = 0; begin < sample_count; begin += maximum_batch) {
        const int columns = std::min(maximum_batch, sample_count - begin);
        const int error = fmm.multiply_matrix(
            basis.data() + static_cast<std::size_t>(begin) * n,
            work.data(), columns, true);
        if (error != 0) {
            return -300 - error;
        }
        tbb::parallel_for(
            tbb::blocked_range<int>(0, n),
            [&](const tbb::blocked_range<int> &range) {
                for (int index = range.begin(); index != range.end(); ++index) {
                    for (int column = 0; column < columns; ++column) {
                        compressed[
                            begin + column
                            + static_cast<std::size_t>(sample_count) * index] =
                            std::conj(work[
                                index + static_cast<std::size_t>(column) * n]);
                    }
                }
            });
    }

    std::vector<double> all_singular_values(sample_count);
    std::vector<Complex> small_left(
        static_cast<std::size_t>(sample_count) * sample_count);
    std::vector<Complex> all_right(
        static_cast<std::size_t>(sample_count) * n);
    const int svd_error = compressed_svd(
        compressed, sample_count, n, all_singular_values,
        small_left, all_right);
    if (svd_error != 0) {
        return -400 - svd_error;
    }

    const Complex one(1.0, 0.0);
    const Complex zero(0.0, 0.0);
    cblas_zgemm(
        CblasColMajor, CblasNoTrans, CblasNoTrans,
        n, rank, sample_count, &one, basis.data(), n,
        small_left.data(), sample_count, &zero, u, n);
    std::copy_n(all_singular_values.data(), rank, singular_values);
    tbb::parallel_for(
        tbb::blocked_range<int>(0, n),
        [&](const tbb::blocked_range<int> &range) {
            for (int column = range.begin(); column != range.end(); ++column) {
                for (int row = 0; row < rank; ++row) {
                    vh[row + static_cast<std::size_t>(rank) * column] =
                        all_right[
                            row + static_cast<std::size_t>(sample_count) * column];
                }
            }
        });
    return rank;
}

bool valid_input(
    const char *fmm_library,
    const double *c,
    const double *q,
    const double *g,
    const double *b,
    std::size_t size,
    int rank,
    int oversampling,
    int batch_size,
    const double *u,
    const double *singular_values,
    const double *vh) {
    return fmm_library && c && q && g && b && u && singular_values && vh
        && size > 0 && rank >= 1 && rank <= static_cast<int>(size)
        && oversampling >= 0 && batch_size >= 1;
}

} // namespace

extern "C" int loewner_fmm_rsvd_native(
    const char *fmm_library,
    const double *c_interleaved,
    const double *q_interleaved,
    const double *g_interleaved,
    const double *b_interleaved,
    std::size_t size,
    int rank,
    int oversampling,
    int precision,
    std::uint64_t seed,
    double *u_interleaved,
    double *singular_values,
    double *vh_interleaved) {
    if (!valid_input(
            fmm_library, c_interleaved, q_interleaved, g_interleaved,
            b_interleaved, size, rank, oversampling, 1, u_interleaved,
            singular_values, vh_interleaved)) {
        return -1;
    }
    const int n = static_cast<int>(size);
    const auto *c = reinterpret_cast<const Complex *>(c_interleaved);
    const auto *q = reinterpret_cast<const Complex *>(q_interleaved);
    const auto *g = reinterpret_cast<const Complex *>(g_interleaved);
    const auto *b = reinterpret_cast<const Complex *>(b_interleaved);
    auto *u = reinterpret_cast<Complex *>(u_interleaved);
    auto *vh = reinterpret_cast<Complex *>(vh_interleaved);

    CauchyFMM fmm(fmm_library, c, q, g, b, n, precision);
    if (!fmm) {
        return -2;
    }
    return randomized_svd(
        fmm, n, rank, oversampling, 1, seed, u, singular_values, vh);
}

extern "C" int loewner_fmm2d_rsvd_native(
    const char *fmm_library,
    const double *c_interleaved,
    const double *q_interleaved,
    const double *g_interleaved,
    const double *b_interleaved,
    std::size_t size,
    int rank,
    int oversampling,
    int precision,
    int batch_size,
    std::uint64_t seed,
    double *u_interleaved,
    double *singular_values,
    double *vh_interleaved) {
    if (!valid_input(
            fmm_library, c_interleaved, q_interleaved, g_interleaved,
            b_interleaved, size, rank, oversampling, batch_size,
            u_interleaved, singular_values, vh_interleaved)) {
        return -1;
    }
    const int n = static_cast<int>(size);
    const auto *c = reinterpret_cast<const Complex *>(c_interleaved);
    const auto *q = reinterpret_cast<const Complex *>(q_interleaved);
    const auto *g = reinterpret_cast<const Complex *>(g_interleaved);
    const auto *b = reinterpret_cast<const Complex *>(b_interleaved);
    auto *u = reinterpret_cast<Complex *>(u_interleaved);
    auto *vh = reinterpret_cast<Complex *>(vh_interleaved);

    BatchedCauchyFMM fmm(fmm_library, c, q, g, b, n, precision);
    if (!fmm) {
        return -2;
    }
    return randomized_svd(
        fmm, n, rank, oversampling, batch_size, seed,
        u, singular_values, vh);
}
