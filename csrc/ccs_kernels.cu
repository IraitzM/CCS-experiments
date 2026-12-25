#include <torch/extension.h>
#include <cuda_runtime.h>
#include <pybind11/stl.h>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <utility>

// Precision switch: build with -DCCS_DOUBLE for complex128 amplitudes (used to
// check float32 round-off); the default is complex64.
#ifdef CCS_DOUBLE
typedef double real;
typedef double2 real2;
#define MAKE_REAL2 make_double2
#define RCOS cos
#define RSIN sin
#define RSQRT sqrt
#define RFMAX fmax
#define TORCH_REAL torch::kFloat64
#define TORCH_CREAL torch::kComplexDouble
#else
typedef float real;
typedef float2 real2;
#define MAKE_REAL2 make_float2
#define RCOS cosf
#define RSIN sinf
#define RSQRT sqrtf
#define RFMAX fmaxf
#define TORCH_REAL torch::kFloat32
#define TORCH_CREAL torch::kComplexFloat
#endif

#define CK(x) do { cudaError_t err = (x); if (err != cudaSuccess) { \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err)); } } while(0)

struct AnglePack {
    real cv[32];
    real sv[32];
};

struct K2Pack {
    int count;
    int bi[32];
    int bj[32];
    real Ji[32];
    real Jj[32];
};

__device__ inline real2 cmul(real2 a, real2 b) {
    return MAKE_REAL2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__global__ void ising_energy_kernel(int* __restrict__ E, long N, int n,
                                    const int* __restrict__ ei,
                                    const int* __restrict__ ej,
                                    const float* __restrict__ Js, int nedges) {
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (long s = tid; s < N; s += stride) {
        int e = 0;
        for (int k = 0; k < nedges; ++k) {
            int zi = (s >> ei[k]) & 1;
            int zj = (s >> ej[k]) & 1;
            int sign = ((zi ^ zj) == 0) ? 1 : -1;
            e += (int)lrintf(Js[k] * 256.0f) * sign;
        }
        E[s] = e;
    }
}

__global__ void diag_x_kernel(real* __restrict__ diag, long N, int n, real gamma0) {
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (long s = tid; s < N; s += stride) {
        int pc = __popc((unsigned int)s) + __popc((unsigned int)(s >> 32));
        diag[s] = -gamma0 * (real)(n - 2 * pc);
    }
}

__global__ void apply_V_kernel(const real* __restrict__ c, real* __restrict__ out,
                               long N, const int* __restrict__ masks,
                               const real* __restrict__ Js, real beta0, int nedges) {
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (long s = tid; s < N; s += stride) {
        real v = 0.0f;
        for (int k = 0; k < nedges; ++k) {
            v += beta0 * Js[k] * c[s ^ (long)masks[k]];
        }
        out[s] = v;
    }
}

// Transpose standard layout M (rows R, cols C) to swapped layout T (rows C, cols R).
__global__ void transpose_s2w_f2(const real2* __restrict__ src, real2* __restrict__ dst,
                                 int R, int C) {
    int r0 = blockIdx.y * 32;
    int c0 = blockIdx.x * 32;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    __shared__ real2 tile[32][33];
    if (r0 + ty < R && c0 + tx < C) {
        tile[ty][tx] = src[(size_t)(r0 + ty) * C + (c0 + tx)];
    }
    __syncthreads();
    int out_row = c0 + ty;
    int out_col = r0 + tx;
    if (out_row < C && out_col < R) {
        dst[(size_t)out_row * R + out_col] = tile[tx][ty];
    }
}

// Transpose swapped layout T (rows C, cols R) to standard layout M (rows R, cols C).
__global__ void transpose_w2s_f2(const real2* __restrict__ src, real2* __restrict__ dst,
                                 int C, int R) {
    int c0 = blockIdx.y * 32;
    int r0 = blockIdx.x * 32;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    __shared__ real2 tile[32][33];
    if (c0 + ty < C && r0 + tx < R) {
        tile[ty][tx] = src[(size_t)(c0 + ty) * R + (r0 + tx)];
    }
    __syncthreads();
    int out_row = r0 + ty;
    int out_col = c0 + tx;
    if (out_row < R && out_col < C) {
        dst[(size_t)out_row * C + out_col] = tile[tx][ty];
    }
}

// Permute integer Ising energy table from standard to swapped layout.
__global__ void transpose_energy_s2w(const int* __restrict__ src, int* __restrict__ dst,
                                     int R, int C) {
    int r0 = blockIdx.y * 32;
    int c0 = blockIdx.x * 32;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    __shared__ int tile[32][33];
    if (r0 + ty < R && c0 + tx < C) {
        tile[ty][tx] = src[(size_t)(r0 + ty) * C + (c0 + tx)];
    }
    __syncthreads();
    int out_row = c0 + ty;
    int out_col = r0 + tx;
    if (out_row < C && out_col < R) {
        dst[(size_t)out_row * R + out_col] = tile[tx][ty];
    }
}

// Apply tensor-product single-qubit rotations over the low `row_bits` bits,
// for every contiguous row of length row_len. If APPLY_PHASE, the swapped-layout
// diagonal phase (including conditional boundary spin ground-state energies)
// is multiplied into the amplitudes before the rotations.
template <bool APPLY_PHASE>
__global__ void rotate_group_f2(real2* __restrict__ c, int row_len, int rows,
                                int row_bits, int angle_offset, AnglePack ang,
                                const int* __restrict__ Eperm,
                                real coeff_B, real coeff_2pi,
                                real G, real B, K2Pack k2) {
    extern __shared__ real2 sh[];
    int row = blockIdx.x;
    if (row >= rows) return;
    size_t base_off = (size_t)row * row_len;
    real2* base = c + base_off;
    int Csplit = rows;  // number of swapped rows equals C = 2^k
    for (int t = threadIdx.x; t < row_len; t += blockDim.x) {
        real2 val = base[t];
        if (APPLY_PHASE) {
            size_t g = base_off + t;
            real phase = coeff_B * (real)Eperm[g];
            if (k2.count > 0) {
                int s = t * Csplit + row;
                real omega_sum = 0.0f;
                for (int q = 0; q < k2.count; ++q) {
                    int bi = k2.bi[q];
                    int bj = k2.bj[q];
                    int xr = ((s >> bi) & 1) ^ ((s >> bj) & 1);
                    real sign = xr ? -1.0f : 1.0f;
                    real J1 = k2.Ji[q];
                    real J2 = k2.Jj[q];
                    real arg = G * G + B * B * (J1 * J1 + J2 * J2 + 2.0f * J1 * J2 * sign);
                    omega_sum += RSQRT(RFMAX(arg, 0.0f));
                }
                phase -= coeff_2pi * omega_sum;
            }
            real cs = RCOS(phase);
            real sn = RSIN(phase);
            val = MAKE_REAL2(val.x * cs + val.y * sn, val.y * cs - val.x * sn);
        }
        sh[t] = val;
    }
    __syncthreads();
    int total_pairs = row_len >> 1;
    for (int bit = 0; bit < row_bits; ++bit) {
        real cv = ang.cv[angle_offset + bit];
        real sv = ang.sv[angle_offset + bit];
        int half = 1 << bit;
        int step = half << 1;
        for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
            int blk = p / half;
            int rem = p - blk * half;
            int i0 = blk * step + rem;
            int i1 = i0 + half;
            real2 a = sh[i0];
            real2 b = sh[i1];
            sh[i0].x = cv * a.x - sv * b.y;
            sh[i0].y = cv * a.y + sv * b.x;
            sh[i1].x = cv * b.x - sv * a.y;
            sh[i1].y = cv * b.y + sv * a.x;
        }
        __syncthreads();
    }
    for (int t = threadIdx.x; t < row_len; t += blockDim.x) {
        base[t] = sh[t];
    }
}

static inline int blocks_for(long N, int maxthreads = 256) {
    long blocks = (N + maxthreads - 1) / maxthreads;
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    return (int)blocks;
}

torch::Tensor ising_energy_cuda(torch::Tensor ei, torch::Tensor ej,
                                torch::Tensor Js, long N, int n) {
    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(ei.device());
    auto E = torch::empty({N}, opts);
    int nedges = (int)ei.numel();
    ising_energy_kernel<<<blocks_for(N), 256>>>(
        E.data_ptr<int>(), N, n, ei.data_ptr<int>(), ej.data_ptr<int>(),
        Js.data_ptr<float>(), nedges);
    CK(cudaGetLastError());
    return E;
}

torch::Tensor diag_x_cuda(long N, int n, real gamma0) {
    auto opts = torch::TensorOptions().dtype(TORCH_REAL).device(torch::kCUDA);
    auto diag = torch::empty({N}, opts);
    diag_x_kernel<<<blocks_for(N), 256>>>(diag.data_ptr<real>(), N, n, gamma0);
    CK(cudaGetLastError());
    return diag;
}

torch::Tensor apply_V_cuda(torch::Tensor c, torch::Tensor masks,
                           torch::Tensor Js, real beta0) {
    long N = c.numel();
    auto out = torch::empty_like(c);
    int nedges = (int)masks.numel();
    apply_V_kernel<<<blocks_for(N), 256>>>(c.data_ptr<real>(), out.data_ptr<real>(),
                                           N, masks.data_ptr<int>(),
                                           Js.data_ptr<real>(), beta0, nedges);
    CK(cudaGetLastError());
    return out;
}

void evolve_core_cuda(torch::Tensor c, torch::Tensor Eint, int n, double ta, double dt,
                      torch::Tensor sched,
                      std::vector<std::vector<std::pair<int, double>>> boundaries) {
    long N = c.numel();
    int kbits = std::min(24, std::min(12, (n + 1) / 2));
    if (kbits < 1) kbits = 1;
    int R = 1 << (n - kbits);
    int C = 1 << kbits;
    if ((long)R * (long)C != N) {
        throw std::runtime_error("state vector length does not match n");
    }
    auto dev = c.device();
    // schedule on host
    auto sched_c = sched.cpu().contiguous();
    int ns = (int)sched_c.size(1);
    const double* sp = sched_c.data_ptr<double>();
    std::vector<double> s_arr(sp, sp + ns);
    std::vector<double> G_arr(sp + ns, sp + 2 * ns);
    std::vector<double> B_arr(sp + 2 * ns, sp + 3 * ns);
    // output layout: standard M[rows=R][cols=C]
    int Rrows = R, Ccols = C;
    int swapped_rows = C, swapped_len = R;

    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto Esw = torch::empty({N}, opts_i);
    auto opts_f2 = torch::TensorOptions().dtype(TORCH_CREAL).device(dev);
    auto tmp = torch::empty({N}, opts_f2);
    {
        dim3 block(32, 32);
        dim3 grid((C + 31) / 32, (R + 31) / 32);
        transpose_energy_s2w<<<grid, block>>>(Eint.data_ptr<int>(), Esw.data_ptr<int>(), R, C);
        CK(cudaGetLastError());
    }

    real2* cp = reinterpret_cast<real2*>(c.data_ptr<c10::complex<real>>());
    real2* tp = reinterpret_cast<real2*>(tmp.data_ptr<c10::complex<real>>());
    const int* ep = Eint.data_ptr<int>();
    const int* esp = Esw.data_ptr<int>();

    // Parse boundary spins: k=1,2 supported (dimer has max k=2)
    K2Pack k2;
    k2.count = 0;
    for (auto &b : boundaries) {
        if (b.size() > 2) {
            throw std::runtime_error("conditional boundary spin coupled to more than 2 core spins is not supported");
        }
        if (b.size() == 2) {
            if (k2.count >= 32) throw std::runtime_error("too many k=2 boundary spins");
            int i = b[0].first;
            int j = b[1].first;
            real Ji = (real)b[0].second;
            real Jj = (real)b[1].second;
            k2.bi[k2.count] = i;
            k2.bj[k2.count] = j;
            k2.Ji[k2.count] = Ji;
            k2.Jj[k2.count] = Jj;
            k2.count++;
        }
    }

    int nsteps = (int)llround(ta / dt);
    int threads_std = std::min(256, std::max(1, C / 2));
    int threads_sw = std::min(256, std::max(1, R / 2));
    size_t sh_std = (size_t)C * sizeof(real2);
    size_t sh_sw = (size_t)R * sizeof(real2);
    size_t sh_max = std::max(sh_std, sh_sw);
    if (sh_max > 48 * 1024) {
        CK(cudaFuncSetAttribute(rotate_group_f2<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh_max));
        CK(cudaFuncSetAttribute(rotate_group_f2<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sh_max));
    }
    dim3 block2(32, 32);
    dim3 grid_s2w((C + 31) / 32, (R + 31) / 32);
    dim3 grid_w2s((R + 31) / 32, (C + 31) / 32);

    std::vector<real> A(n);
    AnglePack ang;
    for (int step = 0; step < nsteps; ++step) {
        double tmid = (step + 0.5) * dt;
        double s = tmid / ta;
        int idx = 0;
        while (idx + 1 < ns && s_arr[idx + 1] < s) ++idx;
        double G, Bs;
        if (idx + 1 < ns && s_arr[idx + 1] > s_arr[idx]) {
            double f = (s - s_arr[idx]) / (s_arr[idx + 1] - s_arr[idx]);
            G = G_arr[idx] + f * (G_arr[idx + 1] - G_arr[idx]);
            Bs = B_arr[idx] + f * (B_arr[idx + 1] - B_arr[idx]);
        } else {
            G = G_arr[idx];
            Bs = B_arr[idx];
        }
        if (G == 0.0 || std::fabs(G) < 1e-15) break;

        // Per-spin transverse renormalization from all boundary spins
        for (int i = 0; i < n; ++i) A[i] = 1.0f;
        for (auto &b : boundaries) {
            if (b.empty()) continue;
            double Jsum = 0.0;
            for (auto &pr : b) Jsum += pr.second;
            for (auto &pr : b) {
                int i = pr.first;
                double Ji = pr.second;
                double f0 = Bs * Jsum;
                double f1 = Bs * (Jsum - 2.0 * Ji);
                double th0 = std::atan2(f0, G);
                double th1 = std::atan2(f1, G);
                double fac = std::cos(0.5 * (th1 - th0));
                A[i] *= (real)fac;
            }
        }
        for (int i = 0; i < n; ++i) {
            double phi = M_PI * G * (double)A[i] * dt;
            ang.cv[i] = (real)std::cos(phi);
            ang.sv[i] = (real)std::sin(phi);
        }

        // Half transverse step 1: A group on standard layout
        rotate_group_f2<false><<<Rrows, threads_std, sh_std>>>(
            cp, Ccols, Rrows, kbits, 0, ang, ep, 0.0f, 0.0f, (real)G, (real)Bs, k2);
        CK(cudaGetLastError());
        // Transpose to swapped layout
        transpose_s2w_f2<<<grid_s2w, block2>>>(cp, tp, R, C);
        CK(cudaGetLastError());
        // Half transverse step 1: B group on swapped layout
        rotate_group_f2<false><<<swapped_rows, threads_sw, sh_sw>>>(
            tp, swapped_len, swapped_rows, n - kbits, kbits, ang, esp, 0.0f, 0.0f,
            (real)G, (real)Bs, k2);
        CK(cudaGetLastError());
        // Diagonal phase, then half transverse step 2: B group on swapped layout
        real coeff_B = (real)(2.0 * M_PI * Bs * dt / 256.0);
        real coeff_2pi = (real)(2.0 * M_PI * dt);
        rotate_group_f2<true><<<swapped_rows, threads_sw, sh_sw>>>(
            tp, swapped_len, swapped_rows, n - kbits, kbits, ang, esp,
            coeff_B, coeff_2pi, (real)G, (real)Bs, k2);
        CK(cudaGetLastError());
        // Transpose back to standard layout
        transpose_w2s_f2<<<grid_w2s, block2>>>(tp, cp, C, R);
        CK(cudaGetLastError());
        // Half transverse step 2: A group on standard layout
        rotate_group_f2<false><<<Rrows, threads_std, sh_std>>>(
            cp, Ccols, Rrows, kbits, 0, ang, ep, 0.0f, 0.0f, (real)G, (real)Bs, k2);
        CK(cudaGetLastError());
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ising_energy", &ising_energy_cuda, "precompute integer Ising energy");
    m.def("diag_x", &diag_x_cuda, "diag term in X basis");
    m.def("apply_V", &apply_V_cuda, "apply pair-flip interaction");
    m.def("evolve_core", &evolve_core_cuda, "evolve core in place");
}
