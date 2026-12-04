#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

void cuda_check(cudaError_t code, const char *file, int line) {
    if (code != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << ": "
                  << cudaGetErrorString(code) << std::endl;
        exit(1);
    }
}

#define CUDA_CHECK(x) \
    do { \
        cuda_check((x), __FILE__, __LINE__); \
    } while (0)

__device__ inline void cp_async4(void *smem_ptr, const void *glob_ptr) {
    const int BYTES = 16;
    uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "   cp.async.cg.shared.global [%0], [%1], %2;\n"
        "}\n" ::"r"(smem),
        "l"(glob_ptr),
        "n"(BYTES));
}

__device__ __forceinline__ void async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void async_wait_pending() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

////////////////////////////////////////////////////////////////////////////////
// CPU Reference Implementation (Too slow to actually run!)
//
// void matmul_cpu_naive(
//     int32_t size_i,
//     int32_t size_j,
//     int32_t size_k,
//     float const *a,
//     float const *b,
//     float *c) {
//     for (int32_t i = 0; i < size_i; ++i) {
//         for (int32_t j = 0; j < size_j; ++j) {
//             float sum = 0.0;
//             for (int32_t k = 0; k < size_k; ++k) {
//                 sum += a[i * size_k + k] * b[k * size_j + j];
//             }
//             c[i * size_j + j] = sum;
//         }
//     }
// }

/// <--- your code here --->

namespace matmul_l1_reg {

const int TILE_SIZE = 64;
const int MTILE_SIZE = 4;
    
__global__ void matmul_l1_reg(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a,
    float const *b,
    float *c) {
    // (m,p)x(p,n)
    
    // 
    // for bx in range(): for by in range():
    __shared__ float a_tile[TILE_SIZE][TILE_SIZE];
    __shared__ float b_tile[TILE_SIZE][TILE_SIZE];

    int j_base = blockIdx.x*TILE_SIZE;
    int i_base = blockIdx.y*TILE_SIZE;
    
    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int ty_base = ty*MTILE_SIZE;
    int tx_base = tx*MTILE_SIZE;
    
    // compute
    float sum[MTILE_SIZE][MTILE_SIZE] = {};

    for (int k_base = 0; k_base < size_k; k_base += TILE_SIZE) {
        #pragma unroll
        for (int my = 0; my < MTILE_SIZE; ++my) {
            #pragma unroll
            for (int mx = 0; mx < MTILE_SIZE; ++mx) {
                
                // load tiles, each (ty,tx) loads microtile instead of 1 elt
                if (i_base + ty_base + my < size_i && k_base + tx_base + mx < size_k) {
                    a_tile[ty_base + my][tx_base + mx] = a[(i_base + ty_base + my)*size_k + (k_base + tx_base + mx)]; // a[i_base+ty+my][k_base+tx+mx]
                } else {
                    a_tile[ty_base + my][tx_base + mx] = 0.0f;
                }
        
                if (k_base + ty_base + my < size_k && j_base + tx_base + mx < size_j) {
                    b_tile[ty_base + my][tx_base + mx] = b[(k_base + ty_base + my)*size_j + (j_base + tx_base + mx)]; // b[k_base+ty][j_base+tx]
                } else {
                    b_tile[ty_base + my][tx_base + mx] = 0.0f;
                }
            }
        } // end my, mx
         
        __syncthreads();

        #pragma unroll
        for (int my = 0; my < MTILE_SIZE; ++my) {
            #pragma unroll
            for (int mx = 0; mx < MTILE_SIZE; ++mx) {

                // compute microtile
                for (int k = 0; k < TILE_SIZE; ++k) {
                    sum[my][mx] = fmaf(a_tile[ty_base + my][k], b_tile[k][tx_base + mx], sum[my][mx]); // c[i_base+ty][j_base+tx] += a[ty][k]*b[k][tx]
                }
            }
        } // end my, mx
        
        
        __syncthreads();
    } // end k_base 

    #pragma unroll
    for (int my = 0; my < MTILE_SIZE; ++my) {
        #pragma unroll
        for (int mx = 0; mx < MTILE_SIZE; ++mx) {

            if (i_base + ty_base + my < size_i && j_base + tx_base + mx < size_j) {
                c[(i_base + ty_base + my)*size_j + (j_base + tx_base + mx)] = sum[my][mx];
            }
        }
    } // end my, mx
} // end matmul_l1_reg

void launch_matmul_l1_reg(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a,
    float const *b,
    float *c) {

    
    dim3 block_size(TILE_SIZE / MTILE_SIZE, TILE_SIZE / MTILE_SIZE);

    dim3 num_blocks((size_j + TILE_SIZE - 1) / TILE_SIZE,
                    (size_i + TILE_SIZE - 1) / TILE_SIZE); // ceil(size_i/TILE_SIZE)
                
    matmul_l1_reg<<<num_blocks, block_size>>>(size_i, size_j, size_k, a, b, c);
}

}; // namespace matmul_l1_reg

////////////////////////////////////////////////////////////////////////////////
// Optimized GPU Implementation

namespace matmul_improved {

const int TILE_SIZE = 64;
const int MTILE_SIZE = 4;
const int VEC_WORDS = 4;

const int BLK_GROUP_SIZE = 4;

#include <stdint.h>
#include <stddef.h>

template <int V>
__device__ __forceinline__
void load_vec(float* dst, const float* src,
              int row, int col, int rows, int cols) {
    static_assert(V == 1 || V == 2 || V == 4);

    if (row < rows && col + V <= cols) {
        const float* p = src + size_t(row) * cols + col;

        if (reinterpret_cast<uintptr_t>(p) % (V * 4) == 0) {
            if constexpr (V == 4) {
                float4 x = *reinterpret_cast<const float4*>(p);
                dst[0] = x.x;
                dst[1] = x.y;
                dst[2] = x.z;
                dst[3] = x.w;
            } else if constexpr (V == 2) {
                float2 x = *reinterpret_cast<const float2*>(p);
                dst[0] = x.x;
                dst[1] = x.y;
            } else {
                dst[0] = p[0];
            }
            return;
        }
    }

    // Boundary or unaligned fallback
    #pragma unroll
    for (int v = 0; v < V; ++v) {
        dst[v] = (row < rows && col + v < cols)
            ? src[size_t(row) * cols + col + v]
            : 0.0f;
    }
}

__device__ __forceinline__ void async_load_tiles(
    float a_tile[][TILE_SIZE],
    float b_tile[][TILE_SIZE],
    const float* a, const float* b,
    int i_base, int j_base, int k_base,
    int32_t size_i, int32_t size_j, int32_t size_k) {

    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int tid = ty*blockDim.x + tx;
    int n_threads = blockDim.x*blockDim.y;

    // Load global --> shared
    for (int idx = tid*VEC_WORDS; idx < TILE_SIZE*TILE_SIZE; idx += n_threads*VEC_WORDS) {
        // Loads 16x16=256, 256x4 elts = 1024,
        // 1024/cols = 16 rows out of 64
        int row = idx / TILE_SIZE; // local coord
        int col = idx % TILE_SIZE;

        // load a_tile[row][col] = a[i_base+row][k_base+col]
        int a_row = i_base + row;
        int a_col = k_base + col;

        if (a_row < size_i && a_col + VEC_WORDS <= size_k) {
            cp_async4(
                &a_tile[row][col],
                &a[size_t(a_row)*size_k + a_col]
            );
        } else {
            // Boundary fallback
            #pragma unroll
            for (int v = 0; v < VEC_WORDS; ++v) {
                a_tile[row][col + v] =
                    (a_row < size_i && a_col + v < size_k)
                    ? a[size_t(a_row)*size_k + a_col + v]
                    : 0.0f;
            }
        }

        // load b_tile[row][col] = b[k_base+row][j_base+col]
        int b_row = k_base + row;
        int b_col = j_base + col;

        if (b_row < size_k && b_col + VEC_WORDS <= size_j) {
            cp_async4(
                &b_tile[row][col],
                &b[size_t(b_row)*size_j + b_col]
            );
        } else {
            // Boundary fallback
            #pragma unroll
            for (int v = 0; v < VEC_WORDS; ++v) {
                b_tile[row][col + v] =
                    (b_row < size_k && b_col + v < size_j)
                    ? b[size_t(b_row)*size_j + b_col + v]
                    : 0.0f;
            }
        }

    } // end idx
} // end async_load_tiles



__device__ __forceinline__ void compute(
    const float a_tile[][TILE_SIZE],
    const float b_tile[][TILE_SIZE],
    float (&sum)[MTILE_SIZE][MTILE_SIZE]) {

    int ty_base = threadIdx.y*MTILE_SIZE;
    int tx_base = threadIdx.x*MTILE_SIZE;

    // fma
    for (int k = 0; k < TILE_SIZE; ++k) {
        #pragma unroll
        for (int my = 0; my < MTILE_SIZE; ++my) {
            #pragma unroll
            for (int mx = 0; mx < MTILE_SIZE; ++mx) {
                sum[my][mx] = fmaf(
                    a_tile[ty_base + my][k],
                    b_tile[k][tx_base + mx],
                    sum[my][mx]
                );
            } // end mx
        } // end my
    } // end k
}
__global__ void matmul_improved(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a, /* pointer to GPU memory */
    float const *b, /* pointer to GPU memory */
    float *c /* pointer to GPU memory */) {

    // (m,p)x(p,n)

    // Block scheduling
    int bid = blockIdx.y*gridDim.x + blockIdx.x;

    int bx, by;

    if (gridDim.x % BLK_GROUP_SIZE == 0 &&
        gridDim.y % BLK_GROUP_SIZE == 0) {

        int group_id = bid / (BLK_GROUP_SIZE*BLK_GROUP_SIZE);
        int delta = bid - group_id*(BLK_GROUP_SIZE*BLK_GROUP_SIZE);

        int row_group = group_id / (gridDim.x / BLK_GROUP_SIZE);
        int col_group = group_id % (gridDim.x / BLK_GROUP_SIZE);
        int dr = delta / BLK_GROUP_SIZE;
        int dc = delta % BLK_GROUP_SIZE;
        by = row_group*BLK_GROUP_SIZE + dr;
        bx = col_group*BLK_GROUP_SIZE + dc;

    } else {
        by = blockIdx.y;
        bx = blockIdx.x;
    }

    // int by = blockIdx.y;
    // int bx = blockIdx.x;

    int j_base = bx*TILE_SIZE;
    int i_base = by*TILE_SIZE;

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int ty_base = ty*MTILE_SIZE; // local coords
    int tx_base = tx*MTILE_SIZE;

    // compute
    float sum[MTILE_SIZE][MTILE_SIZE] = {};

    // -- Async loads --
    // double buffer
    extern __shared__ __align__(16) float shared_tile[];

    float (*a_tile)[TILE_SIZE][TILE_SIZE] =
        reinterpret_cast<float (*)[TILE_SIZE][TILE_SIZE]>(
            shared_tile
        );

    float (*b_tile)[TILE_SIZE][TILE_SIZE] =
        reinterpret_cast<float (*)[TILE_SIZE][TILE_SIZE]>(
            shared_tile + 2*TILE_SIZE*TILE_SIZE
        );

    int num_tiles = (size_k + TILE_SIZE - 1) / TILE_SIZE;

    // load tile0
    if (num_tiles > 0) {
        async_load_tiles(
            a_tile[0], b_tile[0],
            a, b,
            i_base, j_base, 0,
            size_i, size_j, size_k
        );

        async_commit_group();
        async_wait_pending<0>();
        __syncthreads();
    }

    // Compute iteration t tilextile, load t+1
    for (int t = 0; t < num_tiles; ++t) {
        int curr = t % 2;
        int next = 1 - curr;

        // Load global --> shared for t+1 (next)
        if (t + 1 < num_tiles) {
            async_load_tiles(
                a_tile[next], b_tile[next],
                a, b,
                i_base, j_base, (t + 1)*TILE_SIZE,
                size_i, size_j, size_k
            );
            async_commit_group();
        }

        // compute with curr
        compute(a_tile[curr], b_tile[curr], sum);

        // wait for per-thread async_cp to finish
        if (t + 1 < num_tiles) {
            async_wait_pending<0>();
        }

        // wait for all threads to finish
        __syncthreads();

    } // end t

    #pragma unroll
    for (int my = 0; my < MTILE_SIZE; ++my) {
        #pragma unroll
        for (int mx = 0; mx < MTILE_SIZE; ++mx) {

            if (i_base + ty_base + my < size_i &&
                j_base + tx_base + mx < size_j) {

                c[size_t(i_base + ty_base + my)*size_j
                  + j_base + tx_base + mx] = sum[my][mx];
            }
        }
    } // end my, mx
}

void launch_matmul_improved(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a, /* pointer to GPU memory */
    float const *b, /* pointer to GPU memory */
    float *c /* pointer to GPU memory */) {

    dim3 block_size(TILE_SIZE / MTILE_SIZE,
                    TILE_SIZE / MTILE_SIZE);

    dim3 num_blocks((size_j + TILE_SIZE - 1) / TILE_SIZE,
                    (size_i + TILE_SIZE - 1) / TILE_SIZE);

    constexpr int SHARED_BYTES =
        4*TILE_SIZE*TILE_SIZE*sizeof(float);

    CUDA_CHECK(cudaFuncSetAttribute(
        matmul_improved,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        SHARED_BYTES
    ));

    matmul_improved<<<num_blocks, block_size, SHARED_BYTES>>>(
        size_i, size_j, size_k, a, b, c
    );
}

}; // namespace matmul_improved

////////////////////////////////////////////////////////////////////////////////
// Optimized GPU Implementation with Reduction along k

namespace matmul_improved_reduce {

/* TODO: your GPU kernels here... */

size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
    /* TODO: your CPU code here */
    return 0;
}

void launch_matmul_improved_reduce(
    int32_t size_i,
    int32_t size_j,
    int32_t size_k,
    float const *a, /* pointer to GPU memory */
    float const *b, /* pointer to GPU memory */
    float *c,       /* pointer to GPU memory */
    void *workspace /* pointer to GPU memory */
) {
    /* TODO: your CPU code here */
}

}; // namespace matmul_improved_reduce

/// <--- /your code here --->

////////////////////////////////////////////////////////////////////////////////
///          YOU DO NOT NEED TO MODIFY THE CODE BELOW HERE.                  ///
////////////////////////////////////////////////////////////////////////////////

std::vector<float> read_data(std::string const &path, int32_t size) {
    std::ifstream file(path, std::ios::binary);
    std::vector<float> data(size);
    file.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(float));
    if (file.fail()) {
        std::cerr << "Failed to read " << path << std::endl;
        std::abort();
    }
    return data;
}

template <typename Reset, typename F>
double
benchmark_ms(double target_time_ms, int32_t num_iters_inner, Reset &&reset, F &&f) {
    double best_time_ms = std::numeric_limits<double>::infinity();
    double elapsed_ms = 0.0;
    while (elapsed_ms < target_time_ms) {
        reset();
        CUDA_CHECK(cudaDeviceSynchronize());
        auto start = std::chrono::high_resolution_clock::now();
        for (int32_t i = 0; i < num_iters_inner; ++i) {
            f();
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto end = std::chrono::high_resolution_clock::now();
        double this_ms = std::chrono::duration<double, std::milli>(end - start).count();
        elapsed_ms += this_ms;
        best_time_ms = std::min(best_time_ms, this_ms / num_iters_inner);
    }
    return best_time_ms;
}

struct BenchmarkConfig {
    int32_t size_i;
    int32_t size_j;
    int32_t size_k;
};

struct TestData {
    std::map<std::tuple<int32_t, int32_t>, std::vector<float>> a;
    std::map<std::tuple<int32_t, int32_t>, std::vector<float>> b;
    std::map<std::tuple<int32_t, int32_t, int32_t>, std::vector<float>> c;
};

TestData read_test_data(
    std::string const &test_data_dir,
    std::vector<BenchmarkConfig> const &configs) {
    auto data = TestData{};
    for (auto const &config : configs) {
        auto size_i = config.size_i;
        auto size_j = config.size_j;
        auto size_k = config.size_k;

        auto path_prefix = test_data_dir + "/test_";

        if (data.a.find({size_i, size_k}) == data.a.end()) {
            data.a[{size_i, size_k}] = read_data(
                path_prefix + "a_" + std::to_string(size_i) + "x" +
                    std::to_string(size_k) + ".bin",
                size_i * size_k);
        }

        if (data.b.find({size_k, size_j}) == data.b.end()) {
            data.b[{size_k, size_j}] = read_data(
                path_prefix + "b_" + std::to_string(size_k) + "x" +
                    std::to_string(size_j) + ".bin",
                size_k * size_j);
        }

        if (data.c.find({size_i, size_j, size_k}) == data.c.end()) {
            data.c[{size_i, size_j, size_k}] = read_data(
                path_prefix + "c_" + std::to_string(size_i) + "x" +
                    std::to_string(size_j) + "x" + std::to_string(size_k) + ".bin",
                size_i * size_j);
        }
    }
    return data;
}

struct BenchmarkResults {
    char const *name;
    std::map<std::tuple<int32_t, int32_t, int32_t>, double> elapsed_ms;
};

enum class Phase {
    WARMUP,
    BENCHMARK,
};

template <typename Impl>
void run_config(
    Phase phase,
    TestData const &data,
    BenchmarkConfig const &config,
    BenchmarkResults &results) {
    auto size_i = config.size_i;
    auto size_j = config.size_j;
    auto size_k = config.size_k;

    auto const &a = data.a.at({size_i, size_k});
    auto const &b = data.b.at({size_k, size_j});
    auto const &c = data.c.at({size_i, size_j, size_k});

    float *a_gpu;
    float *b_gpu;
    float *c_gpu;
    CUDA_CHECK(cudaMalloc(&a_gpu, size_i * size_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&b_gpu, size_k * size_j * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c_gpu, size_i * size_j * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        a_gpu,
        a.data(),
        size_i * size_k * sizeof(float),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(
        b_gpu,
        b.data(),
        size_k * size_j * sizeof(float),
        cudaMemcpyHostToDevice));

    size_t workspace_size = Impl::get_workspace_size(size_i, size_j, size_k);
    void *workspace_gpu = nullptr;
    if (workspace_size > 0) {
        CUDA_CHECK(cudaMalloc(&workspace_gpu, workspace_size));
        CUDA_CHECK(cudaMemset(workspace_gpu, 0, workspace_size));
    }

    void *flush_gpu = nullptr;
    CUDA_CHECK(cudaMalloc(&flush_gpu, 1024*1024*64));
    CUDA_CHECK(cudaMemset(flush_gpu, 1, 1024*1024*64));

    if (phase == Phase::BENCHMARK) {
        printf("  %6d  %6d  %6d", size_i, size_j, size_k);
    } else {
        printf("  warmup %6d  %6d  %6d", size_i, size_j, size_k);
    }

    Impl::run(size_i, size_j, size_k, a_gpu, b_gpu, c_gpu, workspace_gpu);

    std::vector<float> c_out_host(size_i * size_j);
    CUDA_CHECK(cudaMemcpy(
        c_out_host.data(),
        c_gpu,
        size_i * size_j * sizeof(float),
        cudaMemcpyDeviceToHost));

    double mse = 0.0;
    double ref_mean_square = 0.0;
    for (int32_t i = 0; i < size_i; ++i) {
        for (int32_t j = 0; j < size_j; ++j) {
            float diff = c_out_host[i * size_j + j] - c[i * size_j + j];
            mse += diff * diff;
            ref_mean_square += c[i * size_j + j] * c[i * size_j + j];
        }
    }
    mse /= size_i * size_j;
    ref_mean_square /= size_i * size_j;
    float rmse = std::sqrt(mse);
    float rel_rmse = rmse / std::sqrt(ref_mean_square);

    if (phase == Phase::BENCHMARK) {
        printf("  %8.02e", rel_rmse);
    }

    if (rel_rmse > 1e-5) {
        if (phase == Phase::BENCHMARK) {
            printf("  %9s  %7s", "-", "-");
        }
    } else {
        double target_time_ms = 40.0;
        double elapsed_ms = 0.0;
        if (phase == Phase::BENCHMARK) {
            elapsed_ms = benchmark_ms(
                target_time_ms,
                1,
                [&]() {
                    if (workspace_size > 0) {
                        CUDA_CHECK(cudaMemset(workspace_gpu, 0, workspace_size));
                    }
                    CUDA_CHECK(cudaMemset(flush_gpu, 1, 1024*1024*64));
                },
                [&]() {
                    Impl::run(size_i, size_j, size_k, a_gpu, b_gpu, c_gpu, workspace_gpu);
                });
        } else {
            elapsed_ms = benchmark_ms(
                target_time_ms,
                1,
                [&]() {
                    if (workspace_size > 0) {
                        CUDA_CHECK(cudaMemset(workspace_gpu, 0, workspace_size));
                    }
                    CUDA_CHECK(cudaMemset(flush_gpu, 1, 1024*1024*64));
                },
                [&]() {
                    Impl::run(size_i, size_j, size_k, a_gpu, b_gpu, c_gpu, workspace_gpu);
                }); 
        }

        if (phase == Phase::BENCHMARK) {
            double tflop = 2.0 * size_i * size_k * size_j * 1e-12;
            printf("  %9.02f  %7.02f", elapsed_ms, tflop / (elapsed_ms * 1e-3));

            results.elapsed_ms[{size_i, size_j, size_k}] = elapsed_ms;
        }
    }

    printf("\n");

    CUDA_CHECK(cudaFree(a_gpu));
    CUDA_CHECK(cudaFree(b_gpu));
    CUDA_CHECK(cudaFree(c_gpu));
    CUDA_CHECK(cudaFree(flush_gpu));
    if (workspace_size > 0) {
        CUDA_CHECK(cudaFree(workspace_gpu));
    }
}

template <typename Impl>
BenchmarkResults run_all_configs(
    Phase phase,
    TestData const &data,
    std::vector<BenchmarkConfig> const &configs) {
    auto results = BenchmarkResults{Impl::name};
    if (phase == Phase::WARMUP) {
        printf("warmup %s:\n\n", Impl::name);
    } else {
        printf("%s:\n\n", Impl::name);
        printf(
            "  %-6s  %-6s  %-6s  %-8s  %-9s  %-7s\n",
            "size_i",
            "size_j",
            "size_k",
            "RRMSE",
            "time (ms)",
            "TFLOP/s");
        printf(
            "  %-6s  %-6s  %-6s  %-8s  %-9s  %-7s\n",
            "------",
            "------",
            "------",
            "--------",
            "---------",
            "-------");
    }
    for (auto const &config : configs) {
        run_config<Impl>(phase, data, config, results);
    }
    printf("\n");
    return results;
}

#ifdef HAS_LAB_4_BASELINE_IMPL

struct MatmulL1Reg {
    constexpr static char const *name = "matmul_l1_reg";

    static size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
        return 0;
    }

    static void
    run(int32_t size_i,
        int32_t size_j,
        int32_t size_k,
        float const *a,
        float const *b,
        float *c,
        void *workspace) {
        matmul_l1_reg::launch_matmul_l1_reg(size_i, size_j, size_k, a, b, c);
    }
};

#endif

struct MatmulImproved {
    constexpr static char const *name = "matmul_improved";

    static size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
        return 0;
    }

    static void
    run(int32_t size_i,
        int32_t size_j,
        int32_t size_k,
        float const *a,
        float const *b,
        float *c,
        void *workspace) {
        matmul_improved::launch_matmul_improved(size_i, size_j, size_k, a, b, c);
    }
};

struct MatmulImprovedReduce {
    constexpr static char const *name = "matmul_improved_reduce";

    static size_t get_workspace_size(int32_t size_i, int32_t size_j, int32_t size_k) {
        return matmul_improved_reduce::get_workspace_size(size_i, size_j, size_k);
    }

    static void
    run(int32_t size_i,
        int32_t size_j,
        int32_t size_k,
        float const *a,
        float const *b,
        float *c,
        void *workspace) {
        matmul_improved_reduce::launch_matmul_improved_reduce(
            size_i,
            size_j,
            size_k,
            a,
            b,
            c,
            workspace);
    }
};

std::vector<BenchmarkResults> run_all_impls(
    Phase phase,
    TestData const &data,
    std::vector<BenchmarkConfig> const &configs) {
    auto results = std::vector<BenchmarkResults>{};
#ifdef HAS_LAB_4_BASELINE_IMPL
    results.push_back(run_all_configs<MatmulL1Reg>(phase, data, configs));
#endif
    results.push_back(run_all_configs<MatmulImproved>(phase, data, configs));
    results.push_back(run_all_configs<MatmulImprovedReduce>(phase, data, configs));
    return results;
}

void write_json_results(
    std::string const &path,
    std::vector<BenchmarkResults> const &results) {
    auto file = std::ofstream(path);
    file << "{\n";
    for (int32_t i = 0; i < results.size(); ++i) {
        auto const &result = results.at(i);
        file << "  \"" << result.name << "\": [\n";
        int32_t j = 0;
        for (auto const &[config, elapsed_ms] : result.elapsed_ms) {
            auto [size_i, size_j, size_k] = config;
            double tflop = 2.0 * size_i * size_k * size_j * 1e-12;
            double tflop_per_sec = tflop / (elapsed_ms * 1e-3);
            file << "    {\n";
            file << "      \"size_i\": " << size_i << ",\n";
            file << "      \"size_j\": " << size_j << ",\n";
            file << "      \"size_k\": " << size_k << ",\n";
            file << "      \"elapsed_ms\": " << elapsed_ms << ",\n";
            file << "      \"tflop_per_sec\": " << tflop_per_sec << "\n";
            file << "    }";
            if (j + 1 < result.elapsed_ms.size()) {
                file << ",";
            }
            file << "\n";
            ++j;
        }
        file << "  ]";
        if (i + 1 < results.size()) {
            file << ",";
        }
        file << "\n";
    }
    file << "}\n";
}

int main(int argc, char **argv) {
    std::string test_data_dir = ".";


    auto configs = std::vector<BenchmarkConfig>{
        {3072, 3072, 3072},
        {512, 3072, 3072},
        {256, 3072, 3072},
        {128, 3072, 3072},
        {64, 3072, 3072},
        {32, 3072, 3072},
        {16, 3072, 3072},
        {1, 3072, 3072},
        {256, 256, 256},
        {256, 256, 1024},
        {256, 256, 8192},
        {128, 128, 32768},
    };
    auto data = read_test_data(test_data_dir, configs);
    run_all_impls(Phase::WARMUP, data, configs);
    auto results = run_all_impls(Phase::BENCHMARK, data, configs);

    for (int32_t j = 1; j < results.size(); ++j) {
        for (int32_t i = j; i > 0;) {
            --i;
            auto const &first = results.at(i);
            auto const &second = results.at(j);
            printf("\nspeedups %s -> %s:\n\n", first.name, second.name);
            printf("  %-6s  %-6s  %-6s  %-7s\n", "size_i", "size_j", "size_k", "speedup");
            printf("  %-6s  %-6s  %-6s  %-7s\n", "------", "------", "------", "-------");
            for (auto const &config : configs) {
                auto size_i = config.size_i;
                auto size_j = config.size_j;
                auto size_k = config.size_k;
                printf("  %6d  %6d  %6d", size_i, size_j, size_k);
                auto it_first = first.elapsed_ms.find({size_i, size_j, size_k});
                auto it_second = second.elapsed_ms.find({size_i, size_j, size_k});
                if (it_first != first.elapsed_ms.end() &&
                    it_second != second.elapsed_ms.end()) {
                    printf("  %6.02fx", it_first->second / it_second->second);
                } else {
                    printf("  %7s", "-");
                }
                printf("\n");
            }
        }
    }

    write_json_results("out/results.json", results);

    return 0;
}
