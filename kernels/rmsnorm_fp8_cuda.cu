#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int Threads = 256;

__global__ void residual_rms_fp8(
    const __nv_bfloat16* x, const __nv_bfloat16* residual, const __nv_bfloat16* weight,
    __nv_bfloat16* merged, std::uint8_t* quant, float* scales, int width, float eps) {
  extern __shared__ float values[];
  __shared__ float reduced[Threads];
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int start = row * width;
  float energy = 0.0f;
  for (int i = lane; i < width; i += Threads) {
    const float z = __bfloat162float(x[start + i]) + __bfloat162float(residual[start + i]);
    values[i] = z;
    merged[start + i] = __float2bfloat16(z);
    energy += z * z;
  }
  reduced[lane] = energy;
  __syncthreads();
  for (int k = Threads / 2; k; k /= 2) {
    if (lane < k) reduced[lane] += reduced[lane + k];
    __syncthreads();
  }
  const float inverse_rms = rsqrtf(reduced[0] / width + eps);
  __syncthreads();
  float maximum = 0.0f;
  for (int i = lane; i < width; i += Threads) {
    const float y = values[i] * inverse_rms * __bfloat162float(weight[i]);
    values[i] = __bfloat162float(__float2bfloat16(y));
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  reduced[lane] = maximum;
  __syncthreads();
  for (int k = Threads / 2; k; k /= 2) {
    if (lane < k) reduced[lane] = fmaxf(reduced[lane], reduced[lane + k]);
    __syncthreads();
  }
  const float scale = fmaxf(reduced[0] / 448.0f, 1.1754943508222875e-38f);
  if (lane == 0) scales[row] = scale;
  for (int i = lane; i < width; i += Threads) {
    quant[start + i] = __nv_cvt_float_to_fp8(values[i] / scale, __NV_SATFINITE, __NV_E4M3);
  }
}
}  // namespace

extern "C" int launch_residual_rms_fp8(
    const void* x, const void* residual, const void* weight, void* merged,
    void* quant, void* scale, int rows, int width, float eps, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  residual_rms_fp8<<<rows, Threads, width * sizeof(float), stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(residual),
      static_cast<const __nv_bfloat16*>(weight), static_cast<__nv_bfloat16*>(merged),
      static_cast<std::uint8_t*>(quant), static_cast<float*>(scale), width, eps);
  return cudaGetLastError();
}
