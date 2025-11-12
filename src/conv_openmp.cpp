#include "tensor.hpp"
#include <omp.h>
#include <stdexcept>
#include <algorithm>

/**
 * @brief Optimized OpenMP parallel implementation of 2D convolution
 * @param input  [batch, in_channels, in_height, in_width]
 * @param kernel [out_channels, in_channels, kernel_h, kernel_w]
 * @param output [batch, out_channels, out_height, out_width]
 * @param stride stride for both height and width
 * @param padding same padding for all sides
 */
void conv2d_openmp(const Tensor& input, const Tensor& kernel, Tensor& output,
                   int stride, int padding) {
    // 1. 取形状
    int batch       = input.batch();
    int in_channels = input.channels();
    int in_height   = input.height();
    int in_width    = input.width();

    int out_channels = kernel.batch();
    int kernel_h     = kernel.height();
    int kernel_w     = kernel.width();

    int out_height   = output.height();
    int out_width    = output.width();

    // 2. 检查通道是否匹配
    if (kernel.channels() != in_channels) {
        throw std::runtime_error("Kernel channels must match input channels");
    }

    // 3. 先清零输出
    output.fill(0.0f);

    // 4. 获取直接指针访问，避免频繁调用at()
    const float* input_data = input.data();
    const float* kernel_data = kernel.data();
    float* output_data = output.data();

    // 5. 设置合理的线程数（避免过多线程开销）
#ifdef USE_OPENMP
    int num_threads = std::min(8, omp_get_max_threads());
    omp_set_num_threads(num_threads);
#endif

    // 6. 并行化：只在输出通道维度并行（避免collapse问题）
    //    使用动态调度以平衡负载
#ifdef USE_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int oc = 0; oc < out_channels; ++oc) {
        for (int b = 0; b < batch; ++b) {
            for (int oh = 0; oh < out_height; ++oh) {
                for (int ow = 0; ow < out_width; ++ow) {
                    
                    float sum = 0.0f;
                    
                    // 内层循环：卷积计算
                    for (int ic = 0; ic < in_channels; ++ic) {
                        for (int kh = 0; kh < kernel_h; ++kh) {
                            for (int kw = 0; kw < kernel_w; ++kw) {
                                
                                int ih = oh * stride - padding + kh;
                                int iw = ow * stride - padding + kw;
                                
                                if (ih >= 0 && ih < in_height &&
                                    iw >= 0 && iw < in_width) {
                                    
                                    // 直接使用指针访问，避免函数调用开销
                                    int input_idx = ((b * in_channels + ic) * in_height + ih) * in_width + iw;
                                    int kernel_idx = ((oc * in_channels + ic) * kernel_h + kh) * kernel_w + kw;
                                    
                                    sum += input_data[input_idx] * kernel_data[kernel_idx];
                                }
                            }
                        }
                    }
                    
                    // 写回输出
                    int output_idx = ((b * out_channels + oc) * out_height + oh) * out_width + ow;
                    output_data[output_idx] = sum;
                }
            }
        }
    }
}
