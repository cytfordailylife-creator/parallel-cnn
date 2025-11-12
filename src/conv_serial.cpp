#include "tensor.hpp"
#include <algorithm>
#include <cmath>

/**
 * @brief Serial implementation of 2D convolution
 * @param input Input tensor [batch, in_channels, in_height, in_width]
 * @param kernel Kernel tensor [out_channels, in_channels, kernel_h, kernel_w]
 * @param output Output tensor [batch, out_channels, out_height, out_width]
 * @param stride Stride for convolution
 * @param padding Padding size
 */
void conv2d_serial(const Tensor& input, const Tensor& kernel, Tensor& output,
                   int stride, int padding) {
    
    int batch = input.batch();
    int in_channels = input.channels();
    int in_height = input.height();
    int in_width = input.width();
    
    int out_channels = kernel.batch();  // kernel's batch dim = output channels
    int kernel_h = kernel.height();
    int kernel_w = kernel.width();
    
    int out_height = output.height();
    int out_width = output.width();
    
    // Verify dimensions
    if (kernel.channels() != in_channels) {
        throw std::runtime_error("Kernel channels must match input channels");
    }
    
    // Initialize output to zero
    output.fill(0.0f);
    
    // Perform convolution
    for (int b = 0; b < batch; ++b) {
        for (int oc = 0; oc < out_channels; ++oc) {
            for (int oh = 0; oh < out_height; ++oh) {
                for (int ow = 0; ow < out_width; ++ow) {
                    
                    float sum = 0.0f;
                    
                    // Convolve over all input channels
                    for (int ic = 0; ic < in_channels; ++ic) {
                        for (int kh = 0; kh < kernel_h; ++kh) {
                            for (int kw = 0; kw < kernel_w; ++kw) {
                                
                                // Calculate input position
                                int ih = oh * stride - padding + kh;
                                int iw = ow * stride - padding + kw;
                                
                                // Check bounds (zero padding)
                                if (ih >= 0 && ih < in_height && 
                                    iw >= 0 && iw < in_width) {
                                    
                                    sum += input.at(b, ic, ih, iw) * 
                                           kernel.at(oc, ic, kh, kw);
                                }
                            }
                        }
                    }
                    
                    output.at(b, oc, oh, ow) = sum;
                }
            }
        }
    }
}
