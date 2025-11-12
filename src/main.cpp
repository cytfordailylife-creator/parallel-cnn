#include "tensor.hpp"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <ctime>
#include <cmath>

#ifdef USE_OPENMP
#include <omp.h>
#endif

// Timing utility
class Timer {
private:
    std::chrono::high_resolution_clock::time_point start_time;
    
public:
    void start() {
        start_time = std::chrono::high_resolution_clock::now();
    }
    
    double elapsed_ms() {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
            end_time - start_time);
        return duration.count() / 1000.0;
    }
};

// Test function for two consecutive convolution layers
void test_two_layer_conv() {
    std::cout << "=== Testing Two-Layer Convolution ===" << std::endl;
    std::cout << std::endl;
    
    // Layer 1 configuration
    int batch = 1;
    int in_channels_1 = 3;      // RGB input
    int in_height = 128;        // Larger input for better parallelization
    int in_width = 128;
    int out_channels_1 = 32;    // More output channels
    int kernel_size_1 = 3;
    int stride_1 = 1;
    int padding_1 = 1;
    
    // Layer 2 configuration
    int out_channels_2 = 64;    // More output channels
    int kernel_size_2 = 3;
    int stride_2 = 1;
    int padding_2 = 1;
    
    std::cout << "Configuration:" << std::endl;
    std::cout << "  Input: [" << batch << ", " << in_channels_1 << ", " 
              << in_height << ", " << in_width << "]" << std::endl;
    std::cout << "  Layer 1: " << in_channels_1 << " -> " << out_channels_1 
              << " channels, kernel=" << kernel_size_1 << "x" << kernel_size_1 << std::endl;
    std::cout << "  Layer 2: " << out_channels_1 << " -> " << out_channels_2 
              << " channels, kernel=" << kernel_size_2 << "x" << kernel_size_2 << std::endl;
    
#ifdef USE_OPENMP
    int num_threads = omp_get_max_threads();
    std::cout << "  OpenMP threads: " << num_threads << std::endl;
#else
    std::cout << "  OpenMP: Not enabled" << std::endl;
#endif
    std::cout << std::endl;
    
    // Create input tensor
    Tensor input(batch, in_channels_1, in_height, in_width);
    input.random_fill(-1.0f, 1.0f);
    
    // Create Layer 1 kernel and output
    Tensor kernel1(out_channels_1, in_channels_1, kernel_size_1, kernel_size_1);
    kernel1.random_fill(-0.5f, 0.5f);
    
    int out_height_1 = calc_output_dim(in_height, kernel_size_1, stride_1, padding_1);
    int out_width_1 = calc_output_dim(in_width, kernel_size_1, stride_1, padding_1);
    Tensor output1_serial(batch, out_channels_1, out_height_1, out_width_1);
    Tensor output1_openmp(batch, out_channels_1, out_height_1, out_width_1);
    
    // Create Layer 2 kernel and output
    Tensor kernel2(out_channels_2, out_channels_1, kernel_size_2, kernel_size_2);
    kernel2.random_fill(-0.5f, 0.5f);
    
    int out_height_2 = calc_output_dim(out_height_1, kernel_size_2, stride_2, padding_2);
    int out_width_2 = calc_output_dim(out_width_1, kernel_size_2, stride_2, padding_2);
    Tensor output2_serial(batch, out_channels_2, out_height_2, out_width_2);
    Tensor output2_openmp(batch, out_channels_2, out_height_2, out_width_2);
    
    Timer timer;
    
    // ===== Serial Implementation =====
    std::cout << "Running Serial Implementation..." << std::endl;
    
    timer.start();
    conv2d_serial(input, kernel1, output1_serial, stride_1, padding_1);
    double time_layer1_serial = timer.elapsed_ms();
    
    timer.start();
    conv2d_serial(output1_serial, kernel2, output2_serial, stride_2, padding_2);
    double time_layer2_serial = timer.elapsed_ms();
    
    double total_time_serial = time_layer1_serial + time_layer2_serial;
    
    std::cout << "  Layer 1 time: " << std::fixed << std::setprecision(3) 
              << time_layer1_serial << " ms" << std::endl;
    std::cout << "  Layer 2 time: " << std::fixed << std::setprecision(3) 
              << time_layer2_serial << " ms" << std::endl;
    std::cout << "  Total time:   " << std::fixed << std::setprecision(3) 
              << total_time_serial << " ms" << std::endl;
    std::cout << std::endl;
    
    // ===== OpenMP Implementation =====
    std::cout << "Running OpenMP Parallel Implementation..." << std::endl;
    
    timer.start();
    conv2d_openmp(input, kernel1, output1_openmp, stride_1, padding_1);
    double time_layer1_openmp = timer.elapsed_ms();
    
    timer.start();
    conv2d_openmp(output1_openmp, kernel2, output2_openmp, stride_2, padding_2);
    double time_layer2_openmp = timer.elapsed_ms();
    
    double total_time_openmp = time_layer1_openmp + time_layer2_openmp;
    
    std::cout << "  Layer 1 time: " << std::fixed << std::setprecision(3) 
              << time_layer1_openmp << " ms" << std::endl;
    std::cout << "  Layer 2 time: " << std::fixed << std::setprecision(3) 
              << time_layer2_openmp << " ms" << std::endl;
    std::cout << "  Total time:   " << std::fixed << std::setprecision(3) 
              << total_time_openmp << " ms" << std::endl;
    std::cout << std::endl;
    
    // ===== Performance Comparison =====
    std::cout << "========================================" << std::endl;
    std::cout << "Performance Analysis:" << std::endl;
    std::cout << "========================================" << std::endl;
    
    double speedup_layer1 = time_layer1_serial / time_layer1_openmp;
    double speedup_layer2 = time_layer2_serial / time_layer2_openmp;
    double speedup_total = total_time_serial / total_time_openmp;
    
    std::cout << "Layer 1 Speedup: " << std::fixed << std::setprecision(2) 
              << speedup_layer1 << "x" << std::endl;
    std::cout << "Layer 2 Speedup: " << std::fixed << std::setprecision(2) 
              << speedup_layer2 << "x" << std::endl;
    std::cout << "Total Speedup:   " << std::fixed << std::setprecision(2) 
              << speedup_total << "x" << std::endl;
    std::cout << std::endl;
    
    // ===== Verify Correctness =====
    std::cout << "Verifying correctness..." << std::endl;
    
    // Compare outputs
    float max_diff = 0.0f;
    float avg_diff = 0.0f;
    int total_elements = 0;
    
    for (int c = 0; c < output2_serial.channels(); ++c) {
        for (int h = 0; h < output2_serial.height(); ++h) {
            for (int w = 0; w < output2_serial.width(); ++w) {
                float diff = std::abs(output2_serial.at(0, c, h, w) - 
                                     output2_openmp.at(0, c, h, w));
                max_diff = std::max(max_diff, diff);
                avg_diff += diff;
                total_elements++;
            }
        }
    }
    avg_diff /= total_elements;
    
    std::cout << "  Max difference: " << std::scientific << std::setprecision(6) 
              << max_diff << std::endl;
    std::cout << "  Avg difference: " << std::scientific << std::setprecision(6) 
              << avg_diff << std::endl;
    
    if (max_diff < 1e-4) {
        std::cout << "  ✓ Results match! (within tolerance)" << std::endl;
    } else {
        std::cout << "  ✗ Warning: Results differ significantly!" << std::endl;
    }
    std::cout << std::endl;
    
    // ===== Output Statistics =====
    std::cout << "Output Statistics (Serial):" << std::endl;
    std::cout << "  Layer 1 output shape: [" << output1_serial.batch() << ", " 
              << output1_serial.channels() << ", " << output1_serial.height() << ", " 
              << output1_serial.width() << "]" << std::endl;
    std::cout << "  Layer 2 output shape: [" << output2_serial.batch() << ", " 
              << output2_serial.channels() << ", " << output2_serial.height() << ", " 
              << output2_serial.width() << "]" << std::endl;
    
    // Calculate and print some statistics
    float sum = 0.0f;
    float min_val = output2_serial.at(0, 0, 0, 0);
    float max_val = output2_serial.at(0, 0, 0, 0);
    
    for (int c = 0; c < output2_serial.channels(); ++c) {
        for (int h = 0; h < output2_serial.height(); ++h) {
            for (int w = 0; w < output2_serial.width(); ++w) {
                float val = output2_serial.at(0, c, h, w);
                sum += val;
                min_val = std::min(min_val, val);
                max_val = std::max(max_val, val);
            }
        }
    }
    
    float mean = sum / output2_serial.size();
    
    std::cout << "  Final output min:  " << std::fixed << std::setprecision(3) 
              << min_val << std::endl;
    std::cout << "  Final output max:  " << std::fixed << std::setprecision(3) 
              << max_val << std::endl;
    std::cout << "  Final output mean: " << std::fixed << std::setprecision(3) 
              << mean << std::endl;
    std::cout << std::endl;
}

int main() {
    // Seed random number generator
    std::srand(static_cast<unsigned int>(std::time(nullptr)));
    
    std::cout << "========================================" << std::endl;
    std::cout << "  Parallel CNN Project - Two Layer Test" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;
    
    try {
        test_two_layer_conv();
        
        std::cout << "========================================" << std::endl;
        std::cout << "Test completed successfully!" << std::endl;
        std::cout << "========================================" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
