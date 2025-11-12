#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <vector>
#include <stdexcept>
#include <cstring>
#include <iostream>


class Tensor {
private:
    std::vector<float> data_;
    int batch_;
    int channels_;
    int height_;
    int width_;

public:
    Tensor(int batch, int channels, int height, int width)
        : batch_(batch), channels_(channels), height_(height), width_(width) {
        data_.resize(batch * channels * height * width, 0.0f);
    }

    Tensor() : batch_(0), channels_(0), height_(0), width_(0) {}


    int batch() const { return batch_; }
    int channels() const { return channels_; }
    int height() const { return height_; }
    int width() const { return width_; }
    size_t size() const { return data_.size(); }

    float& at(int b, int c, int h, int w) {
        int index = ((b * channels_ + c) * height_ + h) * width_ + w;
        if (index < 0 || index >= static_cast<int>(data_.size())) {
            throw std::out_of_range("Tensor index out of range");
        }
        return data_[index];
    }

    const float& at(int b, int c, int h, int w) const {
        int index = ((b * channels_ + c) * height_ + h) * width_ + w;
        if (index < 0 || index >= static_cast<int>(data_.size())) {
            throw std::out_of_range("Tensor index out of range");
        }
        return data_[index];
    }

    float* data() { return data_.data(); }
    const float* data() const { return data_.data(); }
    void fill(float value) {
        std::fill(data_.begin(), data_.end(), value);
    }

    void random_fill(float min_val = -1.0f, float max_val = 1.0f) {
        for (auto& val : data_) {
            val = min_val + static_cast<float>(rand()) / 
                  (static_cast<float>(RAND_MAX / (max_val - min_val)));
        }
    }

    void print_info() const {
        std::cout << "Tensor shape: [" << batch_ << ", " << channels_ 
                  << ", " << height_ << ", " << width_ << "]" << std::endl;
        std::cout << "Total elements: " << data_.size() << std::endl;
    }

//debug
    void print_slice(int b, int c) const {
        std::cout << "Tensor[" << b << "][" << c << "]:" << std::endl;
        for (int h = 0; h < height_; ++h) {
            for (int w = 0; w < width_; ++w) {
                std::cout << at(b, c, h, w) << " ";
            }
            std::cout << std::endl;
        }
    }
};


void conv2d_serial(const Tensor& input, const Tensor& kernel, Tensor& output,
                   int stride = 1, int padding = 0);


void conv2d_openmp(const Tensor& input, const Tensor& kernel, Tensor& output,
                   int stride = 1, int padding = 0);


inline int calc_output_dim(int input_dim, int kernel_dim, int stride, int padding) {
    return (input_dim + 2 * padding - kernel_dim) / stride + 1;
}

#endif // TENSOR_HPP
