#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

inline float llama_layer_split_fraction(int layer, int first, int count, int repeated) {

    if (layer >= repeated) return std::nextafter(1.0f, 0.0f);
    return float(layer - first) / std::max(1, std::min(count, repeated - first));
}
