/*
    webgpu.cpp -- instantiates the drjit.webgpu.* namespace

    Dr.Jit: A Just-In-Time-Compiler for Differentiable Rendering
    Copyright 2022, Realistic Graphics Lab, EPFL.

    All rights reserved. Use of this source code is governed by a
    BSD-style license that can be found in the LICENSE.txt file.
*/

#include "webgpu.h"
#include "random.h"
#include <drjit/autodiff.h>

#if defined(DRJIT_ENABLE_WEBGPU)

// WGSL has neither 8 bit integers nor double precision arithmetic, and half
// precision is optional. The functions below therefore only bind a subset of
// the types covered by dr::bind_all().

template <typename T> static void bind_arrays(ArrayBinding &b) {
    dr::bind_array<dr::mask_t<T>>(b);
    dr::bind_array<dr::int32_array_t<T>>(b);
    dr::bind_array<dr::uint32_array_t<T>>(b);
    dr::bind_array<dr::int64_array_t<T>>(b);
    dr::bind_array<dr::uint64_array_t<T>>(b);
    dr::bind_array<T>(b);
}

/// ``Entry`` is either an array or, for matrices of vectors, a vector
template <typename Entry, size_t N> static void bind_matrices(ArrayBinding &b) {
    using Row = dr::Array<Entry, N>;
    using MaskRow = dr::mask_t<dr::Array<dr::mask_t<Entry>, N>>;

    if constexpr (dr::depth_v<Entry> > 1) {
        dr::bind_array<MaskRow>(b);
        dr::bind_array<Row>(b);
    }

    dr::bind_array<dr::mask_t<dr::Array<MaskRow, N>>>(b);
    dr::bind_array<dr::Array<Row, N>>(b);
    dr::bind_array<dr::Matrix<Entry, N>>(b);
}

template <typename T> static void bind_types(nb::module_ &m) {
    ArrayBinding b;

    bind_arrays<T>(b);
    bind_arrays<dr::Array<T, 0>>(b);
    bind_arrays<dr::Array<T, 1>>(b);
    bind_arrays<dr::Array<T, 2>>(b);
    bind_arrays<dr::Array<T, 3>>(b);
    bind_arrays<dr::Array<T, 4>>(b);
    bind_arrays<dr::DynamicArray<T>>(b);

    bind_matrices<T, 2>(b);
    bind_matrices<T, 3>(b);
    bind_matrices<T, 4>(b);
    bind_matrices<dr::Array<T, 1>, 4>(b);
    bind_matrices<dr::Array<T, 3>, 4>(b);
    bind_matrices<dr::Array<T, 4>, 3>(b);
    bind_matrices<dr::Array<T, 4>, 4>(b);

    dr::bind_array<dr::Complex<T>>(b);
    dr::bind_array<dr::Quaternion<T>>(b);

    dr::bind_array<dr::Tensor<dr::mask_t<T>>>(b);
    dr::bind_array<dr::Tensor<dr::int32_array_t<T>>>(b);
    dr::bind_array<dr::Tensor<dr::uint32_array_t<T>>>(b);
    dr::bind_array<dr::Tensor<dr::int64_array_t<T>>>(b);
    dr::bind_array<dr::Tensor<dr::uint64_array_t<T>>>(b);
    dr::bind_array<dr::Tensor<T>>(b);

    bind_rng<T, /*AllPrecisions=*/false>(m);

    m.attr("Float32") = m.attr("Float");
    m.attr("Int32") = m.attr("Int");
    m.attr("UInt32") = m.attr("UInt");
}

void export_webgpu(nb::module_ &m) { bind_types<dr::WebGPUArray<float>>(m); }
void export_webgpu_ad(nb::module_ &m) { bind_types<dr::WebGPUDiffArray<float>>(m); }

#endif
