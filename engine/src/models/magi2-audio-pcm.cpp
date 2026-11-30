// SPDX-License-Identifier: Apache-2.0
#include "magi2-audio-pcm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace llama_magi2 {
namespace {

using complex = std::complex<double>;
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr std::size_t input_per_latent = 2048;
constexpr std::size_t output_per_latent = 1764;

struct lengths {
    std::size_t n = 0;
    std::size_t m = 0;
    std::size_t work = 0; // one of two equally-sized complex workspaces
};

bool power_of_two(std::size_t n) noexcept {
    return n && !(n & (n - 1));
}

// Non-power-of-two DFT length n uses a Bluestein convolution padded to
// the smallest power of two >= 2*n-1. A power-of-two DFT needs only n.
std::size_t fft_workspace(std::size_t n) noexcept {
    if (power_of_two(n)) { return n; }
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (!n || n > max/2) { return 0; }
    const std::size_t convolution = 2*n-1;
    std::size_t p = 1;
    while (p < convolution) {
        if (p > max/2) { return 0; }
        p *= 2;
    }
    return p;
}

bool make_lengths(std::size_t frames, lengths & sizes) noexcept {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    // Bound quadratic chirp phase arithmetic to exact uint64_t multiples,
    // and verify even the byte-size products before exposing the plan.
    if (!frames || frames > std::numeric_limits<uint32_t>::max()/input_per_latent ||
            frames > max/(2*input_per_latent*sizeof(float)) ||
            frames > max/(2*output_per_latent*sizeof(float))) { return false; }
    sizes.n = input_per_latent*frames;
    sizes.m = output_per_latent*frames;
    const auto pn = fft_workspace(sizes.n);
    const auto pm = fft_workspace(sizes.m);
    if (!pn || !pm) { return false; }
    sizes.work = std::max(pn, pm);
    return sizes.work <= max/(2*sizeof(complex));
}

// Checked byte extents above, reject aliasing without relational comparison
// of pointers into different allocations.
bool overlap(const void * a, std::size_t a_bytes, const void * b, std::size_t b_bytes) noexcept {
    const auto pa = reinterpret_cast<std::uintptr_t>(a);
    const auto pb = reinterpret_cast<std::uintptr_t>(b);
    return pa <= pb ? pb-pa < a_bytes : pa-pb < b_bytes;
}

// In-place radix-2 Cooley-Tukey FFT. The inverse uses 1/n normalization.
// Twiddles need only one sin/cos pair per stage, not per butterfly.
void radix2(complex * a, std::size_t n, bool inverse) noexcept {
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n/2;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) { std::swap(a[i], a[j]); }
    }
    for (std::size_t len = 2; len <= n; ) {
        const double angle = (inverse ? 2.0 : -2.0)*pi/double(len);
        const complex step(std::cos(angle), std::sin(angle));
        for (std::size_t pos = 0; pos < n; pos += len) {
            complex phase(1.0, 0.0);
            for (std::size_t j = 0; j < len/2; ++j) {
                const complex u = a[pos+j];
                const complex v = a[pos+j+len/2]*phase;
                a[pos+j] = u+v;
                a[pos+j+len/2] = u-v;
                phase *= step;
            }
        }
        if (len == n) { break; }
        len *= 2;
    }
    if (inverse) {
        const double scale = 1.0/double(n);
        for (std::size_t i = 0; i < n; ++i) { a[i] *= scale; }
    }
}

// Reduce the quadratic phase modulo 2*n in integers, to avoid large
// floating-point arguments to sin/cos and loss of phase at long clip lengths.
complex chirp(std::size_t i, std::size_t n, bool inverse) noexcept {
    const uint64_t x = uint64_t(i);
    const auto r = (x*x)%(2*uint64_t(n));
    const double angle = (inverse ? 1.0 : -1.0)*pi*double(r)/double(n);
    return { std::cos(angle), std::sin(angle) };
}

// Arbitrary-length DFT using Bluestein's chirp-z convolution
// (no interpolation and no additional per-transform allocations):
// exp(s*i*2*pi*j*k/n) = chirp(j)*chirp(k)*conj(chirp(j-k)).
// Input/output are the first n elements of a; b is caller-owned scratch.
void transform(complex * a, complex * b, std::size_t n, bool inverse) noexcept {
    if (power_of_two(n)) {
        radix2(a, n, inverse);
        return;
    }
    const auto p = fft_workspace(n);
    std::fill(a+n, a+p, complex{});
    std::fill(b, b+p, complex{});
    for (std::size_t i = 0; i < n; ++i) {
        const auto c = chirp(i, n, inverse);
        a[i] *= c;
        b[i] = std::conj(c);
        if (i) { b[p-i] = b[i]; }
    }
    radix2(a, p, false);
    radix2(b, p, false);
    for (std::size_t i = 0; i < p; ++i) { a[i] *= b[i]; }
    radix2(a, p, true);
    const double scale = inverse ? 1.0/double(n) : 1.0;
    for (std::size_t i = 0; i < n; ++i) { a[i] *= chirp(i,n,inverse)*scale; }
}

} // namespace

std::size_t magi2_audio_resample_scratch_elements(std::size_t latent_frames) noexcept {
    lengths sizes;
    return make_lengths(latent_frames, sizes) ? 2*sizes.work : 0;
}

bool magi2_audio_resample_pcm(const float * planar, std::size_t planar_elements,
        std::size_t latent_frames, complex * scratch, std::size_t scratch_elements,
        float * stereo, std::size_t stereo_elements) noexcept {
    lengths sizes;
    if (!make_lengths(latent_frames,sizes) || !planar || !scratch || !stereo ||
            planar_elements != 2*sizes.n || stereo_elements != 2*sizes.m ||
            scratch_elements < 2*sizes.work) { return false; }

    const auto input_bytes = 2*sizes.n*sizeof(float);
    const auto output_bytes = 2*sizes.m*sizeof(float);
    const auto work_bytes = 2*sizes.work*sizeof(complex);
    if (overlap(planar,input_bytes,stereo,output_bytes) ||
            overlap(planar,input_bytes,scratch,work_bytes) ||
            overlap(stereo,output_bytes,scratch,work_bytes)) { return false; }

    for (std::size_t i = 0; i < planar_elements; ++i) {
        if (!std::isfinite(planar[i])) { return false; }
    }

    auto * a = scratch;
    auto * b = scratch+sizes.work;
    for (std::size_t c = 0; c < 2; ++c) {
        for (std::size_t i = 0; i < sizes.n; ++i) { a[i] = complex(planar[c*sizes.n+i],0.0); }
        transform(a,b,sizes.n,false);

        // SciPy's real-signal downsample keeps rfft bins 0..m/2.
        // Both +/-m/2 original bins coalesce into the single output
        // Nyquist bin when m is even, so it contains 2*Re(X[m/2]).
        // m<n and both lengths are even. Fill the redundant negative
        // spectrum in place from the retained positive bins.
        a[0] = complex(a[0].real(),0.0);
        a[sizes.m/2] = complex(2.0*a[sizes.m/2].real(),0.0);
        for (std::size_t k = 1; k < sizes.m/2; ++k) { a[sizes.m-k] = std::conj(a[k]); }
        transform(a,b,sizes.m,true);

        // The inverse FFT is normalized by m. Match scipy.signal.resample's
        // additional m/n factor (DC, phase and retained amplitudes preserved).
        const double scale = double(sizes.m)/double(sizes.n);
        for (std::size_t i = 0; i < sizes.m; ++i) {
            const double value = a[i].real()*scale;
            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max()) { return false; }
            stereo[2*i+c] = float(value);
        }
    }
    return true;
}

} // namespace llama_magi2
