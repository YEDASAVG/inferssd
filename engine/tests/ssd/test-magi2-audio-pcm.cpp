// SPDX-License-Identifier: Apache-2.0
#include "../../src/models/magi2-audio-pcm.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
constexpr double pi = 3.141592653589793238462643383279502884;

void require(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr,"test-magi2-audio-pcm: %s\n",what); std::exit(1); }
}

void check_samples(std::size_t frames) {
    const std::size_t n = 2048*frames;
    const std::size_t m = 1764*frames;
    const auto workspace = llama_magi2::magi2_audio_resample_scratch_elements(frames);
    require(workspace >= 2*n, "scratch size");
    std::vector<float> input(2*n), output(2*m);
    std::vector<std::complex<double>> scratch(workspace);

    // Periodic analytic stereo oracle. Frequencies are integer bins in the
    // original FFT; DC and retained tones preserve phase and amplitude.
    // A cosine exactly at output Nyquist maps to (-1)^sample, but its
    // sine quadrature vanishes. Higher bins, including original Nyquist,
    // are dropped rather than aliased. Channels differ deliberately.
    for (std::size_t i = 0; i < n; ++i) {
        const double t = 2*pi*double(i)/double(n);
        const double ny = double(m/2)*t;
        input[i] = float(0.25 + 0.4*std::cos(3*t) - 0.2*std::sin(16*t) +
                0.1*std::cos(ny) + 0.25*std::sin(ny) +
                0.3*std::cos(ny+t) + (i%2 ? -0.17 : 0.17));
        input[n+i] = float(-0.125 + 0.3*std::sin(11*t) + 0.45*std::cos(17*t) -
                0.2*std::cos(ny) + 0.12*std::sin(ny) + 0.11*std::cos(ny+5*t));
    }
    require(llama_magi2::magi2_audio_resample_pcm(input.data(),input.size(),frames,
                scratch.data(),scratch.size(),output.data(),output.size()), "official FFT resample");
    double max_error = 0;
    for (std::size_t i = 0; i < m; ++i) {
        const double t = 2*pi*double(i)/double(m);
        const double ny = i%2 ? -1.0 : 1.0;
        const double left = 0.25 + 0.4*std::cos(3*t) - 0.2*std::sin(16*t) + 0.1*ny;
        const double right = -0.125 + 0.3*std::sin(11*t) + 0.45*std::cos(17*t) - 0.2*ny;
        for (std::size_t c = 0; c < 2; ++c) {
            const auto expected = c ? right : left;
            const auto got = output[2*i+c];
            const double error = std::abs(double(got)-expected);
            if (!std::isfinite(got) || error > 2e-6) {
                std::fprintf(stderr,"frame %zu channel %zu: %.9g vs %.9g (error %.9g)\n",
                        i,c,got,expected,error); std::exit(1);
            }
            if (error > max_error) { max_error = error; }
        }
    }
    std::printf("audio FFT resample %zu->%zu stereo, max error %.9g, scratch %zu bytes\n",
            n,m,max_error,scratch.size()*sizeof(scratch[0]));

    require(!llama_magi2::magi2_audio_resample_pcm(input.data(),input.size(),frames,
                scratch.data(),scratch.size()-1,output.data(),output.size()), "short scratch accepted");
    require(!llama_magi2::magi2_audio_resample_pcm(input.data(),input.size()-1,frames,
                scratch.data(),scratch.size(),output.data(),output.size()), "short input accepted");
    require(!llama_magi2::magi2_audio_resample_pcm(input.data(),input.size(),frames,
                scratch.data(),scratch.size(),output.data(),output.size()-1), "short output accepted");
    require(!llama_magi2::magi2_audio_resample_pcm(input.data(),input.size(),frames,
                scratch.data(),scratch.size(),input.data(),output.size()), "overlapping spans accepted");

    input.back() = std::numeric_limits<float>::quiet_NaN();
    require(!llama_magi2::magi2_audio_resample_pcm(input.data(),input.size(),frames,
                scratch.data(),scratch.size(),output.data(),output.size()), "nonfinite input accepted");
}
} // namespace

int main() {
    require(llama_magi2::magi2_audio_resample_scratch_elements(0) == 0, "zero frame count accepted");
    require(llama_magi2::magi2_audio_resample_scratch_elements(
                std::numeric_limits<std::size_t>::max()) == 0, "overflow accepted");
    require(llama_magi2::magi2_audio_resample_scratch_elements(250) == 2*1048576,
            "10 s clip scratch plan");
    // L=1 exercises radix-2 forward + arbitrary-length inverse.
    // L=3 also requires an arbitrary-length forward FFT.
    check_samples(1);
    check_samples(3);
    return 0;
}
