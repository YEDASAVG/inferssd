// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <complex>
#include <cstddef>

namespace llama_magi2 {

// Official MAGI-2 calls scipy.signal.resample on the decoded stereo waveform,
// with output length int(input_length * 441/512). One audio latent produces
// 2048 decoder samples per channel, then 1764 samples at 44100 Hz.
//
// Size of caller-owned scratch in std::complex<double> elements (not bytes).
// Returns zero for an invalid/unsupported or overflowing frame count.
// The runtime must admit this memory before allocating it.
std::size_t magi2_audio_resample_scratch_elements(std::size_t latent_frames) noexcept;

// Periodic, band-limited FFT resample of the whole clip, matching the official
// real-signal Fourier-bin truncation and even-length Nyquist recombination.
// Input: contiguous planar F32 [L then R], each of length 2048*latent_frames.
// Output: interleaved stereo F32 [L0,R0,L1,R1,...], 1764*latent_frames
// frames, to be interpreted at 44100 Hz. No volume scaling or clipping.
// Counts are exact float/complex element counts, not bytes. Scratch may be
// larger than the required size; input, output and scratch must not overlap.
// No internal payload allocations. Returns false on invalid arguments,
// insufficient/overlapping spans or non-finite samples; output unspecified
// on failure. F32 numerical agreement, not SciPy bitwise equivalence.
bool magi2_audio_resample_pcm(const float * planar, std::size_t planar_elements,
        std::size_t latent_frames, std::complex<double> * scratch,
        std::size_t scratch_elements, float * stereo, std::size_t stereo_elements) noexcept;

} // namespace llama_magi2
