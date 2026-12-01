#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <wincodec.h>
#include <wrl/client.h>

#include "clipstral-media.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace clipstral {
namespace {

using Microsoft::WRL::ComPtr;

void require(HRESULT result, const char * message) {
    if (FAILED(result)) {
        throw std::runtime_error(std::string(message) + " (" + std::to_string(result) + ")");
    }
}

class com_scope {
public:
    com_scope() : result(CoInitializeEx(nullptr, COINIT_MULTITHREADED)) {
        if (result != RPC_E_CHANGED_MODE) {
            require(result, "Could not initialize Windows media components");
        }
    }
    ~com_scope() {
        if (SUCCEEDED(result)) {
            CoUninitialize();
        }
    }
    com_scope(const com_scope &) = delete;
    com_scope & operator=(const com_scope &) = delete;
private:
    HRESULT result;
};

class media_foundation {
public:
    media_foundation() {
        require(MFStartup(MF_VERSION, MFSTARTUP_LITE), "Could not initialize Media Foundation");
    }
    ~media_foundation() {
        MFShutdown();
    }
    media_foundation(const media_foundation &) = delete;
    media_foundation & operator=(const media_foundation &) = delete;
private:
    com_scope com;
};

constexpr DWORD video_stream = MF_SOURCE_READER_FIRST_VIDEO_STREAM;
constexpr double time_units = 10'000'000;
#if defined(__MINGW32__)
// The MinGW headers omit this public Media Foundation attribute.
constexpr GUID video_rotation_attribute = { 0xc380465d, 0x2271, 0x428c, { 0x9b, 0x83, 0xec, 0xea, 0x3b, 0x4a, 0x85, 0xc1 } };
#else
const auto & video_rotation_attribute = MF_MT_VIDEO_ROTATION;
#endif

ComPtr<IMFSourceReader> open_video(const std::filesystem::path & path, bool process_video) {
    media_detail::check_video_container(path);
    ComPtr<IMFByteStream> file;
    require(MFCreateFile(MF_ACCESSMODE_READ, MF_OPENMODE_FAIL_IF_NOT_EXIST, MF_FILEFLAGS_NONE,
            path.c_str(), file.GetAddressOf()), "Could not open the local video file");
    ComPtr<IMFAttributes> settings;
    require(MFCreateAttributes(settings.GetAddressOf(), 1), "Could not initialize video reader settings");
    if (process_video) {
        require(settings->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE),
                "Could not enable RGB video output");
    }
    ComPtr<IMFSourceReader> reader;
    require(MFCreateSourceReaderFromByteStream(file.Get(), settings.Get(), reader.GetAddressOf()),
            "Could not read this video container or codec");
    return reader;
}

double duration_seconds(IMFSourceReader * reader) {
    PROPVARIANT value;
    PropVariantInit(&value);
    const HRESULT result = reader->GetPresentationAttribute(MF_SOURCE_READER_MEDIASOURCE, MF_PD_DURATION, &value);
    const double seconds = value.vt == VT_UI8 ? value.uhVal.QuadPart / time_units : 0;
    PropVariantClear(&value);
    require(result, "Could not determine video duration");
    if (!std::isfinite(seconds) || seconds <= 0) {
        throw std::runtime_error("Could not determine video duration");
    }
    return seconds;
}

struct video_format {
    UINT32 width = 0;
    UINT32 height = 0;
    LONG default_stride = 0;
};

video_format format_for(IMFMediaType * type, bool rgb) {
    video_format result;
    require(MFGetAttributeSize(type, MF_MT_FRAME_SIZE, &result.width, &result.height),
            "Could not read the video frame size");
    media_detail::check_dimensions(result.width, result.height);
    UINT32 stride;
    if (rgb && SUCCEEDED(type->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride))) {
        result.default_stride = static_cast<LONG>(stride);
    } else if (rgb) {
        require(MFGetStrideForBitmapInfoHeader(MFVideoFormat_RGB32.Data1, result.width, &result.default_stride),
                "Could not read the video frame stride");
    }
    return result;
}

class rgb_buffer {
public:
    explicit rgb_buffer(IMFSample * sample, const video_format & format) {
        require(sample->ConvertToContiguousBuffer(buffer.GetAddressOf()), "Could not read the RGB sample");
        if (SUCCEEDED(buffer.As(&surface))) {
            require(surface->Lock2DSize(MF2DBuffer_LockFlags_Read, &top, &stride, &begin, &bytes),
                    "Could not lock the RGB surface");
        } else {
            require(buffer->Lock(&begin, nullptr, &bytes), "Could not lock the RGB buffer");
            stride = format.default_stride;
            top = begin;
            const auto offset = std::abs(int64_t(stride)) * (format.height - 1);
            if (stride < 0 && offset < bytes) {
                top += offset;
            }
        }
    }
    ~rgb_buffer() {
        if (surface) {
            surface->Unlock2D();
        } else {
            buffer->Unlock();
        }
    }
    rgb_buffer(const rgb_buffer &) = delete;
    rgb_buffer & operator=(const rgb_buffer &) = delete;

    media_detail::pixel_view view(const video_format & format, int rotation) const {
        const auto row_bytes = uint64_t(format.width) * 4;
        const auto pitch = uint64_t(std::abs(int64_t(stride)));
        const auto offset = pitch * (format.height - 1);
        const auto start = reinterpret_cast<uintptr_t>(begin);
        const auto first = reinterpret_cast<uintptr_t>(top);
        if (!begin || first < start || pitch < row_bytes || offset + row_bytes > bytes ||
                (stride < 0 ? first - start < offset || first - start + row_bytes > bytes
                            : first - start + offset + row_bytes > bytes)) {
            throw std::runtime_error("Media decoder returned an invalid RGB surface");
        }
        return { top, int(format.width), int(format.height), stride, 4, true, rotation };
    }

private:
    ComPtr<IMFMediaBuffer> buffer;
    ComPtr<IMF2DBuffer2> surface;
    BYTE * top = nullptr;
    BYTE * begin = nullptr;
    LONG stride = 0;
    DWORD bytes = 0;
};

struct video_sample {
    ComPtr<IMFSample> sample;
    double seconds = 0;
    video_format format;
};

} // namespace

image media_detail::decode_platform_image(const std::vector<uint8_t> & bytes) {
    com_scope initialized;
    ComPtr<IWICImagingFactory> factory;
    require(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
            IID_PPV_ARGS(factory.GetAddressOf())), "Could not initialize the Windows image decoder");
    ComPtr<IWICStream> stream;
    require(factory->CreateStream(stream.GetAddressOf()), "Could not initialize the local image stream");
    require(stream->InitializeFromMemory(const_cast<BYTE *>(bytes.data()), DWORD(bytes.size())),
            "Could not open the local image stream");
    ComPtr<IWICBitmapDecoder> decoder;
    require(factory->CreateDecoderFromStream(stream.Get(), nullptr, WICDecodeMetadataCacheOnDemand,
            decoder.GetAddressOf()), "Could not read this image format");
    ComPtr<IWICBitmapFrameDecode> frame;
    require(decoder->GetFrame(0, frame.GetAddressOf()), "Could not read the image frame");
    UINT width, height;
    require(frame->GetSize(&width, &height), "Could not read the image dimensions");
    check_dimensions(width, height);
    ComPtr<IWICFormatConverter> converter;
    require(factory->CreateFormatConverter(converter.GetAddressOf()), "Could not initialize RGB image output");
    require(converter->Initialize(frame.Get(), GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr,
            0, WICBitmapPaletteTypeCustom), "Could not convert the image to RGB");
    const UINT stride = width * 3;
    std::vector<uint8_t> pixels(size_t(stride) * height);
    require(converter->CopyPixels(nullptr, stride, UINT(pixels.size()), pixels.data()), "Could not read decoded image pixels");
    return preprocess({ pixels.data(), int(width), int(height), stride, 3, false }, 448);
}

double video_duration(const std::filesystem::path & path) {
    media_foundation initialized;
    const auto reader = open_video(path, false);
    ComPtr<IMFMediaType> native;
    require(reader->GetNativeMediaType(video_stream, 0, native.GetAddressOf()), "Could not find a compatible video track");
    format_for(native.Get(), false);
    return duration_seconds(reader.Get());
}

std::vector<image> decode_video(const std::filesystem::path & path, double start, double end) {
    media_foundation initialized;
    const auto reader = open_video(path, true);
    ComPtr<IMFMediaType> native;
    require(reader->GetNativeMediaType(video_stream, 0, native.GetAddressOf()), "Could not find a compatible video track");
    format_for(native.Get(), false);
    UINT32 fps_numerator = 0, fps_denominator = 0;
    MFGetAttributeRatio(native.Get(), MF_MT_FRAME_RATE, &fps_numerator, &fps_denominator);
    const double fps = fps_denominator ? double(fps_numerator) / fps_denominator : 0;
    UINT32 rotation = 0;
    native->GetUINT32(video_rotation_attribute, &rotation);
    // Media Foundation specifies counter-clockwise rotation. The shared pixel view is clockwise.
    const int clockwise_rotation = (360 - int(rotation % 360)) % 360;

    const auto times = media_detail::frame_times(start, end, duration_seconds(reader.Get()), fps);
    require(reader->SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS, FALSE), "Could not select video streams");
    require(reader->SetStreamSelection(video_stream, TRUE), "Could not select the video track");
    ComPtr<IMFMediaType> output;
    require(MFCreateMediaType(output.GetAddressOf()), "Could not initialize RGB video output");
    require(output->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video), "Could not configure video output");
    require(output->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32), "Could not select RGB video output");
    require(reader->SetCurrentMediaType(video_stream, nullptr, output.Get()), "Could not start the Windows video decoder");
    auto current_format = [&] {
        ComPtr<IMFMediaType> actual;
        require(reader->GetCurrentMediaType(video_stream, actual.GetAddressOf()), "Could not read the decoded frame format");
        return format_for(actual.Get(), true);
    };
    auto format = current_format();
    if (times.front() > 0) {
        constexpr GUID default_time_format{};
        PROPVARIANT position{};
        position.vt = VT_I8;
        position.hVal.QuadPart = std::llround(times.front() * time_units);
        require(reader->SetCurrentPosition(default_time_format, position), "Could not seek the video");
    }

    std::vector<image> frames;
    frames.reserve(times.size());
    video_sample previous;
    ComPtr<IMFSample> last_frame;
    auto append = [&](const video_sample & frame) {
        if (last_frame.Get() == frame.sample.Get()) {
            frames.push_back(frames.back());
        } else {
            const rgb_buffer pixels(frame.sample.Get(), frame.format);
            frames.push_back(media_detail::preprocess(pixels.view(frame.format, clockwise_rotation), media_detail::video_size));
            last_frame = frame.sample;
        }
    };
    // Read to each target timestamp after one seek. A decoder can return several samples before the seek time.
    while (frames.size() < times.size()) {
        video_sample current;
        DWORD flags = 0;
        LONGLONG timestamp = 0;
        require(reader->ReadSample(video_stream, 0, nullptr, &flags, &timestamp, current.sample.GetAddressOf()),
                "Could not decode a Windows video sample");
        if (flags & MF_SOURCE_READERF_ERROR) {
            throw std::runtime_error("The Windows video decoder reported an error");
        }
        if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) {
            format = current_format();
        }
        if (current.sample) {
            current.seconds = timestamp / time_units;
            current.format = format;
            while (frames.size() < times.size() && current.seconds + 1e-6 >= times[frames.size()]) {
                const double wanted = times[frames.size()];
                append(previous.sample && std::abs(wanted - previous.seconds) <= std::abs(wanted - current.seconds)
                        ? previous : current);
            }
            previous = std::move(current);
        }
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) {
            break;
        }
    }
    if (!previous.sample) {
        throw std::runtime_error("Could not decode any video frames");
    }
    while (frames.size() < times.size()) {
        append(previous);
    }
    return frames;
}

} // namespace clipstral
