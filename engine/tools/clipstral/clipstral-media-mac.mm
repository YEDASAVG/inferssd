#include "clipstral-media.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace clipstral {
namespace {

template <typename Ref>
struct cf_ptr {
    Ref value;
    ~cf_ptr() {
        if (value) {
            CFRelease(value);
        }
    }
};

image convert(CGImageRef decoded, int size, bool video = false) {
    const size_t width = CGImageGetWidth(decoded);
    const size_t height = CGImageGetHeight(decoded);
    media_detail::check_dimensions(width, height);
    std::vector<uint8_t> bytes(width * height * 4);
    cf_ptr<CGColorSpaceRef> rgb{ CGColorSpaceCreateWithName(kCGColorSpaceSRGB) };
    if (!rgb.value) {
        throw std::runtime_error("Could not initialize the image color space");
    }
    cf_ptr<CGContextRef> canvas{ CGBitmapContextCreate(bytes.data(), width, height, 8, 4 * width, rgb.value,
            CGBitmapInfo(kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder32Big) };
    if (!canvas.value) {
        throw std::runtime_error("Could not create the RGB frame");
    }
    CGContextSetBlendMode(canvas.value, kCGBlendModeCopy);
    // Video decoders return encoded RGB values. Clipstral consumes these values without a second color transform.
    cf_ptr<CGImageRef> untagged{ video ? CGImageCreateCopyWithColorSpace(decoded, rgb.value) : nullptr };
    CGContextDrawImage(canvas.value, CGRectMake(0, 0, width, height), untagged.value ? untagged.value : decoded);
    return media_detail::preprocess({ bytes.data(), int(width), int(height), std::ptrdiff_t(width * 4), 4, false }, size);
}

AVURLAsset * local_asset(const std::filesystem::path & path) {
    media_detail::check_video_container(path);
    NSURL * url = [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:NO relativeToURL:nil];
    return [AVURLAsset URLAssetWithURL:url options:@{
        AVURLAssetPreferPreciseDurationAndTimingKey: @YES,
        AVURLAssetReferenceRestrictionsKey: @(AVAssetReferenceRestrictionForbidAll),
    }];
}

AVAssetTrack * video_track(AVURLAsset * asset) {
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    __block AVAssetTrack * track = nil;
    [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack *> * tracks, NSError *) {
        track = tracks.firstObject;
        dispatch_semaphore_signal(ready);
    }];
    if (dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC))) {
        throw std::runtime_error("Timed out while reading the video track");
    }
    if (!track) {
        throw std::runtime_error("Could not find a compatible video track");
    }
    const CGSize dimensions = track.naturalSize;
    if (!std::isfinite(dimensions.width) || !std::isfinite(dimensions.height) ||
            std::abs(dimensions.width) > INT_MAX || std::abs(dimensions.height) > INT_MAX) {
        throw std::runtime_error("Could not determine the video frame size");
    }
    media_detail::check_dimensions(size_t(std::abs(dimensions.width)), size_t(std::abs(dimensions.height)));
    return track;
}

double duration_seconds(AVAssetTrack * track) {
    const double duration = CMTimeGetSeconds(CMTimeRangeGetEnd(track.timeRange));
    if (!std::isfinite(duration) || duration <= 0) {
        throw std::runtime_error("Could not determine the video duration");
    }
    return duration;
}

} // namespace

image media_detail::decode_platform_image(const std::vector<uint8_t> & bytes) {
    @autoreleasepool {
        NSData * data = [NSData dataWithBytesNoCopy:const_cast<uint8_t *>(bytes.data()) length:bytes.size() freeWhenDone:NO];
        cf_ptr<CGImageSourceRef> source{ CGImageSourceCreateWithData((__bridge CFDataRef) data, nullptr) };
        if (!source.value) {
            throw std::runtime_error("Could not read this image format");
        }
        cf_ptr<CFDictionaryRef> props{ CGImageSourceCopyPropertiesAtIndex(source.value, 0, nullptr) };
        if (!props.value) {
            throw std::runtime_error("Could not read the image dimensions");
        }
        NSDictionary * info = (__bridge NSDictionary *) props.value;
        check_dimensions([info[(__bridge NSString *) kCGImagePropertyPixelWidth] unsignedLongLongValue],
                [info[(__bridge NSString *) kCGImagePropertyPixelHeight] unsignedLongLongValue]);
        cf_ptr<CGImageRef> decoded{ CGImageSourceCreateImageAtIndex(source.value, 0, nullptr) };
        if (!decoded.value) {
            throw std::runtime_error("Could not decode the image");
        }
        return convert(decoded.value, 448);
    }
}

double video_duration(const std::filesystem::path & path) {
    @autoreleasepool {
        return duration_seconds(video_track(local_asset(path)));
    }
}

std::vector<image> decode_video(const std::filesystem::path & path, double start, double end) {
    @autoreleasepool {
        AVURLAsset * asset = local_asset(path);
        AVAssetTrack * track = video_track(asset);
        const double duration = duration_seconds(track);
        const auto times = media_detail::frame_times(start, end, duration, track.nominalFrameRate);
        AVAssetImageGenerator * generator = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
        generator.appliesPreferredTrackTransform = YES;
        generator.requestedTimeToleranceBefore = kCMTimeZero;
        generator.requestedTimeToleranceAfter = kCMTimeZero;
        std::vector<image> frames;
        frames.reserve(times.size());
        for (size_t index = 0; index < times.size(); ++index) {
            if (index > 0 && times[index] == times[index - 1]) {
                frames.push_back(frames.back());
                continue;
            }
            // The decoder is a dedicated worker process. Synchronous generation cannot block the UI.
            // Request inside the frame so an edit-list timestamp rounded at its left edge selects it.
            const double frame_time = times[index] + std::min(0.001, (duration - times[index]) / 2);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            cf_ptr<CGImageRef> decoded{ [generator copyCGImageAtTime:CMTimeMakeWithSeconds(frame_time, 600'000)
                    actualTime:nullptr error:nullptr] };
#pragma clang diagnostic pop
            if (!decoded.value) {
                throw std::runtime_error("Could not decode a video frame");
            }
            frames.push_back(convert(decoded.value, media_detail::video_size, true));
        }
        return frames;
    }
}

} // namespace clipstral
