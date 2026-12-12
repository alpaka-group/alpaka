/* Copyright 2026 alpaka authors
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/alpaka.hpp>

#include <alpakaTest/deviceHelper.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace alpaka;

using DeviceSpecs = std::decay_t<decltype(onHost::getDeviceSpecsFor(onHost::enabledApis))>;

namespace
{
    using ValueType = std::int32_t;
    constexpr size_t valueBytes = sizeof(ValueType);

    // Bytes outside the view must stay untouched by memcpy and memset.
    constexpr std::uint8_t paddingSentinel = 0xAA;
    constexpr std::uint8_t memsetValue = 0x55;

    template<typename T_Vector>
    size_t byteOffset(T_Vector const& pitches, auto const& idx)
    {
        size_t offset = 0u;
        for(uint32_t d = 0u; d < T_Vector::dim(); ++d)
            offset += idx[d] * pitches[d];
        return offset;
    }

    /** Exercise memcpy and memset through an N-dimensional view with explicit byte pitches.
     *
     * The supplied pitches describe a legal view in which the pitch of one dimension is not a
     * multiple of the next-faster pitch. CUDA/HIP can only express a 3D copy with a z-stride of
     * `rowPitch * ysize`, so such a view requires the 2D-per-slice fallback.
     */
    template<typename T_Extents, typename T_Pitches>
    void testNonDivisibleSlicePitch(
        auto& device,
        std::string const& name,
        T_Extents const& extents,
        T_Pitches const& pitches)
    {
        static_assert(T_Extents::dim() == T_Pitches::dim());
        static_assert(T_Extents::dim() >= 3u);

        size_t const numBytes = pitches[0] * extents[0];

        auto queue = device.makeQueue(queueKind::blocking);
        auto hostSrc = onHost::allocHost<std::uint8_t>(Vec{numBytes});
        auto hostDstInit = onHost::allocHost<std::uint8_t>(Vec{numBytes});
        auto hostOut = onHost::allocHost<std::uint8_t>(Vec{numBytes});
        auto devSrc = onHost::alloc<std::uint8_t>(device, Vec{numBytes});
        auto devDst = onHost::alloc<std::uint8_t>(device, Vec{numBytes});

        std::memset(onHost::data(hostSrc), 0xCC, numBytes);
        std::memset(onHost::data(hostDstInit), paddingSentinel, numBytes);

        // Fill the source payload with a unique value per element and remember which bytes are
        // part of the view so that padding can be verified separately.
        std::vector<bool> isPayload(numBytes, false);
        meta::ndLoopIncIdx(
            extents,
            [&](auto const& idx)
            {
                size_t const offset = byteOffset(pitches, idx);
                REQUIRE(offset + valueBytes <= numBytes);
                auto const value = static_cast<ValueType>(linearize(extents, idx));
                std::memcpy(onHost::data(hostSrc) + offset, &value, valueBytes);
                for(size_t b = 0u; b < valueBytes; ++b)
                    isPayload[offset + b] = true;
            });

        onHost::memcpy(queue, devSrc, hostSrc);
        onHost::memcpy(queue, devDst, hostDstInit);
        onHost::wait(queue);

        auto srcView
            = makeView(device, reinterpret_cast<ValueType*>(onHost::data(devSrc)), extents, pitches, Alignment<>{});
        auto dstView
            = makeView(device, reinterpret_cast<ValueType*>(onHost::data(devDst)), extents, pitches, Alignment<>{});

        auto verifyPayload = [&]()
        {
            meta::ndLoopIncIdx(
                extents,
                [&](auto const& idx)
                {
                    size_t const offset = byteOffset(pitches, idx);
                    ValueType value{};
                    std::memcpy(&value, onHost::data(hostOut) + offset, valueBytes);
                    INFO(name << ": payload element " << linearize(extents, idx) << " at byte " << offset);
                    CHECK(value == static_cast<ValueType>(linearize(extents, idx)));
                });
        };

        auto verifyPadding = [&]()
        {
            for(size_t b = 0u; b < numBytes; ++b)
            {
                if(!isPayload[b])
                {
                    INFO(name << ": padding byte " << b);
                    CHECK(onHost::data(hostOut)[b] == paddingSentinel);
                }
            }
        };

        // memcpy: every payload element is copied, every padding byte is preserved.
        onHost::memcpy(queue, dstView, srcView);
        onHost::wait(queue);
        onHost::memcpy(queue, hostOut, devDst);
        onHost::wait(queue);
        verifyPayload();
        verifyPadding();

        // memset: every payload byte is set, every padding byte is preserved.
        onHost::memcpy(queue, devDst, hostDstInit);
        onHost::wait(queue);
        onHost::memset(queue, dstView, memsetValue);
        onHost::wait(queue);
        onHost::memcpy(queue, hostOut, devDst);
        onHost::wait(queue);
        meta::ndLoopIncIdx(
            extents,
            [&](auto const& idx)
            {
                size_t const offset = byteOffset(pitches, idx);
                for(size_t b = 0u; b < valueBytes; ++b)
                {
                    INFO(name << ": memset payload element " << linearize(extents, idx) << " byte " << b);
                    CHECK(onHost::data(hostOut)[offset + b] == memsetValue);
                }
            });
        verifyPadding();
    }
} // namespace

TEMPLATE_LIST_TEST_CASE("N-D memcpy and memset with non-divisible slice pitch", "[mem]", DeviceSpecs)
{
    auto deviceSpec = TestType{};
    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SKIP("No device available for " << deviceSpec.getName());
    }

    onHost::Device device = devSelector.makeDevice(0);

    // Native 3D path: the z-slice pitch is not a multiple of the row pitch.
    testNonDivisibleSlicePitch(device, "3D", Vec<size_t, 3u>{2u, 3u, 5u}, Vec<size_t, 3u>{64u, 20u, 4u});

    // 4D, contiguous above the second dimension: the higher dimensions are folded into z, but
    // the resulting slice pitch (76) is still not a multiple of the row pitch (24).
    testNonDivisibleSlicePitch(
        device,
        "4D fused",
        Vec<size_t, 4u>{2u, 6u, 3u, 5u},
        Vec<size_t, 4u>{456u, 76u, 24u, 4u});

    // 4D with padding between the two slowest dimensions: the repeated-3D path is taken and its
    // slice pitch (100) is not a multiple of the row pitch (24).
    testNonDivisibleSlicePitch(
        device,
        "4D repeated",
        Vec<size_t, 4u>{2u, 3u, 4u, 5u},
        Vec<size_t, 4u>{320u, 100u, 24u, 4u});

    // 5D, contiguous above the second dimension: three dimensions are folded into z and the
    // resulting slice pitch (76) is not a multiple of the row pitch (24).
    testNonDivisibleSlicePitch(
        device,
        "5D fused",
        Vec<size_t, 5u>{2u, 3u, 4u, 3u, 5u},
        Vec<size_t, 5u>{912u, 304u, 76u, 24u, 4u});
}
