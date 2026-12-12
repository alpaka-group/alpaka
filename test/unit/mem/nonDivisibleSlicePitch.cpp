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
#include <type_traits>

using namespace alpaka;

using DeviceSpecs = std::decay_t<decltype(onHost::getDeviceSpecsFor(onHost::enabledApis))>;

namespace
{
    constexpr size_t extentX = 5u;
    constexpr size_t extentY = 3u;
    constexpr size_t extentZ = 2u;

    constexpr size_t pitchX = sizeof(std::int32_t);
    constexpr size_t pitchY = extentX * pitchX;
    // Add one element between the z slices so that the slice pitch is not a multiple of the row pitch.
    constexpr size_t pitchZ = extentY * pitchY + pitchX;
    static_assert(pitchZ % pitchY != 0u);

    constexpr size_t numBytes = pitchZ * extentZ;

    constexpr Vec<size_t, 3u> extents{extentZ, extentY, extentX};
    constexpr Vec<size_t, 3u> pitches{pitchZ, pitchY, pitchX};

    constexpr std::int32_t valueAt(size_t z, size_t y, size_t x)
    {
        return static_cast<std::int32_t>(z * 100u + y * 10u + x);
    }

    constexpr size_t offsetAt(size_t z, size_t y, size_t x)
    {
        return z * pitchZ + y * pitchY + x * pitchX;
    }
} // namespace

TEMPLATE_LIST_TEST_CASE("3D memcpy and memset with non-divisible slice pitch", "[mem]", DeviceSpecs)
{
    auto deviceSpec = TestType{};
    auto devSelector = onHost::makeDeviceSelector(deviceSpec);
    if(!devSelector.isAvailable())
    {
        SKIP("No device available for " << deviceSpec.getName());
    }

    onHost::Device device = devSelector.makeDevice(0);
    auto queue = device.makeQueue(queueKind::blocking);

    auto hostSrc = onHost::allocHost<std::uint8_t>(Vec{numBytes});
    auto hostDst = onHost::allocHost<std::uint8_t>(Vec{numBytes});
    auto hostOut = onHost::allocHost<std::uint8_t>(Vec{numBytes});
    auto devSrc = onHost::alloc<std::uint8_t>(device, Vec{numBytes});
    auto devDst = onHost::alloc<std::uint8_t>(device, Vec{numBytes});

    std::memset(onHost::data(hostSrc), 0xCC, numBytes);
    for(size_t z = 0u; z < extentZ; ++z)
        for(size_t y = 0u; y < extentY; ++y)
            for(size_t x = 0u; x < extentX; ++x)
            {
                auto value = valueAt(z, y, x);
                std::memcpy(onHost::data(hostSrc) + offsetAt(z, y, x), &value, sizeof(value));
            }
    std::memset(onHost::data(hostDst), 0xAA, numBytes);

    onHost::memcpy(queue, devSrc, hostSrc);
    onHost::memcpy(queue, devDst, hostDst);
    onHost::wait(queue);

    auto srcView
        = makeView(device, reinterpret_cast<std::int32_t*>(onHost::data(devSrc)), extents, pitches, Alignment<>{});
    auto dstView
        = makeView(device, reinterpret_cast<std::int32_t*>(onHost::data(devDst)), extents, pitches, Alignment<>{});

    SECTION("memcpy")
    {
        onHost::memcpy(queue, dstView, srcView);
        onHost::wait(queue);
        onHost::memcpy(queue, hostOut, devDst);
        onHost::wait(queue);

        for(size_t z = 0u; z < extentZ; ++z)
            for(size_t y = 0u; y < extentY; ++y)
                for(size_t x = 0u; x < extentX; ++x)
                {
                    std::int32_t value{};
                    std::memcpy(&value, onHost::data(hostOut) + offsetAt(z, y, x), sizeof(value));
                    INFO("z=" << z << " y=" << y << " x=" << x);
                    CHECK(value == valueAt(z, y, x));
                }

        for(size_t z = 0u; z < extentZ; ++z)
        {
            size_t const paddingOffset = z * pitchZ + extentY * pitchY;
            for(size_t i = 0u; i < pitchZ - extentY * pitchY; ++i)
            {
                INFO("padding z=" << z << " byte=" << i);
                CHECK(onHost::data(hostOut)[paddingOffset + i] == 0xAA);
            }
        }
    }

    SECTION("memset")
    {
        onHost::memset(queue, dstView, static_cast<std::uint8_t>(0x55));
        onHost::wait(queue);
        onHost::memcpy(queue, hostOut, devDst);
        onHost::wait(queue);

        for(size_t z = 0u; z < extentZ; ++z)
            for(size_t y = 0u; y < extentY; ++y)
                for(size_t x = 0u; x < extentX; ++x)
                {
                    for(size_t i = 0u; i < pitchX; ++i)
                    {
                        INFO("z=" << z << " y=" << y << " x=" << x << " byte=" << i);
                        CHECK(onHost::data(hostOut)[offsetAt(z, y, x) + i] == 0x55);
                    }
                }

        for(size_t z = 0u; z < extentZ; ++z)
        {
            size_t const paddingOffset = z * pitchZ + extentY * pitchY;
            for(size_t i = 0u; i < pitchZ - extentY * pitchY; ++i)
            {
                INFO("padding z=" << z << " byte=" << i);
                CHECK(onHost::data(hostOut)[paddingOffset + i] == 0xAA);
            }
        }
    }
}
