/* Copyright 2026 Aakash Rajput
 * SPDX-License-Identifier: MPL-2.0
 */

#include <alpaka/dev/DevCpu.hpp>
#include <alpaka/dev/Traits.hpp>
#include <alpaka/platform/PlatformCpu.hpp>

#include <catch2/catch_test_macros.hpp>

#include <string>

#if ALPAKA_ARCH_X86 || ALPAKA_OS_IOS
TEST_CASE("cpuNameIsKnown", "[dev]")
{
    auto const dev = alpaka::getDevByIdx(alpaka::PlatformCpu{}, 0);
    std::string const name = alpaka::getName(dev);
    INFO("name=" << name);
    CHECK_FALSE(name.empty());
    CHECK_FALSE(name.starts_with("<unknown"));
}
#endif
