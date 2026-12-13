/* Copyright 2022 Jakob Krude, Benjamin Worpitz, Bernhard Manfred Gruber, Sergei Bastrakov, Jan Stephan
 * SPDX-License-Identifier: MPL-2.0
 */

#include "Functor.hpp"
#include "TestTemplate.hpp"
#include "alpaka/math/Complex.hpp"

#include <alpaka/alpaka.hpp>
#include <alpaka/meta/meta.hpp>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <tuple>
#include <type_traits>

using TestBackends = std::decay_t<decltype(onHost::allBackends(onHost::enabledDeviceSpecs, exec::enabledExecutors))>;

// This file only has unit tests for complex numbers in order to split the tests between object files and save compiler
// memory. For the same reason single- and double-precision are done separately and not wrapped into a common template.
using FunctorsComplex = alpaka::meta::Concatenate<mathtest::UnaryFunctorsComplex, mathtest::BinaryFunctorsComplex>;
using TestAccFunctorTuplesComplex = alpaka::meta::CartesianProduct<std::tuple, TestBackends, FunctorsComplex>;

TEMPLATE_LIST_TEST_CASE("mathOpsComplexFloat", "[math] [operator]", TestAccFunctorTuplesComplex)
{
    // Same as "mathOpsFloat" template test, but for complex float. See detailed explanation there.
    using Backend = std::tuple_element_t<0u, TestType>;
    using Functor = std::tuple_element_t<1u, TestType>;
    auto cfg = Backend::makeDict();
    auto testTemplate = mathtest::TestTemplate<Functor>{};
    testTemplate.template operator()<alpaka::math::Complex<float>>(cfg);
}

TEST_CASE("mathArrayOrientedComplexFloat", "[array-oriented]")
{
    // Ensure that our implementation matches the behaviour of std::complex with regard to array-oriented access.
    // See https://en.cppreference.com/w/cpp/numeric/complex - Array-oriented access - for more information.
    auto const complexAlpaka = alpaka::math::Complex<float>{42.f, 42.f};
    auto const complexStd = std::complex<float>{42.f, 42.f};

    auto const realAlpaka = reinterpret_cast<float const(&)[2]>(complexAlpaka)[0];
    auto const realStd = reinterpret_cast<float const(&)[2]>(complexStd)[0];
    REQUIRE(alpaka::math::floatEqualExactNoWarning(realAlpaka, realStd));

    auto const imagAlpaka = reinterpret_cast<float const(&)[2]>(complexAlpaka)[1];
    // Array-oriented access to std::complex is guaranteed by the standard, but the analyzer does not model
    // libstdc++'s internal complex storage and reports the imaginary part as uninitialized.
    // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.Assign)
    auto const imagStd = reinterpret_cast<float const(&)[2]>(complexStd)[1];
    REQUIRE(alpaka::math::floatEqualExactNoWarning(imagAlpaka, imagStd));
}

TEST_CASE("mathPaddingComplexFloat", "[padding]")
{
    // Ensure that we don't accidentally introduce padding
    STATIC_REQUIRE(sizeof(alpaka::math::Complex<float>) == 2 * sizeof(float));
}

TEST_CASE("mathDivisionRangeComplexFloat", "[math] [operator]")
{
    // The squared magnitude of the divisor overflows or underflows float for these values, the quotient does not.
    using Complex = alpaka::math::Complex<float>;
    using StdComplex = std::complex<float>;
    auto const values = std::array{
        Complex{3e19f, 4e19f},
        Complex{-4e19f, 3e19f},
        Complex{3e-25f, -4e-25f},
        Complex{4e-25f, 3e-25f},
        Complex{1.5f, -2.5f}};

    auto const isClose = [](Complex const& result, StdComplex const& expected)
    {
        auto const tolerance = float{8} * std::numeric_limits<float>::epsilon() * std::abs(expected);
        return std::abs(result.real() - expected.real()) <= tolerance
               && std::abs(result.imag() - expected.imag()) <= tolerance;
    };

    for(auto const& lhs : values)
    {
        for(auto const& rhs : values)
        {
            auto const expected = StdComplex{lhs} / StdComplex{rhs};
            // skip quotients which are not representable
            if(!std::isfinite(std::abs(expected)) || std::abs(expected) < std::numeric_limits<float>::min())
                continue;
            INFO("lhs=" << lhs << " rhs=" << rhs << " expected=" << expected);

            Complex const quotient = lhs / rhs;
            INFO("lhs / rhs = " << quotient);
            CHECK(isClose(quotient, expected));

            Complex quotientAssign = lhs;
            quotientAssign /= rhs;
            INFO("lhs /= rhs -> " << quotientAssign);
            CHECK(isClose(quotientAssign, expected));
        }

        auto const expected = float{2} / StdComplex{lhs};
        if(std::isfinite(std::abs(expected)))
        {
            Complex const quotient = float{2} / lhs;
            INFO("2 / " << lhs << " = " << quotient << " expected=" << expected);
            CHECK(isClose(quotient, expected));
        }
    }
}
