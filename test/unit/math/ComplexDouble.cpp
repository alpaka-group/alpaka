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

TEMPLATE_LIST_TEST_CASE("mathOpsComplexDouble", "[math] [operator]", TestAccFunctorTuplesComplex)
{
    // Same as "mathOpsFloat" template test, but for complex double. See detailed explanation there.
    using Backend = std::tuple_element_t<0u, TestType>;
    using Functor = std::tuple_element_t<1u, TestType>;
    auto cfg = Backend::makeDict();
    auto testTemplate = mathtest::TestTemplate<Functor>{};
    testTemplate.template operator()<alpaka::math::Complex<double>>(cfg);
}

TEST_CASE("mathArrayOrientedComplexDouble", "[array-oriented]")
{
    // Ensure that our implementation matches the behaviour of std::complex with regard to array-oriented access.
    // See https://en.cppreference.com/w/cpp/numeric/complex - Array-oriented access - for more information.
    auto const complexAlpaka = alpaka::math::Complex<double>{42., 42.};
    auto const complexStd = std::complex<double>{42., 42.};

    auto const realAlpaka = reinterpret_cast<double const(&)[2]>(complexAlpaka)[0];
    auto const realStd = reinterpret_cast<double const(&)[2]>(complexStd)[0];
    REQUIRE(alpaka::math::floatEqualExactNoWarning(realAlpaka, realStd));

    auto const imagAlpaka = reinterpret_cast<double const(&)[2]>(complexAlpaka)[1];
    // Array-oriented access to std::complex is guaranteed by the standard, but the analyzer does not model
    // libstdc++'s internal complex storage and reports the imaginary part as uninitialized.
    // NOLINTNEXTLINE(clang-analyzer-core.uninitialized.Assign)
    auto const imagStd = reinterpret_cast<double const(&)[2]>(complexStd)[1];
    REQUIRE(alpaka::math::floatEqualExactNoWarning(imagAlpaka, imagStd));
}

TEST_CASE("mathPaddingComplexDouble", "[padding]")
{
    // Ensure that we don't accidentally introduce padding
    STATIC_REQUIRE(sizeof(alpaka::math::Complex<double>) == 2 * sizeof(double));
}

TEST_CASE("mathDivisionRangeComplexDouble", "[math] [operator]")
{
    // The squared magnitude of the divisor overflows or underflows double for these values, the quotient does not.
    using Complex = alpaka::math::Complex<double>;
    using StdComplex = std::complex<double>;
    auto const values = std::array{
        Complex{3e200, 4e200},
        Complex{-4e200, 3e200},
        Complex{3e-170, -4e-170},
        Complex{4e-170, 3e-170},
        Complex{1.5, -2.5}};

    auto const isClose = [](Complex const& result, StdComplex const& expected)
    {
        auto const tolerance = double{8} * std::numeric_limits<double>::epsilon() * std::abs(expected);
        return std::abs(result.real() - expected.real()) <= tolerance
               && std::abs(result.imag() - expected.imag()) <= tolerance;
    };

    for(auto const& lhs : values)
    {
        for(auto const& rhs : values)
        {
            auto const expected = StdComplex{lhs} / StdComplex{rhs};
            // skip quotients which are not representable
            if(!std::isfinite(std::abs(expected)) || std::abs(expected) < std::numeric_limits<double>::min())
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

        auto const expected = double{2} / StdComplex{lhs};
        if(std::isfinite(std::abs(expected)))
        {
            Complex const quotient = double{2} / lhs;
            INFO("2 / " << lhs << " = " << quotient << " expected=" << expected);
            CHECK(isClose(quotient, expected));
        }
    }
}
