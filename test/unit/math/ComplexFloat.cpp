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

namespace
{
    //! Whether subnormal numbers are flushed to zero, as icpx does by default when optimizing (-ftz, which sets the
    //! flush-to-zero and denormals-are-zero modes). Checks with subnormal operands or results can not pass then.
    template<typename T>
    bool subnormalsAreFlushed()
    {
        // volatile, so that the compiler does not evaluate the expressions at compile time
        T volatile denormMin = std::numeric_limits<T>::denorm_min();
        T volatile smallestNormal = std::numeric_limits<T>::min();
        return !(denormMin > T{0}) || !(smallestNormal / T{2} > T{0});
    }
} // namespace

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

TEST_CASE("mathDivisionLimitsComplexFloat", "[math] [operator]")
{
    // Operands close to the limits of float, where the intermediate values of the division must not overflow or
    // underflow although the quotient is representable.
    using Complex = alpaka::math::Complex<float>;
    using Limits = std::numeric_limits<float>;
    auto const tolerance = float{4} * Limits::epsilon();
    auto const isOne = [&](Complex const& value)
    { return std::abs(value.real() - float{1}) <= tolerance && std::abs(value.imag()) <= tolerance; };

    auto const values = std::array{
        Complex{Limits::min(), -Limits::min()},
        Complex{float{0.75} * Limits::max(), float{0.75} * Limits::max()},
        Complex{-Limits::max(), float{0.5} * Limits::max()}};
    auto const checkSelfDivision = [&](Complex const& z)
    {
        INFO("z=" << z);
        Complex const quotient = z / z;
        INFO("z / z = " << quotient);
        CHECK(isOne(quotient));

        Complex quotientAssign = z;
        quotientAssign /= z;
        INFO("z /= z -> " << quotientAssign);
        CHECK(isOne(quotientAssign));
    };
    for(auto const& z : values)
        checkSelfDivision(z);

    // the remaining checks need subnormal numbers
    if(subnormalsAreFlushed<float>())
        SKIP("subnormal numbers are flushed to zero");

    checkSelfDivision(Complex{Limits::denorm_min(), Limits::denorm_min()});

    // the quotient is subnormal, it must not be flushed to zero by an intermediate underflow
    auto const u = Limits::denorm_min();
    auto const isExpected = [&](Complex const& value)
    {
        return alpaka::math::floatEqualExactNoWarning(value.real(), u)
               && alpaka::math::floatEqualExactNoWarning(value.imag(), -u);
    };
    auto const lhs = Complex{float{4} * u, float{0}};
    auto const rhs = Complex{float{2}, float{2}};
    Complex const quotient = lhs / rhs;
    INFO("(4u, 0) / (2, 2) = " << quotient);
    CHECK(isExpected(quotient));
    Complex quotientAssign = lhs;
    quotientAssign /= rhs;
    INFO("(4u, 0) /= (2, 2) -> " << quotientAssign);
    CHECK(isExpected(quotientAssign));
    Complex const quotientReal = float{4} * u / rhs;
    INFO("4u / (2, 2) = " << quotientReal);
    CHECK(isExpected(quotientReal));
}

TEST_CASE("mathDivisionMixedTypesComplexFloat", "[math] [operator]")
{
    // The divisor does not fit into float, the quotient does.
    auto quotient = alpaka::math::Complex<float>{1e30f, 0.f};
    quotient /= alpaka::math::Complex<double>{1e40, 1e40};
    INFO("(1e30, 0) /= (1e40, 1e40) -> " << quotient);
    auto const tolerance = 4.f * std::numeric_limits<float>::epsilon() * 5e-11f;
    CHECK(std::abs(quotient.real() - 5e-11f) <= tolerance);
    CHECK(std::abs(quotient.imag() + 5e-11f) <= tolerance);
}

TEST_CASE("mathDivisionPartialUnderflowComplexFloat", "[math] [operator]")
{
    // b * r = 1.5 * denorm_min is subnormal and rounds to 2 * denorm_min, so a + b * r cancels to 0 although the
    // real part of the quotient is representable. Both branches of Smith's algorithm (|d| <= |c| and |d| > |c|).
    if(subnormalsAreFlushed<float>())
        SKIP("subnormal numbers are flushed to zero");
    using Complex = alpaka::math::Complex<float>;
    auto const u = std::numeric_limits<float>::denorm_min();
    auto const b = 0x1.8p-80f;
    auto const c = 0x1p-80f;
    auto const expectedReal = -0x1p-70f;
    auto const isExpected = [&](Complex const& value, float imag)
    {
        return alpaka::math::floatEqualExactNoWarning(value.real(), expectedReal)
               && alpaka::math::floatEqualExactNoWarning(value.imag(), imag);
    };

    Complex const quotient = Complex{float{-2} * u, b} / Complex{c, u};
    INFO("(-2u, b) / (c, u) = " << quotient);
    CHECK(isExpected(quotient, float{1.5}));

    Complex quotientAssign = Complex{float{-2} * u, b};
    quotientAssign /= Complex{c, u};
    INFO("(-2u, b) /= (c, u) -> " << quotientAssign);
    CHECK(isExpected(quotientAssign, float{1.5}));

    Complex const quotientSwapped = Complex{b, float{-2} * u} / Complex{u, c};
    INFO("(b, -2u) / (u, c) = " << quotientSwapped);
    CHECK(isExpected(quotientSwapped, float{-1.5}));
}

TEST_CASE("mathDivisionExactSubnormalProductComplexFloat", "[math] [operator]")
{
    // b * r is subnormal but exact and a + b * r cancels exactly to denorm_min, the real part of the quotient is
    // denorm_min / c. Both branches of Smith's algorithm (|d| <= |c| and |d| > |c|).
    if(subnormalsAreFlushed<float>())
        SKIP("subnormal numbers are flushed to zero");
    using Complex = alpaka::math::Complex<float>;
    auto const u = std::numeric_limits<float>::denorm_min();
    auto const a = -0x1.8p-128f + u;
    auto const b = 0x1.8p-80f;
    auto const c = 0x1.8p-79f;
    auto const d = 0x1.8p-127f;
    auto const expectedReal = 0x1.555556p-71f;
    auto const expectedImag = 0x1p-1f;
    auto const isExpected = [&](Complex const& value, float imag)
    {
        return alpaka::math::floatEqualExactNoWarning(value.real(), expectedReal)
               && alpaka::math::floatEqualExactNoWarning(value.imag(), imag);
    };

    Complex const quotient = Complex{a, b} / Complex{c, d};
    INFO("(a, b) / (c, d) = " << quotient);
    CHECK(isExpected(quotient, expectedImag));

    Complex quotientAssign = Complex{a, b};
    quotientAssign /= Complex{c, d};
    INFO("(a, b) /= (c, d) -> " << quotientAssign);
    CHECK(isExpected(quotientAssign, expectedImag));

    Complex const quotientSwapped = Complex{b, a} / Complex{d, c};
    INFO("(b, a) / (d, c) = " << quotientSwapped);
    CHECK(isExpected(quotientSwapped, -expectedImag));
}

TEST_CASE("mathDivisionByZeroComplexFloat", "[math] [operator]")
{
    // A zero divisor gives NaN components for all three division operators.
    using Complex = alpaka::math::Complex<float>;
    auto const isNaN = [](Complex const& value) { return std::isnan(value.real()) && std::isnan(value.imag()); };
    auto const one = Complex{float{1}, float{1}};
    auto const zero = Complex{float{0}, float{0}};

    Complex const quotient = one / zero;
    INFO("(1, 1) / (0, 0) = " << quotient);
    CHECK(isNaN(quotient));

    Complex quotientAssign = one;
    quotientAssign /= zero;
    INFO("(1, 1) /= (0, 0) -> " << quotientAssign);
    CHECK(isNaN(quotientAssign));

    Complex const quotientReal = float{1} / zero;
    INFO("1 / (0, 0) = " << quotientReal);
    CHECK(isNaN(quotientReal));
}

TEST_CASE("mathDivisionAxisAlignedComplexFloat", "[math] [operator]")
{
    // The numerator is halved to avoid overflow, which must not flush its subnormal component.
    if(subnormalsAreFlushed<float>())
        SKIP("subnormal numbers are flushed to zero");
    using Complex = alpaka::math::Complex<float>;
    auto const u = std::numeric_limits<float>::denorm_min();
    auto const big = 0x1p127f;
    auto const isEqual = [](Complex const& value, float real, float imag)
    {
        return alpaka::math::floatEqualExactNoWarning(value.real(), real)
               && alpaka::math::floatEqualExactNoWarning(value.imag(), imag);
    };

    Complex const quotient = Complex{u, big} / Complex{float{1}, float{0}};
    INFO("(u, big) / (1, 0) = " << quotient);
    CHECK(isEqual(quotient, u, big));

    Complex quotientAssign = Complex{big, u};
    quotientAssign /= Complex{float{1}, float{0}};
    INFO("(big, u) /= (1, 0) -> " << quotientAssign);
    CHECK(isEqual(quotientAssign, big, u));

    Complex const quotientImag = Complex{u, big} / Complex{float{0}, float{1}};
    INFO("(u, big) / (0, 1) = " << quotientImag);
    CHECK(isEqual(quotientImag, big, -u));
}
