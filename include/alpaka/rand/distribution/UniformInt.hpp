/* Copyright 2026 Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/Assert.hpp"
#include "alpaka/rand/concepts.hpp"
#include "alpaka/rand/utility.hpp"

#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace alpaka::rand::distribution
{
    /** Select an integer uniformly from the closed interval [min, max].
     *
     * The interface mirrors `std::uniform_int_distribution`: both bounds are included, there are no interval tags.
     * The distribution is stateless; one object can be shared by all threads.
     *
     * The value is drawn with Lemire's nearly divisionless method, which is free of modulo bias and needs one
     * engine draw in almost all cases (D. Lemire, "Fast Random Integer Generation in an Interval",
     * ACM TOMACS 29(1), 2019, https://doi.org/10.1145/3230636).
     *
     * **Supported result types:** all integral types except `bool`, signed or unsigned, 8 to 64 bit.
     * **Supported engines:** engines adhering to `UniformStdEngine` (e.g. `Philox4x32x10`, `std::mt19937`,
     * `std::mt19937_64`) whose values cover exactly 32 or 64 bits (min() == 0, max() == 2^32 - 1 or 2^64 - 1).
     * Results up to 32 bit use one 32-bit word per draw, 64-bit results one 64-bit word (two calls of a 32-bit
     * engine).
     *
     * @note Vector engines (`UniformVectorEngine`, e.g. `Philox4x32x10Vector`) are not supported yet; support for
     *       them is planned as a follow-up.
     *
     * @tparam T_Result integral result type
     */
    template<std::integral T_Result>
    requires(!std::same_as<std::remove_cv_t<T_Result>, bool>)
    struct UniformInt
    {
        /// result type for scalar engines
        using ResultType = T_Result;

        /** Create a distribution over the closed interval [0, std::numeric_limits<T_Result>::max()]. */
        constexpr UniformInt() : UniformInt(T_Result{0})
        {
        }

        /** Create a distribution over the closed interval [min, max].
         *
         * @param min smallest value that can be returned
         * @param max largest value that can be returned, must not be smaller than min
         */
        constexpr explicit UniformInt(T_Result min, T_Result max = std::numeric_limits<T_Result>::max())
            : m_min(min)
            , m_max(max)
        {
            ALPAKA_ASSERT_ACC(min <= max);
        }

        /** Draw a value from the closed interval [min, max].
         *
         * Every value of the interval has the same probability. The engine is called once for almost all intervals;
         * a draw is repeated only with probability (2^W mod n) / 2^W < n / 2^W, where n = max - min + 1 is the number
         * of values and W is the word width (32 or 64 bit).
         *
         * @tparam T_Engine random engine type
         * @param engine random engine adhering to the `UniformStdEngine` concept
         * @return a value v with min <= v <= max
         */
        template<concepts::UniformRandomEngine T_Engine>
        constexpr auto operator()(T_Engine& engine) const -> T_Result
        {
            static_assert(
                concepts::UniformStdEngine<T_Engine>,
                "UniformInt supports scalar engines (UniformStdEngine) only, vector engines are not supported yet.");
            // random words of 32 bit for results up to 32 bit, else 64 bit
            using Word = rand::internal::BitsFor<T_Result>;
            using Unsigned = std::make_unsigned_t<T_Result>;

            // offset of max from min, computed modulo 2^bits so that signed and mixed-sign intervals work
            // (the inner cast is needed because 8 and 16 bit operands are promoted to int)
            Word const maxOffset = static_cast<Word>(
                static_cast<Unsigned>(static_cast<Unsigned>(m_max) - static_cast<Unsigned>(m_min)));

            Word offset = 0;
            if(maxOffset == std::numeric_limits<Word>::max())
            {
                // the interval covers all 2^W words: every raw word is already uniform
                offset = rand::internal::drawBits<Word>(engine);
            }
            else
            {
                Word const numValues = maxOffset + Word{1};
                // the high word of word * numValues is uniform in [0, numValues) except for a bias towards some
                // values: 2^W mod numValues of the low words map to an over-represented value
                Word high = 0;
                Word low = 0;
                rand::internal::multiplyAndSplit(rand::internal::drawBits<Word>(engine), numValues, high, low);
                // cheap pre-check: the threshold below is smaller than numValues, so low >= numValues is always
                // accepted and the division is computed only in the rare remaining cases
                if(low < numValues)
                {
                    // Rejection threshold 2^W mod numValues, computed in W-bit arithmetic as (2^W - numValues) mod
                    // numValues. Rejecting words with low < threshold leaves exactly floor(2^W / numValues) accepted
                    // words for every result value, so every value has the same probability.
                    Word const threshold = static_cast<Word>(Word{0} - numValues) % numValues;
                    while(low < threshold)
                    {
                        rand::internal::multiplyAndSplit(rand::internal::drawBits<Word>(engine), numValues, high, low);
                    }
                }
                offset = high;
            }
            // modular addition in the unsigned type; the conversion to a signed type is modular as well (C++20)
            return static_cast<T_Result>(static_cast<Unsigned>(static_cast<Unsigned>(m_min) + offset));
        }

        /** @return smallest value that can be returned */
        constexpr auto min() const -> T_Result
        {
            return m_min;
        }

        /** @return largest value that can be returned */
        constexpr auto max() const -> T_Result
        {
            return m_max;
        }

    private:
        T_Result m_min;
        T_Result m_max;
    };
} // namespace alpaka::rand::distribution
