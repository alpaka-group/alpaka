/* Copyright 2024 René Widera, Tim Hanel
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/Tuple.hpp"
#include "alpaka/core/util.hpp"
#include "alpaka/unused.hpp"
#include "alpaka/utility.hpp"

#include <cstdio>
#include <tuple>
#include <utility>

namespace alpaka
{
    namespace internal
    {
        // https://stackoverflow.com/a/64606884
        template<typename X, typename T_Tuple>
        struct KeyIdx
        {
            static_assert(sizeof(T_Tuple) && false);
        };

        template<typename X, template<typename...> typename T_Tuple, typename... T>
        struct KeyIdx<X, T_Tuple<T...>>
        {
            template<std::size_t... T_idx>
            static constexpr ssize_t findIdx(std::index_sequence<T_idx...>)
            {
                ssize_t foundIdx = -1;
                // notUsed is required to avoid warning that the expression is not used
                [[maybe_unused]] bool notUsed
                    = ((std::is_same_v<X, typename T::KeyType> && (foundIdx = T_idx, true)) || ...);
                return foundIdx;
            }

        public:
            static constexpr ssize_t value = findIdx(std::index_sequence_for<T...>{});
        };

        template<typename X, template<typename...> typename T_Tuple>
        class KeyIdx<X, T_Tuple<>>
        {
            static constexpr ssize_t findIdx(std::index_sequence<>)
            {
                return -1;
            }

        public:
            static constexpr ssize_t value = findIdx(std::index_sequence_for<>{});
        };
    } // namespace internal

    template<typename T_Key, typename T_Tuple>
    inline consteval ssize_t getIdx(T_Tuple&&, T_Key const& = T_Key{})
    {
        constexpr auto idx = internal::KeyIdx<T_Key, std::decay_t<T_Tuple>>::value;
        return idx;
    }

    template<typename T_Key, typename T_Tuple>
    consteval bool hasTag(T_Tuple&&, T_Key const& = T_Key{})
    {
        constexpr auto idx = internal::KeyIdx<T_Key, std::decay_t<T_Tuple>>::value;
        return idx != -1;
    }

    template<typename T_Key, typename T_Tuple>
    inline constexpr decltype(auto) getTag(T_Tuple&& t, T_Key const& = T_Key{})
    {
        constexpr auto idx = internal::KeyIdx<T_Key, std::decay_t<T_Tuple>>::value;
        static_assert(idx != -1, "Member in dict missing!");
        static_assert(idx < std::tuple_size_v<std::decay_t<T_Tuple>>, "index out of range!");
        return unWrapp(get<idx>(std::forward<T_Tuple>(t)).value);
    }

    template<typename T_Key, typename T_Value>
    struct DictEntry
    {
        using KeyType = T_Key;
        using ValueType = T_Value;

        constexpr DictEntry(T_Key const, T_Value const& v) : value{v}
        {
        }

        constexpr DictEntry() = default;

        T_Value value;
    };

    namespace trait
    {
        template<typename T_Object, typename T_Sfinae = void>
        struct ToDictEntry
        {
            template<typename T>
            static constexpr auto get(T&& data)
            {
                return std::forward<T>(data);
            }
        };
    } // namespace trait

    template<typename... T_DictEntry>
    struct Dict
    {
        static_assert(sizeof...(T_DictEntry) && false);
    };

    template<typename... T_Keys, typename... T_Values>
    struct Dict<DictEntry<T_Keys, T_Values>...> : Tuple<DictEntry<T_Keys, T_Values>...>
    {
        using TupleType = Tuple<DictEntry<T_Keys, T_Values>...>;

        constexpr Dict(Tuple<DictEntry<T_Keys, T_Values>...> const& data) : Tuple<DictEntry<T_Keys, T_Values>...>{data}
        {
        }

        constexpr Dict(DictEntry<T_Keys, T_Values> const&... dictEntries)
            : Tuple<DictEntry<T_Keys, T_Values>...>{dictEntries...}
        {
        }

        constexpr Dict(Dict const&) = default;
        constexpr Dict(Dict&&) = default;

        static constexpr auto makeDict() requires(std::default_initializable<T_Values>, ...)
        {
            return Dict{alpaka::makeTuple(DictEntry<T_Keys, T_Values>{}...)};
        }

        static constexpr bool hasKey(auto key)
        {
            constexpr auto idx = alpaka::internal::KeyIdx<ALPAKA_TYPEOF(key), Dict>::value;
            return idx != -1;
        }

        ALPAKA_NO_HOST_ACC_WARNING
        constexpr decltype(auto) operator[](auto const tag) const
        {
            return getTag(*this, tag);
        }

        ALPAKA_NO_HOST_ACC_WARNING
        constexpr decltype(auto) operator[](auto const tag)
        {
            return getTag(*this, tag);
        }
    };

    template<size_t T_idx>
    constexpr decltype(auto) get(concepts::SpecializationOf<Dict> auto& t) noexcept
    {
        return t.template get<T_idx>();
    }

    template<size_t T_idx>
    constexpr decltype(auto) get(concepts::SpecializationOf<Dict> auto const& t) noexcept
    {
        return t.template get<T_idx>();
    }

    // type deduction guide
    template<typename... T_Keys, typename... T_Values>
    ALPAKA_FN_DG Dict(Tuple<DictEntry<T_Keys, T_Values>...> const&) -> Dict<DictEntry<T_Keys, T_Values>...>;

    template<typename... T_Keys, typename... T_Values>
    ALPAKA_FN_DG Dict(DictEntry<T_Keys, T_Values> const&...) -> Dict<DictEntry<T_Keys, T_Values>...>;
} // namespace alpaka

namespace std
{
    template<typename... T_Keys, typename... T_Values>
    struct tuple_size<alpaka::Dict<alpaka::DictEntry<T_Keys, T_Values>...>>
    {
        static constexpr std::size_t value = sizeof...(T_Keys);
    };

    template<std::size_t I, typename... T_Keys, typename... T_Values>
    struct tuple_element<I, alpaka::Dict<alpaka::DictEntry<T_Keys, T_Values>...>>
    {
        using type = decltype(alpaka::get<I>(std::declval<alpaka::Tuple<alpaka::DictEntry<T_Keys, T_Values>...>>()));
    };
} // namespace std

namespace alpaka
{

    template<std::size_t... T_idx0, std::size_t... T_idx1, typename T_Dict0, typename T_Dict1>
    constexpr auto joinDictHelper(
        std::index_sequence<T_idx0...>,
        std::index_sequence<T_idx1...>,
        T_Dict0 dict0,
        T_Dict1 dict1)
    {
        return Dict{get<T_idx0>(dict0)..., get<T_idx1>(dict1)...};
    }

    /** Join two dictionaries.
     *
     * @param dict0 dictionary whose entries come first
     * @param dict1 dictionary whose entries are appended
     * @return dictionary holding the entries of dict0 followed by those of dict1
     */
    template<typename... T_Entries0, typename... T_Entries1>
    constexpr auto joinDict(Dict<T_Entries0...> const& dict0, Dict<T_Entries1...> const& dict1)
    {
        // An empty dictionary is not forwarded to joinDictHelper(): its index pack would be empty and the
        // dictionary parameter would be set but never used.
        if constexpr(sizeof...(T_Entries1) == 0u)
        {
            alpaka::unused(dict1);
            return dict0;
        }
        else if constexpr(sizeof...(T_Entries0) == 0u)
        {
            alpaka::unused(dict0);
            return dict1;
        }
        else
        {
            return joinDictHelper(
                std::index_sequence_for<T_Entries0...>{},
                std::index_sequence_for<T_Entries1...>{},
                dict0,
                dict1);
        }
    }

    template<bool T_condition, typename... T_Entries0, typename... T_Entries1>
    requires(T_condition == true)
    constexpr auto conditionalAppendDict(Dict<T_Entries0...> const& dict0, Dict<T_Entries1...> const& dict1)
    {
        return joinDict(dict0, dict1);
    }

    template<bool T_condition, typename... T_Entries0, typename... T_Entries1>
    requires(T_condition == false)
    constexpr auto conditionalAppendDict(Dict<T_Entries0...> const& dict0, Dict<T_Entries1...> const& dict1)
    {
        alpaka::unused(dict1);
        return dict0;
    }
} // namespace alpaka
