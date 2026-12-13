/* Copyright 2024 René Widera
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "Handle.hpp"
#include "alpaka/KernelBundle.hpp"
#include "alpaka/core/common.hpp"
#include "alpaka/executor.hpp"
#include "alpaka/meta/filter.hpp"
#include "alpaka/onHost/concepts.hpp"
#include "alpaka/tag.hpp"

#include <concepts>
#include <type_traits>

namespace alpaka::onHost
{
    namespace trait
    {
        struct IsPlatformAvailable
        {
            template<alpaka::concepts::Api T_Api>
            struct Op : std::false_type
            {
            };
        };

        struct IsExecutorSupportedBy
        {
            template<alpaka::concepts::Executor T_Executor, typename T_Device>
            struct Op : std::false_type
            {
            };
        };

        template<alpaka::concepts::Executor T_Executor, internal::concepts::DeviceHandle T_DeviceHandle>
        struct IsExecutorSupportedBy::Op<T_Executor, T_DeviceHandle>
            : IsExecutorSupportedBy::Op<T_Executor, typename T_DeviceHandle::element_type>
        {
        };

        struct IsDeviceSupportedBy
        {
            template<alpaka::concepts::DeviceKind T_DeviceKind, typename T_Api>
            struct Op : std::false_type
            {
            };
        };

        /** Declares whether a device is able to honor a memory allocation property.
         *
         * A backend must specialize this trait with std::true_type for every alpaka::memoryProperty it can
         * implement. Properties which are not declared are rejected at compile time by the allocation functions,
         * so that a request is never silently dropped.
         *
         * memoryProperty::Default is accepted by every device without being declared,
         * see isMemoryPropertySupportedBy_v. Declaring it here is allowed but has no effect.
         *
         * @tparam T_Property Memory property tag to query.
         * @tparam T_Device Native device type or a device handle.
         */
        struct IsMemoryPropertySupportedBy
        {
            template<alpaka::concepts::MemoryProperty T_Property, typename T_Device>
            struct Op : std::false_type
            {
            };
        };

        /** Resolve a device handle to the native device type. */
        template<alpaka::concepts::MemoryProperty T_Property, internal::concepts::DeviceHandle T_DeviceHandle>
        struct IsMemoryPropertySupportedBy::Op<T_Property, T_DeviceHandle>
            : IsMemoryPropertySupportedBy::Op<T_Property, typename T_DeviceHandle::element_type>
        {
        };

        template<typename T_Kernel, concepts::ThreadSpec T_Spec>
        struct BlockDynSharedMemBytes
        {
            BlockDynSharedMemBytes(T_Kernel kernel, T_Spec spec)
            {
                alpaka::unused(kernel, spec);
            }

            /** Get amount of dynamic shared memory in bytes.
             *
             * @attention requires (false) is disabling the function if you specialize these traits remove the require
             * statement. Disabling is required to enable the trait evaluation only in cases where the user is defining
             * the trait.
             */
            uint32_t operator()(auto const&... args) const requires(false)
            {
                alpaka::unused(args...);
                return 0;
            }
        };

        template<onHost::concepts::ThreadSpec T_ThreadSpec, alpaka::concepts::KernelBundle T_KernelBundle>
        struct GetDynSharedMemBytes
        {
            static constexpr bool zeroSharedMemory = true;

            uint32_t operator()(T_ThreadSpec const spec, [[maybe_unused]] T_KernelBundle const& kernelBundle) const
            {
                alpaka::unused(spec);
                return 0u;
            }
        };

        template<concepts::ThreadSpec T_Spec, typename T_KernelFn, typename... T_Args>
        requires requires() { std::declval<T_KernelFn>().dynSharedMemBytes; } || requires() {
            BlockDynSharedMemBytes<T_KernelFn, T_Spec>{std::declval<T_KernelFn>(), std::declval<T_Spec>()}(
                std::declval<RemoveRestrict_t<std::decay_t<T_Args>>>()...);
        }
        struct GetDynSharedMemBytes<T_Spec, KernelBundle<T_KernelFn, T_Args...>>
        {
            uint32_t operator()(
                T_Spec const spec,
                [[maybe_unused]] KernelBundle<T_KernelFn, T_Args...> const& kernelBundle) const
            {
                if constexpr(requires {
                                 BlockDynSharedMemBytes<T_KernelFn, T_Spec>{kernelBundle.getKernelFn(), spec}(
                                     std::declval<RemoveRestrict_t<std::decay_t<T_Args>>>()...);
                             })
                {
                    return alpaka::apply(
                        [&](auto const&... args)
                        {
                            return BlockDynSharedMemBytes<T_KernelFn, T_Spec>{kernelBundle.getKernelFn(), spec}(
                                args...);
                        },
                        kernelBundle.getArgs());
                }
                else
                {
                    /* An compiler bug in amd-clang does not track, if dynSharedMemBytes used in cuda style kernel
                     * call. Therefore a nodiscard warning is thrown.
                     *
                     * uint32_t blockDynSharedMemBytes = onHost::getDynSharedMemBytes(threadSpec, kernelBundle);
                     * kernelName<<<..., blockDynSharedMemBytes>>>();
                     *
                     * Using [[maybe_unused]] does not solve the problem. The warning only appears if the user
                     * configures the shared memory size with the variable dynSharedMemBytes.
                     *
                     * @todo: remove me, if HIP 7.0 and 7.1 is not supported anymore
                     */
#if ALPAKA_LANG_HIP >= ALPAKA_VERSION_NUMBER(7, 0, 0) && ALPAKA_LANG_HIP <= ALPAKA_VERSION_NUMBER(7, 1, 0)
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wunused-result"
#endif
                    return kernelBundle.getKernelFn().dynSharedMemBytes;
#if ALPAKA_LANG_HIP >= ALPAKA_VERSION_NUMBER(7, 0, 0) && ALPAKA_LANG_HIP <= ALPAKA_VERSION_NUMBER(7, 1, 0)
#    pragma clang diagnostic pop
#endif
                }
            }
        };

        template<onHost::concepts::ThreadSpec T_ThreadSpec, alpaka::concepts::KernelBundle T_KernelBundle>
        struct HasUserDefinedDynSharedMemBytes : std::true_type
        {
        };

        template<onHost::concepts::ThreadSpec T_ThreadSpec, alpaka::concepts::KernelBundle T_KernelBundle>
        requires(trait::GetDynSharedMemBytes<T_ThreadSpec, T_KernelBundle>::zeroSharedMemory == true)
        struct HasUserDefinedDynSharedMemBytes<T_ThreadSpec, T_KernelBundle> : std::false_type
        {
        };

        // required to return a compile time constant
        struct GetMaxThreadsPerBlock
        {
            template<
                alpaka::concepts::Api T_Api,
                alpaka::concepts::DeviceKind T_DeviceKind,
                alpaka::concepts::Executor T_Exec>
            struct Op
            {
                consteval uint32_t operator()(T_Api const, T_DeviceKind const, T_Exec const) const
                {
                    static_assert(
                        sizeof(T_Api) && false,
                        "Missing definition of GetMaxThreadsPerBlock for this combination of API, device kind, "
                        "and executor.");
                    return 1u;
                }
            };
        };

    } // namespace trait

    consteval bool isPlatformAvailable(alpaka::concepts::Api auto api)
    {
        return trait::IsPlatformAvailable::Op<std::decay_t<decltype(api)>>::value;
    }

    consteval bool isExecutorSupportedBy(auto executor, internal::concepts::DeviceHandle auto const& deviceHandle)
    {
        return trait::IsExecutorSupportedBy::Op<ALPAKA_TYPEOF(executor), ALPAKA_TYPEOF(deviceHandle)>::value;
    }

    constexpr auto supportedExecutors(
        internal::concepts::DeviceHandle auto const& deviceHandle,
        auto const listOfExecutors)
    {
        return meta::filter(
            // we can not use isExecutorSupportedBy() because gcc14 is stricter in the detection which functions can
            // be evaluated at compile time
            [&](auto executor) constexpr
            { return trait::IsExecutorSupportedBy::Op<ALPAKA_TYPEOF(executor), ALPAKA_TYPEOF(deviceHandle)>::value; },
            listOfExecutors);
    }

    /** Select a default executor for the given device.
     *
     * Picks the first executor (with the most parallelism) supported by the device out of all known executors.
     */
    constexpr auto defaultExecutor(internal::concepts::DeviceHandle auto const& deviceHandle)
    {
        return std::get<0>(supportedExecutors(deviceHandle, exec::allExecutors));
    }

    namespace detail
    {
        /** Device type an allocation target refers to.
         *
         * Allocation entry points accept either a device or a queue, both name the same device.
         */
        template<typename T_Target>
        struct AllocationDevice
        {
            using type = T_Target;
        };

        template<typename T_Target>
        requires requires(T_Target const& target) { target.getDevice(); }
        struct AllocationDevice<T_Target>
        {
            using type = ALPAKA_TYPEOF(std::declval<T_Target const&>().getDevice());
        };

        template<typename T_Target>
        using AllocationDevice_t = typename AllocationDevice<std::remove_cvref_t<T_Target>>::type;
    } // namespace detail

    /** Whether a device is able to honor a memory allocation property.
     *
     * memoryProperty::Default requests no placement at all and is therefore always accepted, every other property
     * has to be declared by the backend through trait::IsMemoryPropertySupportedBy.
     *
     * @tparam T_Property Memory property tag, e.g. ALPAKA_TYPEOF(memoryProperty::bestBandwidth).
     * @tparam T_Target Device handle, native device type or queue, e.g. ALPAKA_TYPEOF(device).
     */
    template<alpaka::concepts::MemoryProperty T_Property, typename T_Target>
    constexpr bool isMemoryPropertySupportedBy_v
        = std::same_as<std::remove_cvref_t<T_Property>, memoryProperty::Default>
          || trait::IsMemoryPropertySupportedBy::
              Op<std::remove_cvref_t<T_Property>, detail::AllocationDevice_t<T_Target>>::value;

    /** @copydoc isMemoryPropertySupportedBy_v
     *
     * @param property Memory property to query.
     * @param deviceOrQueue Device or queue the property would be applied to.
     */
    constexpr bool isMemoryPropertySupportedBy(
        alpaka::concepts::MemoryProperty auto property,
        auto const& deviceOrQueue)
    {
        alpaka::unused(property, deviceOrQueue);
        return isMemoryPropertySupportedBy_v<ALPAKA_TYPEOF(property), ALPAKA_TYPEOF(deviceOrQueue)>;
    }

    /** All memory properties the given device is able to honor.
     *
     * @param deviceOrQueue Device or queue handle.
     * @return Tuple of memory property tags, always contains memoryProperty::defaultProperty.
     */
    constexpr auto supportedMemoryProperties(auto const& deviceOrQueue)
    {
        alpaka::unused(deviceOrQueue);
        return meta::filter(
            // the variable template is used instead of isMemoryPropertySupportedBy() because gcc14 is stricter in
            // the detection which functions can be evaluated at compile time
            [](auto property) constexpr
            { return isMemoryPropertySupportedBy_v<ALPAKA_TYPEOF(property), ALPAKA_TYPEOF(deviceOrQueue)>; },
            memoryProperty::allProperties);
    }

    namespace detail
    {
        /** Left to right scan for the first property implemented by T_Device.
         *
         * The device is named by its type rather than passed as a value, so that an entry point which has no
         * device object at hand can use the same scan, see onHost::hostHasProperty().
         *
         * @tparam T_Device Device type to query, as resolved by AllocationDevice_t.
         */
        template<typename T_Device>
        constexpr alpaka::concepts::MemoryProperty auto firstSupportedPropertyFor()
        {
            // Unreachable, the callers reject an exhausted list at compile time. Present so that the recursion
            // terminates and the return type stays deducible while the diagnostic is reported.
            return memoryProperty::defaultProperty;
        }

        template<
            typename T_Device,
            alpaka::concepts::MemoryProperty T_FirstProperty,
            alpaka::concepts::MemoryProperty... T_Properties>
        constexpr alpaka::concepts::MemoryProperty auto firstSupportedPropertyFor(
            T_FirstProperty firstProperty,
            T_Properties... properties)
        {
            if constexpr(isMemoryPropertySupportedBy_v<T_FirstProperty, T_Device>)
            {
                alpaka::unused(properties...);
                return firstProperty;
            }
            else
            {
                alpaka::unused(firstProperty);
                return firstSupportedPropertyFor<T_Device>(properties...);
            }
        }
    } // namespace detail

    /** Pick the first memory property out of a preference list which the device implements.
     *
     * @details
     * The allocation functions reject a memory property which the device does not implement at compile time. This
     * helper is the way to express "use the best placement this device offers" instead: the properties are scanned
     * from left to right and the first one the device implements is returned. A property belonging to a different
     * kind of device is simply skipped, so one source stays portable across backends.
     *
     * The whole selection happens at compile time, the returned type is the selected property tag.
     *
     * @code{.cpp}
     * // compile time error, a GPU does not implement a NUMA placement preference
     * auto a = onHost::alloc<int>(gpuDevice, extents, memoryProperty::bestBandwidth);
     *
     * // returns memoryProperty::locality on a CPU device, because someGpuProperty is skipped
     * auto property = onHost::hasProperty(
     *     cpuDevice,
     *     someGpuProperty,
     *     memoryProperty::locality,
     *     memoryProperty::defaultProperty);
     * auto b = onHost::alloc<int>(cpuDevice, extents, property);
     * @endcode
     *
     * @attention The fallback is never implicit. If the device implements none of the listed properties the call is
     * a compile time error, so that a request is not quietly turned into something else. Accepting the backend's
     * default placement has to be written down by ending the list with memoryProperty::defaultProperty, which every
     * device implements.
     *
     * @attention A property which the device implements can still be unavailable on the machine the program runs
     * on, for example when hwloc cannot resolve it. That case is reported as a runtime warning on std::cerr and the
     * allocation falls back to the default placement.
     *
     * @param deviceOrQueue Device or queue the allocation will be performed on.
     * @param properties Memory properties in decreasing order of preference, at least one of which the device must
     * implement.
     * @return The first property of the list which the device implements.
     */
    template<typename T_Target, alpaka::concepts::MemoryProperty... T_Properties>
    constexpr alpaka::concepts::MemoryProperty auto hasProperty(
        T_Target const& deviceOrQueue,
        T_Properties... properties)
    {
        static_assert(
            (isMemoryPropertySupportedBy_v<T_Properties, T_Target> || ...),
            "This device implements none of the requested alpaka::memoryProperty tags. End the list with "
            "alpaka::memoryProperty::defaultProperty to state explicitly that the backend default placement is "
            "acceptable, or query onHost::supportedMemoryProperties(device) for the properties this device "
            "implements.");

        alpaka::unused(deviceOrQueue);
        return detail::firstSupportedPropertyFor<detail::AllocationDevice_t<T_Target>>(properties...);
    }

    /** Create a handle to the host controller device.
     *
     * Defined in onHost/DeviceSelector.hpp, which cannot be included here because it depends on this header.
     * Only a declaration is needed: hostHasProperty() is a template, so the deduced return type has to be
     * available at its point of instantiation, not here. The default template argument is supplied by the
     * definition.
     */
    template<typename T_DeferEvaluation>
    inline auto makeHostDevice();

    /** Pick the first memory property out of a preference list which the host device implements.
     *
     * @details
     * The companion of onHost::hasProperty() for allocHost() and allocHostLike(). Those take no device argument,
     * they always allocate on the host controller device (`api::Host` and `deviceKind::cpu`), so there is nothing
     * to hand to hasProperty(). This overload queries that device by type, no device object is constructed.
     *
     * The properties are scanned from left to right and the first one the host device implements is returned. That
     * keeps a call portable across build configurations, which matters on the host because the placement
     * preferences are only implemented in a build with hwloc.
     *
     * @code{.cpp}
     * // uses bestBandwidth where the build can carry it out, memoryProperty::defaultProperty otherwise
     * auto buffer = onHost::allocHost<int>(
     *     extents,
     *     onHost::hostHasProperty(memoryProperty::bestBandwidth, memoryProperty::defaultProperty));
     * @endcode
     *
     * @attention The fallback is never implicit, exactly as for onHost::hasProperty(). The call is a compile time
     * error only when the host device implements none of the listed properties, so a single supported property is
     * enough and the trailing memoryProperty::defaultProperty is needed only to survive a configuration in which
     * none of the preferences exists.
     *
     * @tparam T_DeferEvaluation Implementation detail, see the comment in the body. Leave at its default.
     * @param properties Memory properties in decreasing order of preference, at least one of which the host
     * device must implement.
     * @return The first property of the list which the host device implements.
     */
    template<typename T_DeferEvaluation = void, alpaka::concepts::MemoryProperty... T_Properties>
    constexpr alpaka::concepts::MemoryProperty auto hostHasProperty(T_Properties... properties)
    {
        using HostDevice = ALPAKA_TYPEOF(makeHostDevice<T_DeferEvaluation>());

        static_assert(
            (isMemoryPropertySupportedBy_v<T_Properties, HostDevice> || ...),
            "The host device implements none of the requested alpaka::memoryProperty tags. End the list with "
            "alpaka::memoryProperty::defaultProperty to state explicitly that the backend default placement is "
            "acceptable. On the host the placement preferences are only implemented in a build with hwloc.");

        return detail::firstSupportedPropertyFor<detail::AllocationDevice_t<HostDevice>>(properties...);
    }

    constexpr auto supportedDevices(auto const api)
    {
        return meta::filter(
            // we can not use isExecutorSupportedBy() because gcc14 is stricter in the detection which functions can
            // be evaluated at compile time
            [&](auto devTag) constexpr
            { return trait::IsDeviceSupportedBy::Op<ALPAKA_TYPEOF(devTag), ALPAKA_TYPEOF(api)>::value; },
            deviceKind::allDevices);
    }

    template<onHost::concepts::ThreadSpec T_ThreadSpec, alpaka::concepts::KernelBundle T_KernelBundle>
    constexpr uint32_t getDynSharedMemBytes(T_ThreadSpec spec, T_KernelBundle const& kernelBundle)
    {
        return trait::GetDynSharedMemBytes<T_ThreadSpec, T_KernelBundle>{}(spec, kernelBundle);
    }

    template<onHost::concepts::ThreadSpec T_ThreadSpec, alpaka::concepts::KernelBundle T_KernelBundle>
    consteval bool hasUserDefinedDynSharedMemBytes(T_ThreadSpec spec, T_KernelBundle const& kernelBundle)
    {
        alpaka::unused(spec, kernelBundle);
        return trait::HasUserDefinedDynSharedMemBytes<T_ThreadSpec, T_KernelBundle>::value;
    }

    /** A safe(ish) compile time lower bound on max threads per block for a given combination of API, device kind and
     * executor.
     *
     * Returns the minimum number of threads-per-block guaranteed to be supported across
     * all devices of the executor's backend family. The actual device may support more;
     * this is a conservative bound for compile-time clamping of block sizes.
     *
     * @attention Due to lmem, shared memory or register usage the actual limit could be lower. In this case
     * the kernel launched using this compile time max will fail at runtime with invalid kernel configuration. We can
     * not avoid this at compile time.
     *
     */
    template<alpaka::concepts::Api T_Api, alpaka::concepts::DeviceKind T_DeviceKind, alpaka::concepts::Executor T_Exec>
    consteval uint32_t getMaxThreadsPerBlock(T_Api api, T_DeviceKind deviceKind, T_Exec exec)
    {
        return trait::GetMaxThreadsPerBlock::Op<T_Api, T_DeviceKind, T_Exec>{}(api, deviceKind, exec);
    }

} // namespace alpaka::onHost
