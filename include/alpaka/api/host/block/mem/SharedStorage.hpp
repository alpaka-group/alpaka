/* Copyright 2022 Jeffrey Kelling, Rene Widera, Bernhard Manfred Gruber
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/Assert.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef ALPAKA_BLOCK_SHARED_DYN_MEMBER_ALLOC_KIB
#    define ALPAKA_BLOCK_SHARED_DYN_MEMBER_ALLOC_KIB 64u
#endif

namespace alpaka::onAcc::cpu::detail
{
    //! Implementation of static block shared memory provider.
    //!
    //! externally allocated fixed-size memory, likely provided by BlockSharedMemDynMember.
    template<std::size_t T_minDataAlignBytes>
    class SharedStorage
    {
        struct alignas(T_minDataAlignBytes) MetaData
        {
            //! Unique id if the next data chunk.
            size_t id = 0u;
            //! Offset to the next meta data header, relative to m_mem.
            //! To access the meta data header the offset must by aligned first.
            std::uint32_t offset = 0u;
        };

        static constexpr std::uint32_t metaDataSize = sizeof(MetaData);

    public:
        SharedStorage() = default;

        template<typename T>
        void alloc(size_t id) const
        {
            allocChunk<T>(id, sizeof(T));
        }

        template<typename T>
        void allocDynamic(size_t id, uint32_t numBytes) const
        {
            allocChunk<T>(id, numBytes);
        }

        //! Give the pointer to an exiting variable
        //!
        //! @tparam T type of the variable
        //! @param id unique id of the variable
        //! @param numBytes size of the variable's data chunk: sizeof(T), or the numBytes passed to allocDynamic()
        //! @return nullptr if variable with id not exists
        template<typename T>
        auto getVarPtr(size_t id, std::uint32_t numBytes = sizeof(T)) const -> T*
        {
            // Offset in bytes to the next unaligned meta data header behind the variable.
            std::uint32_t off = 0;

            // Iterate over allocated data only
            while(off < m_allocdBytes)
            {
                // Adjust offset to be aligned
                std::uint32_t const alignedMetaDataOffset
                    = varChunkEnd<MetaData>(off, sizeof(MetaData)) - static_cast<std::uint32_t>(sizeof(MetaData));
                ALPAKA_ASSERT_ACC(
                    (alignedMetaDataOffset + static_cast<std::uint32_t>(sizeof(MetaData))) <= m_allocdBytes);
                auto* metaDataPtr = reinterpret_cast<MetaData*>(data() + alignedMetaDataOffset);
                off = metaDataPtr->offset;

                if(metaDataPtr->id == id)
                    return reinterpret_cast<T*>(&data()[off - numBytes]);
            }

            // Variable not found.
            return nullptr;
        }

        //! Get last allocated variable.
        //!
        //! @param numBytes size of the variable's data chunk: sizeof(T), or the numBytes passed to allocDynamic()
        template<typename T>
        auto getLatestVarPtr(std::uint32_t numBytes = sizeof(T)) const -> T*
        {
            return reinterpret_cast<T*>(&data()[m_allocdBytes - numBytes]);
        }

    private:
        uint8_t* data() const
        {
            return m_data.data();
        }

        //! Byte offset to the end of the memory chunk
        //!
        //! Calculate bytes required to store a type with a aligned starting address in m_mem.
        //! The start offset to the origin of the user data chunk is `result - numBytes`.
        //! The padding is always before the origin of the user data chunk and can be zero byte.
        //!
        //! \tparam T type should fit into the chunk
        //! \param byteOffset Current byte offset.
        //! \param numBytes Number of bytes to allocate, should be at least sizeof(T).
        //! \result Byte offset to the end of the data chunk, relative to m_mem..
        template<typename T>
        auto varChunkEnd(uint32_t byteOffset, std::size_t numBytes) const -> std::size_t
        {
            auto const ptr = reinterpret_cast<std::size_t>(data() + byteOffset);
            constexpr size_t align = std::max(T_minDataAlignBytes, alignof(T));
            std::size_t const newPtrAdress = ((ptr + align - 1u) / align) * align + numBytes;
            return newPtrAdress - reinterpret_cast<std::size_t>(data());
        }

        //! Allocate a meta data header followed by a data chunk of numBytes.
        //!
        //! The state is only changed if the allocation succeeds, a failed allocation leaves the meta data chain
        //! unchanged.
        template<typename T>
        void allocChunk(size_t id, std::size_t numBytes) const
        {
            if(numBytes > totalSharedBytes)
                throw std::runtime_error(
                    "CPU block shared memory request of " + std::to_string(numBytes)
                    + " bytes exceeds sharedMemPerBlockBytes (" + std::to_string(totalSharedBytes) + ")");

            // Add meta data chunk in front of the user data
            std::uint32_t const metaDataEnd = checkedVarChunkEnd<MetaData>(m_allocdBytes, sizeof(MetaData));
            // Allocate variable
            std::uint32_t const dataEnd = checkedVarChunkEnd<T>(metaDataEnd, numBytes);

            // Update meta data with id and offset for the allocated variable.
            auto* meta = reinterpret_cast<MetaData*>(data() + metaDataEnd - sizeof(MetaData));
            meta->id = id;
            meta->offset = dataEnd;
            m_allocdBytes = dataEnd;
        }

        //! Same as varChunkEnd() but fails if the chunk does not fit into the storage.
        //!
        //! The check is not an assert: with NDEBUG an overflow would silently write past the end of m_data, which
        //! lives on the stack of the executor.
        template<typename T>
        auto checkedVarChunkEnd(uint32_t byteOffset, std::size_t numBytes) const -> std::uint32_t
        {
            // byteOffset never exceeds storageBytes, reject large requests before the addition can wrap
            bool const sizeFits = numBytes <= storageBytes - byteOffset;
            std::size_t const end = sizeFits ? varChunkEnd<T>(byteOffset, numBytes) : std::size_t{0u};
            if(!sizeFits || end > storageBytes)
                throw std::runtime_error(
                    "CPU block shared memory exhausted: a chunk of " + std::to_string(numBytes) + " bytes (alignment "
                    + std::to_string(std::max(T_minDataAlignBytes, alignof(T))) + ") does not fit into the remaining "
                    + std::to_string(storageBytes - byteOffset) + " bytes of the storage (sharedMemPerBlockBytes is "
                    + std::to_string(totalSharedBytes) + ")");
            return static_cast<std::uint32_t>(end);
        }

        //! Shared memory bytes usable by the user, reported as DeviceProperties::sharedMemPerBlockBytes.
        static constexpr std::uint32_t totalSharedBytes
            = static_cast<std::uint32_t>(ALPAKA_BLOCK_SHARED_DYN_MEMBER_ALLOC_KIB << 10u);

        //! Alignment of the backing storage, at least the alignment of the meta data headers.
        static constexpr std::size_t storageAlignment = std::max(T_minDataAlignBytes, alignof(std::max_align_t));

        //! Largest chunk alignment covered by the storage reserve.
        //!
        //! Chunks of types with a larger alignment are still supported but can not use the full
        //! sharedMemPerBlockBytes.
        static constexpr std::size_t reservedAlignment = std::max(storageAlignment, std::size_t{128u});

        //! Size of the backing storage.
        //!
        //! Each chunk is preceded by a meta data header and alignment padding. Reserve room for the header and the
        //! padding of one chunk with an alignment up to reservedAlignment so that a kernel can use the full
        //! sharedMemPerBlockBytes, e.g. as dynamic shared memory, as it can on GPU devices.
        static constexpr std::uint32_t storageBytes
            = totalSharedBytes + static_cast<std::uint32_t>(sizeof(MetaData) + reservedAlignment);
        //! Memory layout
        //! |Header|Padding|Variable|Padding|Header|....uninitialized Data ....
        //! Size of padding can be zero if data after padding is already aligned.
        alignas(storageAlignment) mutable std::array<uint8_t, storageBytes> m_data;

        //! Offset in bytes relative to m_mem to next free data area.
        //! The last aligned before the free area is always a meta data header.
        mutable std::uint32_t m_allocdBytes = 0u;
    };
} // namespace alpaka::onAcc::cpu::detail
