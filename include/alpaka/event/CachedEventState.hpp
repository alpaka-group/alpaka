/* Copyright 2026 Andrea Bocci
 * SPDX-License-Identifier: MPL-2.0
 */

#pragma once

#include "alpaka/core/Assert.hpp"

#include <atomic>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace alpaka::test
{
    //! Defined by the unit tests of the events, to read the state that alpaka tracks for a CUDA/HIP event and to call
    //! the single steps of its record(), isEventComplete() and wait().
    struct EventStateAccess;
} // namespace alpaka::test

namespace alpaka::uniform_cuda_hip::detail
{
    //! Tracks what alpaka knows about the state of a CUDA/HIP event, so that the event can answer without asking the
    //! runtime.
    //!
    //! The state is a 32-bit value:
    //!   kEmpty      the event was never recorded;
    //!   kWorking    a call that records the event is in progress. When N threads record the same event at the
    //!               same time the value is kWorking + N - 1: all the values from kWorking to kUnknown - 1 count
    //!               the calls in progress. One call more than these values can count makes the state kUnknown;
    //!   kUnknown    alpaka has stopped tracking the event, and asks the runtime every time. This happens when
    //!               the native handle of the event is given out, because the event can then be recorded without
    //!               alpaka knowing, and when a call that records the event fails. The state never leaves
    //!               kUnknown;
    //!   kPending    the event was recorded, and the runtime has not yet reported it as complete;
    //!   kComplete   the event was recorded, and the runtime has reported it as complete.
    //!
    //! This class does not call the runtime: the event passes its calls to the runtime as function objects to
    //! trackRecord(), trackIsComplete() and trackWait(). All the member functions can be called from different
    //! threads at the same time.
    class CachedEventState
    {
    public:
        using State = std::uint32_t;
        static constexpr State kEmpty = 0u;
        static constexpr State kWorking = 1u;
        static constexpr State kUnknown = 0xffff'fffdu;
        static constexpr State kPending = 0xffff'fffeu;
        static constexpr State kComplete = 0xffff'ffffu;

        //! Checks whether the event was never recorded.
        //!
        //! Only alpaka keeps track of this: for the runtime an event that was never recorded is complete.
        //! Returns false once the native handle of the event has been given out, as the event may then have been
        //! recorded without alpaka knowing.
        //!
        //! \return Whether the state is kEmpty.
        [[nodiscard]] auto isStateEmpty() const noexcept -> bool
        {
            return state() == kEmpty;
        }

        //! Checks whether alpaka knows that the event was recorded and has not yet seen it complete.
        //!
        //! The runtime is not queried: the event may be complete already.
        //!
        //! \return Whether the state is kPending.
        [[nodiscard]] auto isCachedStatePending() const noexcept -> bool
        {
            return state() == kPending;
        }

        //! Checks whether alpaka knows that the event was recorded and is complete.
        //!
        //! The runtime is not queried. False does not mean that the event is not complete: use alpaka::isComplete()
        //! for that.
        //!
        //! \return Whether the state is kComplete.
        [[nodiscard]] auto isCachedStateComplete() const noexcept -> bool
        {
            return state() == kComplete;
        }

    protected:
        CachedEventState() = default;
        ~CachedEventState() = default;

        CachedEventState(CachedEventState const&) = delete;
        auto operator=(CachedEventState const&) -> CachedEventState& = delete;

        CachedEventState(CachedEventState&&) = delete;
        auto operator=(CachedEventState&&) -> CachedEventState& = delete;

        //! Records the event, keeping track of its state.
        //!
        //! While doRecord is running, trackIsComplete() and trackWait() always ask the runtime and do not remember its
        //! answer: until the call returns, the runtime may still answer for the previous time the event was recorded.
        //! When doRecord returns the state becomes kPending. If other threads are recording the same event at the
        //! same time, it becomes kPending when the last of their calls returns.
        //! If doRecord throws, alpaka cannot tell whether the event was recorded: the state becomes kUnknown, and the
        //! exception is passed on.
        //! If the state is kUnknown, it stays kUnknown.
        //!
        //! \param doRecord A function object that asks the runtime to record the event (cudaEventRecord,
        //! hipEventRecord).
        template<typename TRecord>
        auto trackRecord(TRecord&& doRecord) -> void
        {
            recordBegin();
            try
            {
                std::forward<TRecord>(doRecord)();
            }
            catch(...)
            {
                markAsUnknown();
                throw;
            }
            recordEnd();
        }

        //! Checks whether the event is complete, keeping track of its state. An event that was never recorded is
        //! complete.
        //!
        //! If the state is kEmpty or kComplete, returns true without calling doQuery.
        //! Otherwise calls doQuery and returns its result. If the state was kPending and the event is complete, the
        //! state becomes kComplete, unless the event was recorded again, or its native handle given out, while
        //! doQuery was running.
        //!
        //! \param doQuery A function object that asks the runtime whether the event is complete (cudaEventQuery,
        //! hipEventQuery), and returns true if it is.
        //! \return Whether the event is complete.
        template<typename TQuery>
        [[nodiscard]] auto trackIsComplete(TQuery&& doQuery) const -> bool
        {
            auto const word = m_state.load(std::memory_order_acquire);
            if(word.state == kEmpty || word.state == kComplete)
            {
                return true;
            }
            if(!std::forward<TQuery>(doQuery)())
            {
                return false;
            }
            markAsComplete(word);
            return true;
        }

        //! Waits for the event to complete, keeping track of its state.
        //!
        //! If the state is kEmpty or kComplete, returns without calling doSynchronize.
        //! Otherwise calls doSynchronize. If the state was kPending it then becomes kComplete, unless the event was
        //! recorded again, or its native handle given out, while doSynchronize was running.
        //!
        //! \param doSynchronize A function object that asks the runtime to block until the event is complete
        //! (cudaEventSynchronize, hipEventSynchronize).
        template<typename TSynchronize>
        auto trackWait(TSynchronize&& doSynchronize) const -> void
        {
            auto const word = m_state.load(std::memory_order_acquire);
            if(word.state == kEmpty || word.state == kComplete)
            {
                return;
            }
            std::forward<TSynchronize>(doSynchronize)();
            markAsComplete(word);
        }

        //! Stops tracking the event: the state becomes kUnknown, and stays kUnknown.
        //!
        //! Call it when the native handle of the event is given out.
        auto markAsUnknown() const noexcept -> void
        {
            // An unconditional store is enough. Every other update is a compare-and-exchange that expects a state
            // different from kUnknown, so it fails after this store, and none of them leaves kUnknown. The record
            // counter is not used any more: it only tells one kPending from another.
            m_state.store(Word{kUnknown, 0u}, std::memory_order_release);
        }

    private:
        //! Lets the tests read the state, and call the single steps of trackRecord(), trackIsComplete() and
        //! trackWait().
        friend struct ::alpaka::test::EventStateAccess;

        //! Reads the current state.
        //!
        //! \return kEmpty, kUnknown, kPending or kComplete, or a value from kWorking to kUnknown - 1 while the event
        //! is being recorded.
        [[nodiscard]] auto state() const noexcept -> State
        {
            return m_state.load(std::memory_order_acquire).state;
        }

        //! Marks the start of a call that records the event: counts one more call in progress.
        auto recordBegin() noexcept -> void
        {
            auto word = m_state.load(std::memory_order_acquire);
            while(word.state != kUnknown)
            {
                auto const current = word.state;
                // If no call is in progress this is the first one: kWorking. Otherwise count one more; counting
                // past kUnknown - 1 gives kUnknown.
                auto const next
                    = (current == kEmpty || current == kPending || current == kComplete) ? kWorking : current + 1u;
                if(m_state.compare_exchange_weak(
                       word,
                       Word{next, word.records},
                       std::memory_order_acq_rel,
                       std::memory_order_acquire))
                {
                    break;
                }
            }
        }

        //! Marks the end of a call that records the event: counts one call less, and makes the event pending if
        //! it was the last one in progress.
        auto recordEnd() noexcept -> void
        {
            auto word = m_state.load(std::memory_order_acquire);
            while(word.state != kUnknown)
            {
                auto const current = word.state;
                ALPAKA_ASSERT(current >= kWorking && current < kUnknown);
                // Other calls are still in progress: count one less.
                auto next = Word{current - 1u, word.records};
                if(current == kWorking)
                {
                    // This was the only call in progress: the event is now pending. The record counter changes,
                    // so that a trackIsComplete() or a trackWait() that read the state before this call cannot store
                    // kComplete for it. Only the change matters: the counter may wrap around.
                    next = Word{kPending, word.records + 1u};
                }
                if(m_state.compare_exchange_weak(word, next, std::memory_order_acq_rel, std::memory_order_acquire))
                {
                    break;
                }
            }
        }

        //! The state and the record counter, stored together in one atomic object.
        //!
        //! The record counter changes every time the event becomes kPending. trackIsComplete() and trackWait() read
        //! this object, call the runtime, and then store kComplete only if the whole object is still the same.
        //! With the state alone they could not tell the kPending they read from a later kPending, after the event
        //! was recorded again, and would mark the new record as complete with an answer about the old one.
        //!
        //! The alignment is that of a 64-bit integer: with the alignment of its members (4 bytes), clang does not
        //! inline the atomic operations on this 8-byte object, and calls libatomic instead.
        struct alignas(std::uint64_t) Word
        {
            State state;
            std::uint32_t records;
        };

        // compare_exchange compares all the bytes of the object: there must be no padding bytes among them.
        static_assert(std::has_unique_object_representations_v<Word>);
        static_assert(std::atomic<Word>::is_always_lock_free);

        //! Marks the event as complete, if nothing has happened to it since seen was read.
        //!
        //! The state becomes kComplete only if it was kPending and the whole object is still the same: if the
        //! event was recorded again in the meantime, or its native handle given out, the answer of the runtime
        //! was about the previous record, and nothing is changed.
        //!
        //! \param seen The state and the record counter that trackIsComplete() or trackWait() read before calling the
        //! runtime.
        auto markAsComplete(Word seen) const noexcept -> void
        {
            if(seen.state == kPending)
            {
                m_state.compare_exchange_strong(
                    seen,
                    Word{kComplete, seen.records},
                    std::memory_order_acq_rel,
                    std::memory_order_relaxed);
            }
        }

        mutable std::atomic<Word> m_state{Word{kEmpty, 0u}};
    };
} // namespace alpaka::uniform_cuda_hip::detail
