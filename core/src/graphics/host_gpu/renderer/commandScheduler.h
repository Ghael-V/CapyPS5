// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <queue>
#include <stop_token>
#include <thread>
#include <vector>

#include <atomic>

namespace Libs::Graphics {

// Queue submissions so far (gpu_stats diagnostics).
extern std::atomic<uint64_t> g_submit_count;

class CommandScheduler {
public:
	CommandScheduler(RenderContext& context, GraphicContext& graphics);
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders);
	void           BeginRendering(const RenderState& state);
	void           EndRendering();
	void           Flush();
	void           Flush(SubmitInfo& submit);
	// After a draw or dispatch: submits what is recorded when the GPU runs out of work, so that it
	// does not wait for the end of a long command buffer. With `keep_pass`, never inside a render
	// pass, which a tiled GPU would have to store and load again.
	void           FlushForIdle(bool keep_pass);
	void           FlushAndWait();
	void           Finish();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {});
	// A command buffer outside the tick sequence, submitted and waited for at once (sparse
	// memory initialization, Buffer::CommitSparse).
	[[nodiscard]] vk::CommandBuffer BeginDetached();
	void                            SubmitDetached();
	// Deferred callbacks can observe an externally owned drain, but cannot initiate shutdown:
	// the priority runner cannot join itself.
	void                      Shutdown();
	void                      Wait(uint64_t tick);
	void                      PopPendingOperations();
	// Starts a draw, dispatch or other GPU operation: seals the held releases, then pops.
	void                      StartOperation();
	void                      DrainPriorityOperations();
	void                      WaitPriorityOperations(uint64_t tick);
	// Guest-memory completions use the priority queue; normal callbacks maintain GPU resources.
	void                      DeferOperation(Common::UniqueFunction<void>&& operation);
	// Releases a resource a draw or dispatch may already hold: it is stamped at the next
	// StartOperation, with the tick being recorded then, so it runs only after the command buffer
	// its handles reached has completed.
	void                      DeferRelease(Common::UniqueFunction<void>&& operation);
	// `range` is the guest memory the operation touches: an empty GuestRange {} for none (flips,
	// interrupts), std::nullopt for unknown (treated as touching everything).
	void                      DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
	                                                 std::optional<GuestRange> range = std::nullopt);
	// With a range, only operations that may touch that guest memory count.
	[[nodiscard]] bool        HasPendingPriorityOperations(std::optional<GuestRange> range = std::nullopt);
	// Runs after each guest-memory completion, so a guest queue waiting on it retries at once.
	void                      SetCompletionListener(std::function<void()> listener);
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	[[nodiscard]] bool Active() const noexcept { return m_command.m_registers != nullptr; }
	void                           CheckActive() const;
	CommandBuffer&                 Current();
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] uint64_t         KnownGpuTick() const noexcept { return m_master.KnownGpuTick(); }
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }

private:
	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		vk::CommandBuffer Commit();
		// A command buffer Commit never hands out.
		vk::CommandBuffer Reserve();

	private:
		static constexpr size_t GrowStep = 4;

		size_t Grow();

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		vk::CommandPool                m_pool = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
		std::optional<GuestRange>    affected_range = std::nullopt;
	};

	void BeginNext();
	void PriorityOperationsThread(std::stop_token stop);
	void QueueOperation(Common::UniqueFunction<void>&& operation, bool priority,
	                    std::optional<GuestRange> affected_range = std::nullopt);
	void SealReleasesLocked();
	void RunOperation(Common::UniqueFunction<void>&& operation);

	MasterSemaphore              m_master;
	RenderContext&               m_context;
	GraphicContext&              m_graphics;
	CommandPool                  m_command_pool;
	vk::CommandBuffer            m_detached_command = nullptr;
	vk::Fence                    m_detached_fence   = nullptr;
	CommandBuffer                m_command;
	DynamicState                 m_dynamic_state;
	uint64_t                     m_idle_tick = 0; // The command buffer m_idle_passes counts for.
	uint32_t                     m_idle_passes = 0; // Draws and dispatches in it.
	uint32_t                     m_idle_look   = 0; // The count at which to look at the GPU again.
	std::queue<PendingOperation> m_pending_operations;
	std::deque<PendingOperation> m_priority_operations;
	std::vector<Common::UniqueFunction<void>> m_unsealed_releases;
	std::mutex                   m_operation_mutex;
	std::condition_variable      m_operation_available;
	std::jthread                 m_priority_thread;
	bool                         m_priority_active      = false;
	uint64_t                     m_priority_active_tick = 0;
	std::optional<GuestRange>    m_priority_active_range;
	OperationState              m_operation_state      = OperationState::Open;
	std::function<void()>        m_completion_listener;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
