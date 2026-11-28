// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <stop_token>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>

namespace Libs::Graphics {

// Adds an event to the GPU sync ring dumped on stalls (SuspendPoint stall dump).
void GpuSyncRecord(const char* what, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0);

struct SuspendPointSync {
	std::mutex              m_mutex;
	std::condition_variable m_cv;
	bool                    m_ready = true;

	// Returns false (without consuming anything) if the GPU did not reach the point in time.
	bool Acquire(std::chrono::milliseconds timeout) {
		std::unique_lock<std::mutex> lock(m_mutex);
		if (!m_cv.wait_for(lock, timeout, [this] { return m_ready; })) {
			return false;
		}
		m_ready = false;
		return true;
	}

	void Acquire() {
		std::unique_lock<std::mutex> lock(m_mutex);
		m_cv.wait(lock, [this] { return m_ready; });
		m_ready = false;
	}

	void Release() {
		std::lock_guard<std::mutex> lock(m_mutex);
		m_ready = true;
		m_cv.notify_one();
	}
};

class RenderContext;

class GuestGpu final {
public:
	explicit GuestGpu(RenderContext& renderer);
	~GuestGpu();
	KYTY_CLASS_NO_COPY(GuestGpu);

	void               Shutdown();
	[[nodiscard]] bool IsStopping();
	void               SendCommand(Common::UniqueFunction<void>&& command);
	void               SendCommandSync(Common::UniqueFunction<void>&& command);
	// Retries blocked submissions now instead of after the 100 ms stall timeout.
	void               Wake();

	// Submitted command memory is borrowed and must remain valid until GPU execution completes.
	void Submit(std::span<const uint32_t> draw_commands,
	            std::span<const uint32_t> constant_commands);
	void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands);
	void SubmitFlipPreparation(uint64_t request_id);
	// Insert an ordered graphics drain; only a previous suspend point can block the caller.
	void SuspendPoint();
	// Wait for guest command processing, including all compute queues (not native GPU completion).
	void              WaitForIdle();
	[[nodiscard]] int GetFrameNum() const;

	[[nodiscard]] static bool IsGpuThread() noexcept;

	// Commands sent from other threads (SendCommand). The GPU thread drains them between packets
	// and while it waits for a flip queue slot.
	void               ProcessCommands();
	[[nodiscard]] bool HasPendingCommands() const;

private:
	static constexpr uint32_t ComputePipeCount     = 7;
	static constexpr uint32_t QueuesPerComputePipe = 8;
	static constexpr uint32_t ComputeQueueCount    = ComputePipeCount * QueuesPerComputePipe;
	static constexpr uint32_t ComputeQueueBase     = 0x20;
	static constexpr uint32_t QueueCount           = 1 + ComputeQueueCount;

	enum class SubmissionType { Graphics, Compute, FlipPreparation, SuspendPoint };

	struct Submission {
		SubmissionType            type     = SubmissionType::Graphics;
		uint32_t                  queue_id = 0;
		std::span<const uint32_t> commands;
		std::span<const uint32_t> constant_commands;
		Pm4Execution              command_execution;
		Pm4Execution              constant_execution;
		bool                      started           = false;
		bool                      command_complete  = false;
		bool                      constant_complete = false;
		bool                      blocked           = false;
		uint64_t                  flip_request_id   = 0;
		uint64_t                  prefetch_id       = 0; // nonzero: the draw prefetch follows it
	};

	// Draw prefetch (`debug.capy.prefetch 1`, before the game starts): a thread runs ahead through
	// each graphics submission with its own register state and materializes the shader resources
	// of its draws; the GPU thread takes the results that still hold.
	struct PrefetchJob {
		uint64_t                  id = 0;
		std::span<const uint32_t> commands;
	};
	void PrefetchRun(std::stop_token stop);
	void PrefetchSubmission(const PrefetchJob& job, std::stop_token stop);

	void              Enqueue(Submission submission);
	// Returns whether the submission finished; `progressed` reports whether it ran any packet.
	bool              Process(Submission& submission, bool& progressed);
	static void       ThreadRun(void* data);
	CommandProcessor& GetProcessor(uint32_t queue_id);

	RenderContext&                                 m_renderer;
	Common::Mutex                                  m_queue_mutex;
	std::mutex                                     m_shutdown_mutex;
	Common::CondVar                                m_work_available;
	Common::CondVar                                m_idle;
	std::array<std::deque<Submission>, QueueCount> m_queues;
	std::deque<Common::UniqueFunction<void>>       m_commands;
	std::atomic_uint32_t                           m_pending_commands {0};
	uint32_t                                       m_next_queue        = 0;
	uint32_t                                       m_submission_count  = 0;
	bool                                           m_processing        = false;
	bool                                           m_wake_pending      = false;
	bool                                           m_accepting         = true;
	bool                                           m_stopping          = false;
	bool                                           m_shutdown_complete = false;
	// Completion callbacks can outlive GuestGpu during renderer shutdown.
	std::shared_ptr<SuspendPointSync> m_suspend_point_ready =
	    std::make_shared<SuspendPointSync>();

	std::unique_ptr<CommandProcessor>                                m_gfx_cp;
	std::array<std::unique_ptr<CommandProcessor>, ComputeQueueCount> m_compute_cp;

	uint64_t        m_submit_id = 0;
	std::unique_ptr<CommandProcessor> m_prefetch_cp;
	// The GPU thread's registers as it starts a submission: the prefetch takes them whenever it
	// lost track of its own (it gave up a submission the GPU thread finished first).
	struct PrefetchRegisters {
		uint64_t       id = 0;
		HW::Context    ctx;
		HW::Shader     sh;
		HW::UserConfig ucfg;
	};
	std::mutex        m_prefetch_registers_mutex;
	PrefetchRegisters m_prefetch_registers;
	bool              m_prefetch_lost = true; // prefetch thread only
	std::mutex                        m_prefetch_mutex;
	std::condition_variable           m_prefetch_available;
	std::deque<PrefetchJob>           m_prefetch_jobs;
	uint64_t                          m_next_prefetch_id = 0;
	std::jthread                      m_prefetch_thread;
	std::atomic_int m_done_num  = 0;
	std::jthread    m_thread;

	friend class CommandProcessor;
};
} // namespace Libs::Graphics

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_ */
