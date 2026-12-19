// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/guest_gpu/graphicsRun.h"
#include <fmt/format.h>
#include <string>
#if defined(__ANDROID__) || defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#include "common/assert.h"
#include "common/debugFlags.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/telemetry.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/gpuProfiler.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/recompiler/HostFeatures.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "libs/agc.h"
#include "libs/errno.h"

#include <algorithm>
#include <condition_variable>
#include <array>
#include <atomic>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__ANDROID__) || defined(ANDROID)
#include <android/log.h>
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, "CapyPS5-Gpu", __VA_ARGS__)
#else
#define ALOGI(...) std::printf(__VA_ARGS__)
#endif

namespace Libs::Graphics {

// ---- Synchronization event ring --------------------------------------------------------------
// The last sync-relevant events (waits, label writes, submissions) with timestamps and the
// stream that produced them. Dumped when a WAIT_REG_MEM times out to show who blocked whom.
namespace {
struct SyncEvent {
	uint64_t    t_us;
	const char* what;
	const char* stream;
	uint64_t    a, b, c;
};
constexpr uint32_t                     kSyncRingSize = 256;
std::array<SyncEvent, kSyncRingSize>   g_sync_ring {};
std::atomic<uint32_t>                  g_sync_pos {0};
std::atomic<uint32_t>                  g_sync_dumps {0};
thread_local const char*               g_sync_stream = "cpu";

uint64_t SyncNowUs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

void SyncRecord(const char* what, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0) {
	g_sync_ring[g_sync_pos.fetch_add(1, std::memory_order_relaxed) % kSyncRingSize] = {
	    SyncNowUs(), what, g_sync_stream, a, b, c};
}

void SyncDump(const char* reason) {
	if (g_sync_dumps.fetch_add(1) >= 3) {
		return;
	}
	const auto pos = g_sync_pos.load();
	const auto now = SyncNowUs();
#if defined(__ANDROID__)
	__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Sync", "=== %s: last %u sync events ===", reason, kSyncRingSize);
	for (uint32_t i = 0; i < kSyncRingSize; i++) {
		const auto& e = g_sync_ring[(pos + i) % kSyncRingSize];
		if (e.what == nullptr) {
			continue;
		}
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Sync", "%8.3f ms %-10s %-22s a=0x%llx b=0x%llx c=0x%llx",
		                    static_cast<double>(static_cast<int64_t>(e.t_us - now)) / 1000.0, e.stream, e.what,
		                    static_cast<unsigned long long>(e.a), static_cast<unsigned long long>(e.b),
		                    static_cast<unsigned long long>(e.c));
	}
#else
	(void)pos;
	(void)now;
#endif
}
} // namespace

void GpuSyncRecord(const char* what, uint64_t a, uint64_t b, uint64_t c) {
	SyncRecord(what, a, b, c);
}

static thread_local CommandProcessor* g_current_processor = nullptr;
static thread_local Pm4Execution*     g_current_execution = nullptr;
static thread_local bool              g_gpu_thread        = false;
static thread_local GuestGpu*         g_gpu_state         = nullptr;

struct DrawIndirectArgs {
	uint32_t vertex_count_per_instance;
	uint32_t instance_count;
	uint32_t start_vertex_location;
	uint32_t start_instance_location;
};

struct DrawIndexedIndirectArgs {
	uint32_t index_count_per_instance;
	uint32_t instance_count;
	uint32_t start_index_location;
	uint32_t base_vertex_location;
	uint32_t start_instance_location;
};

static bool GraphicsRunDebugDumpEnabled() {
	return Config::GraphicsDebugDumpEnabled() &&
	       Config::GetPrintfDirection() != Config::LogDirection::Silent;
}

GuestGpu::GuestGpu(RenderContext& renderer): m_renderer(renderer) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	GraphicsInitJmpTables();
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_gfx_cp->Reset();
	m_prefetch_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_prefetch_cp->Reset();
	m_thread = std::jthread(ThreadRun, this);
	// Label writes land when the host GPU finishes; a queue blocked on one should not sleep out
	// the 100 ms stall timeout.
	m_renderer.GetCommandScheduler().SetCompletionListener([this] { Wake(); });
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	m_renderer.GetCommandScheduler().SetCompletionListener({});
	if (m_prefetch_thread.joinable()) {
		m_prefetch_thread.request_stop();
		m_prefetch_available.notify_all();
		m_prefetch_thread.join();
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_available.SignalAll();
	}
	if (m_thread.joinable()) {
		m_thread.join();
	}
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		EXIT_IF(!m_accepting);
		m_commands.push_back(std::move(command));
		m_pending_commands.fetch_add(1, std::memory_order_release);
		m_work_available.Signal();
	}
	// The GPU thread may be asleep in the flip queue until the next Vblank rather than waiting
	// for work: wake it there too, so a ~5 us command does not wait up to a whole flip interval.
	m_renderer.GetVideoOut().NotifyGpuCommandQueued();
}

void GuestGpu::Wake() {
	Common::LockGuard lock(m_queue_mutex);
	m_wake_pending = true;
	m_work_available.Signal();
}

void GuestGpu::ProcessCommands() {
	EXIT_IF(!IsGpuThread());
	while (HasPendingCommands()) {
		Common::UniqueFunction<void> command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		command();
	}
}

bool GuestGpu::HasPendingCommands() const {
	return m_pending_commands.load(std::memory_order_acquire) != 0;
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		if (m_stopping) {
			return;
		}
	}
	auto done = std::make_shared<std::binary_semaphore>(0);
	SendCommand([operation = std::move(command), done]() mutable {
		operation();
		done->release();
	});
	// Callers use the command's results, so never return before it ran. Report long stalls.
	if (!done->try_acquire_for(std::chrono::seconds(3))) {
#if defined(__ANDROID__) || defined(ANDROID)
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gpu",
		                    "GuestGpu::SendCommandSync: GPU thread busy for >3 s, still waiting");
#endif
		done->acquire();
	}
}

void GuestGpu::Submit(std::span<const uint32_t> draw_commands,
                      std::span<const uint32_t> constant_commands) {
	if (draw_commands.empty()) {
		return;
	}
	Submission submission;
	submission.type              = SubmissionType::Graphics;
	submission.queue_id          = 0;
	submission.commands          = draw_commands;
	submission.constant_commands = constant_commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

	const auto compute_queue = queue - ComputeQueueBase;
	Submission submission;
	submission.type     = SubmissionType::Compute;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
}

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	SyncRecord("SuspendPoint wait");
	// Never continue before the GPU reached the point: a timeout here (the old Android code used
	// 50 ms) lets the guest CPU recycle command buffers the GPU thread has not parsed yet, which
	// corrupts the PM4 stream (flicker, crashes on garbage addresses). Only report long stalls.
	if (!m_suspend_point_ready->Acquire(std::chrono::milliseconds(2000))) {
#if defined(__ANDROID__) || defined(ANDROID)
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gpu",
		                    "SuspendPoint: GPU busy for >2 s, still waiting");
#endif
		SyncDump("SuspendPoint stall");
		GpuProfiler::ReportHang();
		m_suspend_point_ready->Acquire();
	}
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	EXIT_IF(queue_id >= QueueCount);
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
	}
	return *processor;
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_saved_ctx.Reset();
	m_context_state_pushed             = false;
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances                    = 1;
	m_predicate_skip                   = false;
	m_user_data_marker                 = HW::UserSgprType::Unknown;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;

	std::memset(m_const_ram, 0, sizeof(m_const_ram));
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_context_state_pushed);
			m_saved_ctx            = m_ctx;
			m_context_state_pushed = true;
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_context_state_pushed);
			m_ctx                  = m_saved_ctx;
			m_saved_ctx            = {};
			m_context_state_pushed = false;
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_context_state_pushed);
			m_saved_ctx            = m_ctx;
			m_context_state_pushed = true;
			m_ctx.Reset();
			break;
		default:
			LOGF("unknown context state operation: %u\n", static_cast<uint32_t>(operation));
			break;
	}
}

void CommandProcessor::BufferInit() {
	m_draws = 0;
	GetScheduler().Begin(m_ctx, m_ucfg, m_sh_ctx);
}

// Submits the recorded work every N draws so the host GPU starts before a long buffer ends.
// `setprop debug.capy.flush_draws N` (0, the default, is off): it can lower frame time in games
// that send a whole frame as one command buffer, at some submit overhead.
void CommandProcessor::CountDraw() {
	static Common::DebugFlags::CachedValue flush_draws("debug.capy.flush_draws", 0);
	const auto                             every = flush_draws.Get();
	if (every <= 0) {
		return;
	}
	if (m_draws >= static_cast<uint32_t>(every)) {
		GetScheduler().Flush();
		m_draws = 0;
	}
	m_draws++;
}

// After each draw or dispatch: `setprop debug.capy.flush_idle 1` submits the recorded work when the
// GPU has run out of it, between render passes only; 2 also inside them. 0 (the default) is off.
void CommandProcessor::FlushIfIdle() {
	static Common::DebugFlags::CachedValue flush_idle("debug.capy.flush_idle", 0);
	const auto                             mode = flush_idle.Get();
	if (mode > 0) {
		GetScheduler().FlushForIdle(mode == 1);
	}
}

void CommandProcessor::BufferFlush() {
	if (Common::DebugFlags::Enabled(Common::DebugFlags::IdleAfterFlush)) {
		GetScheduler().Finish();
		return;
	}
	GetScheduler().Flush();
}

void CommandProcessor::BufferWait() {
	BufferInit();
	GetScheduler().Finish();
}

void CommandProcessor::ResetDeCe() {
	m_de_count    = 0;
	m_ce_count    = 0;
	m_ce_complete = false;
}

void CommandProcessor::WaitCe() {
	if (m_ce_count <= m_de_count && !m_ce_complete) {
		if (g_current_execution != nullptr && g_current_execution->m_wait_retries++ == 0) {
			SyncRecord("WAIT_ON_CE_COUNTER wait", m_ce_count, m_de_count);
		}
		SuspendPm4();
	} else if (g_current_execution != nullptr) {
		g_current_execution->m_wait_retries = 0;
	}
}

void CommandProcessor::WaitDeDiff(uint32_t diff) {
	EXIT_IF(m_de_count > m_ce_count);
	if (m_ce_count - m_de_count >= diff) {
		if (g_current_execution != nullptr && g_current_execution->m_wait_retries++ == 0) {
			SyncRecord("WAIT_ON_DE_COUNTER_DIFF wait", m_ce_count, m_de_count, diff);
		}
		SuspendPm4();
	} else if (g_current_execution != nullptr) {
		g_current_execution->m_wait_retries = 0;
	}
}

void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		if (g_current_execution != nullptr && g_current_execution->m_wait_retries++ == 0) {
			SyncRecord("REWIND wait");
		}
		SuspendPm4();
	} else if (g_current_execution != nullptr) {
		g_current_execution->m_wait_retries = 0;
	}
}

void CommandProcessor::IncrementDe() {
	m_de_count++;
}

void CommandProcessor::IncrementCe() {
	m_ce_count++;
}

void CommandProcessor::WriteConstRam(uint32_t offset, const uint32_t* src, uint32_t dw_num) {
	constexpr uint32_t kDwords = sizeof(m_const_ram) / sizeof(m_const_ram[0]);
	if (dw_num > kDwords || offset / 4 > kDwords - dw_num) {
		Common::DebugFlags::NoteOnce("CapyPS5-PM4", (static_cast<uint64_t>(offset) << 32u) | dw_num,
		                            "WriteConstRam out of range: offset=%u dw_num=%u (const ram holds %u dwords)",
		                            offset, dw_num, kDwords);
		return;
	}
	memcpy(m_const_ram + offset / 4, src, static_cast<size_t>(dw_num) * 4);
}

void CommandProcessor::DumpConstRam(uint32_t* dst, uint32_t offset, uint32_t dw_num) {
	constexpr uint32_t kDwords = sizeof(m_const_ram) / sizeof(m_const_ram[0]);
	if (dw_num > kDwords || offset / 4 > kDwords - dw_num) {
		Common::DebugFlags::NoteOnce("CapyPS5-PM4", (static_cast<uint64_t>(offset) << 32u) | dw_num,
		                            "DumpConstRam out of range: offset=%u dw_num=%u (const ram holds %u dwords)",
		                            offset, dw_num, kDwords);
		return;
	}
	Libs::LibKernel::Memory::NoteEmulatorGuestWrite(reinterpret_cast<uint64_t>(dst), static_cast<uint64_t>(dw_num) * 4u);
	memcpy(dst, m_const_ram + offset / 4, static_cast<size_t>(dw_num) * 4);
}

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default:
			LOGF("unknown wait compare function: %" PRIu32 ", defaulting to true\n", func);
			return true;
	}

	return false;
}

// Label and memory writes any queue has made (END_OF_PIPE, WRITE_DATA, DMA_DATA). A WAIT_REG_MEM
// only times out while this stays still: a label another queue writes late is still coming.
static std::atomic<uint64_t> g_gpu_progress {0};

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t poll,
                                  uint32_t wait_op) {
	if (addr == nullptr) {
		return;
	}
	if ((wait_op & ~1u) != 0) {
		LOGF("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
		return;
	}

	(void)poll;
	T val = 0;
	bool readable = Libs::LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uint64_t>(addr), &val, sizeof(val));
	if (!readable && m_renderer.GetBufferCache().HasGpuDirtyBytes(reinterpret_cast<uint64_t>(addr), sizeof(T))) {
		// The page is GPU-owned (no access): download it like the upstream read fault would.
		// Never download a readable page: its CPU copy may be newer than the GPU's.
		m_renderer.GetBufferCache().ReadMemory(reinterpret_cast<uint64_t>(addr), sizeof(T));
		readable = Libs::LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uint64_t>(addr), &val, sizeof(val));
	}
	if (!readable) {
		static std::atomic<uint32_t> unmapped_wait_log {0};
		if (unmapped_wait_log.fetch_add(1) < 16) {
			LOGF("WaitRegMem: unmapped guest address 0x%016" PRIx64 " (bypassing wait)\n",
			     reinterpret_cast<uint64_t>(addr));
		}
		Common::Telemetry::g_wait_reg_mem_unmapped.fetch_add(1, std::memory_order_relaxed);
		if (g_current_execution != nullptr) {
			g_current_execution->m_wait_retries = 0;
		}
		return;
	}
	bool pass = TestWaitRegMemValue(val, ref, mask, func);
	// `setprop debug.capy.no_own_write 1` disables the own-write shortcut below.
	static Common::DebugFlags::CachedValue no_own_write("debug.capy.no_own_write", 0);
	if (!pass && no_own_write.Get() == 0 && g_current_execution != nullptr &&
	    g_current_execution->m_last_write_addr == reinterpret_cast<uint64_t>(addr) &&
	    g_current_execution->m_packet_counter - g_current_execution->m_last_write_packet <= 4u &&
	    g_current_execution->m_last_write_bytes >= sizeof(T)) {
		// In-order semantics: this stream wrote the label just before waiting on it.
		const auto own = static_cast<T>(g_current_execution->m_last_write_value);
		if (TestWaitRegMemValue(own, ref, mask, func)) {
			Common::DebugFlags::NoteOnce("CapyPS5-Own", reinterpret_cast<uint64_t>(addr),
			    "own-write shortcut used on 0x%llx (memory 0x%llx, own 0x%llx, ref 0x%llx func %u)",
			    static_cast<unsigned long long>(reinterpret_cast<uint64_t>(addr)),
			    static_cast<unsigned long long>(val), static_cast<unsigned long long>(own),
			    static_cast<unsigned long long>(ref), static_cast<uint32_t>(func));
			SyncRecord("WAIT own write", reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(val),
			           static_cast<uint64_t>(own));
			pass = true;
		}
	}
	static std::atomic<uint32_t> wait_log_count {0};
	if (wait_log_count.fetch_add(1) < 64) {
		LOGF_COLOR(Log::Color::Cyan,
		           "WaitRegMem: addr=0x%016" PRIx64 " val=0x%" PRIx64 " ref=0x%" PRIx64
		           " mask=0x%" PRIx64 " func=%" PRIu32 " -> %s\n",
		           reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(val),
		           static_cast<uint64_t>(ref), static_cast<uint64_t>(mask), func,
		           pass ? "PASS" : "SUSPEND");
	}
	if (!pass) {
		// Upstream waits forever. Keep a long safety net so a label we never emulate cannot hang
		// the GPU thread, and log it: every timeout is a missing write that needs fixing.
		// Tunable on device with `adb shell setprop debug.capy.wait_us <microseconds>`.
		// The timeout counts from the last progress of any queue (bounded by MaxWait): cutting a
		// wait for a label that was only late let the GPU run ahead of its data, and Unreal
		// games then found their heap corrupt (a label written 2 s after its wait began).
		static Common::DebugFlags::CachedValue wait_us("debug.capy.wait_us", 1000000);
		const auto     kWaitTimeout = std::chrono::microseconds(wait_us.Get());
		constexpr auto MaxWait      = std::chrono::seconds(10);
		if (g_current_execution != nullptr) {
			const auto now      = std::chrono::steady_clock::now();
			const auto progress = g_gpu_progress.load(std::memory_order_relaxed);
			if (g_current_execution->m_wait_retries++ == 0) {
				g_current_execution->m_wait_start    = now;
				g_current_execution->m_wait_first    = now;
				g_current_execution->m_wait_progress = progress;
				SyncRecord("WAIT begin", reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(val),
				           static_cast<uint64_t>(ref));
			} else if (progress != g_current_execution->m_wait_progress &&
			           now - g_current_execution->m_wait_first < MaxWait) {
				g_current_execution->m_wait_start    = now;
				g_current_execution->m_wait_progress = progress;
			} else if (now - g_current_execution->m_wait_start > kWaitTimeout) {
				const auto timeouts = Common::Telemetry::g_wait_reg_mem_timeouts.fetch_add(1) + 1;
				if (timeouts <= 32 || (timeouts & (timeouts - 1)) == 0) {
#if defined(__ANDROID__)
					__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gpu",
					                    "WaitRegMem: timed out at addr=0x%016" PRIx64
					                    " (val=0x%" PRIx64 " ref=0x%" PRIx64 " mask=0x%" PRIx64
					                    " func=%" PRIu32 "), bypassing wait [#%" PRIu64 "]",
					                    reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(val),
					                    static_cast<uint64_t>(ref), static_cast<uint64_t>(mask), func,
					                    timeouts);
#endif
					LOGF_COLOR(Log::Color::Yellow,
					           "WaitRegMem: timed out at addr=0x%016" PRIx64 " (val=0x%" PRIx64
					           " ref=0x%" PRIx64 " func=%" PRIu32 "), bypassing wait\n",
					           reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(val),
					           static_cast<uint64_t>(ref), func);
				}
				// Watch the label so the log shows who writes it, and show what led to the wait.
				SyncRecord("WAIT TIMEOUT", reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(val),
				           static_cast<uint64_t>(ref));
				SyncDump("WAIT_REG_MEM timed out");
				if (Common::DebugFlags::g_watch_addr.exchange(reinterpret_cast<uint64_t>(addr)) !=
				    reinterpret_cast<uint64_t>(addr)) {
					Pm4TraceAnomaly("WAIT_REG_MEM timed out", nullptr);
				}
				g_current_execution->m_wait_retries = 0;
				return;
			}
		}
		// Let the guest CPU threads run instead of spinning the GPU thread at full speed.
		std::this_thread::yield();
		SuspendPm4();
	} else if (g_current_execution != nullptr) {
		if (g_current_execution->m_wait_retries != 0) {
			SyncRecord("WAIT pass(waited us)", reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(val),
			           static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
			                                     std::chrono::steady_clock::now() -
			                                     g_current_execution->m_wait_start)
			                                     .count()));
		}
		g_current_execution->m_wait_retries = 0;
	}
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t, uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t, uint32_t);

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	const auto address = reinterpret_cast<uint64_t>(counter);
	if (signal) {
		*counter = write ? 1u : *counter + 1u;
		SyncRecord("MEM_SEMAPHORE signal", address, *counter, write ? 1u : 0u);
	} else if (*counter == 0) {
		if (g_current_execution != nullptr && g_current_execution->m_wait_retries++ == 0) {
			SyncRecord("MEM_SEMAPHORE wait", address);
		}
		SuspendPm4();
	} else {
		(*counter)--;
		if (g_current_execution != nullptr) {
			g_current_execution->m_wait_retries = 0;
		}
		SyncRecord("MEM_SEMAPHORE pass", address, *counter);
	}
}

void CommandProcessor::PrepareGuestWrite(const void* dst, uint64_t size) {
	const auto address = reinterpret_cast<uint64_t>(dst);
	if (address == 0 || size == 0) {
		return;
	}
	Libs::LibKernel::Memory::NoteEmulatorGuestWrite(address, size);
	if (auto& buffers = m_renderer.GetBufferCache(); buffers.HasGpuDirtyBytes(address, size)) {
		buffers.ReadMemory(address, size, true);
	}
}

void CommandProcessor::WriteGuestLabel(void* dst, const void* value, uint64_t size) {
	PrepareGuestWrite(dst, size);
	// A label on a page a read-watched GPU-written image shares (`debug.capy.image_readback`) goes
	// to the backing store, so the GPU thread does not fault and download the image for it. Only
	// when no image covers the label's bytes and no cached buffer holds them: nothing then has to
	// see the store. Other labels go through the guest mapping and its write fault as before.
	const auto vaddr    = reinterpret_cast<uint64_t>(dst);
	auto&      textures = m_renderer.GetTextureCache();
	auto&      buffers  = m_renderer.GetBufferCache();
	if (textures.IsRegionGpuModified(vaddr, size) && !textures.HasImagesInRegion(vaddr, size) &&
	    !buffers.HasGpuDirtyBytes(vaddr, size) && !buffers.IsRegionRegistered(vaddr, size) &&
	    Libs::LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
		return;
	}
	std::memcpy(dst, value, size);
}

void CommandProcessor::WriteData(uint32_t* dst, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6:
		case 10:
		case 11: break;
		default:
			LOGF_COLOR(Log::Color::Yellow, "CommandProcessor::WriteData: unhandled dst_sel 0x%02" PRIx32 "\n", dst_sel);
			break;
	}
	if (dw_num == 0) {
		return;
	}
	// A GDS destination is a 16-bit DWORD offset, not a pointer (offset 0 is valid).
	if (dst_sel == 6) {
		auto offset = reinterpret_cast<uint64_t>(dst);
		for (uint32_t i = 0; i < dw_num; i++, offset += write_one_address ? 0u : 1u) {
			m_renderer.GetBufferCache().FillBuffer((offset & 0xffffu) * 4u, 4u, src[i], true);
		}
		return;
	}
	if (dst == nullptr) {
		return;
	}
	g_gpu_progress.fetch_add(1, std::memory_order_relaxed);
	Common::DebugFlags::WatchWrite("WRITE_DATA", reinterpret_cast<uint64_t>(dst), dw_num * 4ull, src[0]);
	SyncRecord("WRITE_DATA", reinterpret_cast<uint64_t>(dst), src[0], dw_num);
	PrepareGuestWrite(dst, (write_one_address ? 1ull : dw_num) * sizeof(uint32_t));
	if (g_current_execution != nullptr) {
		const uint32_t count = write_one_address ? 1u : std::min<uint32_t>(dw_num, 2u);
		uint64_t       value = src[write_one_address ? dw_num - 1u : 0u];
		if (count == 2u) {
			value |= static_cast<uint64_t>(src[1]) << 32u;
		}
		g_current_execution->m_last_write_addr  = reinterpret_cast<uint64_t>(dst);
		g_current_execution->m_last_write_value = value;
		g_current_execution->m_last_write_bytes  = count * 4u;
		g_current_execution->m_last_write_packet = g_current_execution->m_packet_counter;
	}

	// Completion labels can be reused immediately; memcpy may write a destination twice.
	auto* output = static_cast<volatile uint32_t*>(dst);
	for (uint32_t i = 0; i < dw_num; i++) {
		*output = src[i];
		output += !write_one_address;
	}
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		LOGF("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u (ignored)\n", dst_address,
		     num_bytes);
		return;
	}
	const auto value = Sync::ReadGpuTimestamp();
	Libs::LibKernel::Memory::NoteEmulatorGuestWrite(dst_address, num_bytes);
	std::memcpy(reinterpret_cast<void*>(dst_address), &value, num_bytes);
	static std::atomic<uint32_t> clock_log_count {0};
	if (clock_log_count.fetch_add(1) < 64) {
		LOGF("\t copy_data reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64
		     " size=%u\n",
		     dst_address, value, num_bytes);
	}
}

void CommandProcessor::DmaData(uint8_t engine, uint8_t dst_sel, uint8_t dst_cache_policy,
                               uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint8_t  src_cache_policy,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes,
                               uint8_t wait_for_previous, uint8_t write_confirm,
                               uint8_t block_engine) {
	if (engine > 1 || num_bytes == 0) {
		return;
	}
	g_gpu_progress.fetch_add(1, std::memory_order_relaxed);
	Common::DebugFlags::WatchWrite("DMA_DATA", dst_address_or_offset, num_bytes,
	                               src_address_or_offset_or_immediate);
	if (dst_cache_policy > 3 || src_cache_policy > 3 || wait_for_previous > 1 ||
	    write_confirm > 1 || block_engine > 1) {
		LOGF("CommandProcessor::DmaData: unsupported flags dst_policy=%u src_policy=%u wait=%u confirm=%u block=%u\n",
		     dst_cache_policy, src_cache_policy, wait_for_previous, write_confirm, block_engine);
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		// kNowhere discards the GL2 prefetch destination without a guest-visible write.
		if (src_sel != 3) {
			LOGF("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		LOGF("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
		return;
	}
	if (!dst_gds && !GuestRange{dst_address_or_offset, num_bytes}.Valid()) {
		LOGF("invalid dmaData destination address 0x%016" PRIx64 " size=%u\n", dst_address_or_offset, num_bytes);
		return;
	}
	auto& buffer_cache = m_renderer.GetBufferCache();
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds);
		return;
	}
	bool src_gds = false;
	if (!decode_gds(src_sel, src_gds)) {
		LOGF("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
		return;
	}
	if (src_gds && dst_gds) {
		LOGF("unsupported dmaData GDS-to-GDS copy\n");
		return;
	}
	if (!src_gds && !GuestRange{src_address_or_offset_or_immediate, num_bytes}.Valid()) {
		LOGF("invalid dmaData source address 0x%016" PRIx64 " size=%u\n", src_address_or_offset_or_immediate, num_bytes);
		return;
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds);
}

// The graphics submission the GPU thread processes and how many DE packets of it it has run.
static std::atomic<uint64_t> g_prefetch_gpu_submission {0};
static std::atomic<uint64_t> g_prefetch_gpu_packets {0};
// The last submission whose DE the GPU thread finished: its command memory may be reused.
static std::atomic<uint64_t> g_prefetch_gpu_done {0};

void GuestGpu::PrefetchRun(std::stop_token stop) {
#if defined(__ANDROID__) || defined(__linux__)
	pthread_setname_np(pthread_self(), "CapyPrefetch");
#endif
	// Materializations here use their own scratch: the GPU thread may walk the same plans at once.
	ShaderRecompiler::IR::ResourcePlan::ScratchTable scratch;
	ShaderRecompiler::IR::ResourcePlan::UseThreadScratch(&scratch);
	while (!stop.stop_requested()) {
		PrefetchJob job;
		{
			std::unique_lock lock(m_prefetch_mutex);
			m_prefetch_available.wait(lock, [&] { return stop.stop_requested() || !m_prefetch_jobs.empty(); });
			if (stop.stop_requested()) {
				return;
			}
			job = m_prefetch_jobs.front();
			m_prefetch_jobs.pop_front();
		}
		PrefetchSubmission(job, stop);
	}
}

struct PrefetchWalkStats {
	uint64_t submissions = 0, draws = 0, behind = 0, prefetched = 0, waits = 0, wait_timeouts = 0;
	uint64_t given_up = 0, resynced = 0;
	uint64_t max_ahead = 0;
	std::chrono::steady_clock::time_point next_log {};
};
static PrefetchWalkStats g_prefetch_walk;

static void LogPrefetchWalk() {
#if defined(__ANDROID__)
	auto&      s   = g_prefetch_walk;
	const auto now = std::chrono::steady_clock::now();
	if (now < s.next_log) {
		return;
	}
	s.next_log = now + std::chrono::seconds(2);
	__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Prefetch",
	                    "walk: submissions %llu (given up %llu, resynced %llu), draws %llu (behind %llu, prefetched %llu), "
	                    "waits %llu (timeouts %llu), max ahead %llu packets",
	                    static_cast<unsigned long long>(s.submissions), static_cast<unsigned long long>(s.given_up),
	                    static_cast<unsigned long long>(s.resynced), static_cast<unsigned long long>(s.draws),
	                    static_cast<unsigned long long>(s.behind), static_cast<unsigned long long>(s.prefetched),
	                    static_cast<unsigned long long>(s.waits), static_cast<unsigned long long>(s.wait_timeouts),
	                    static_cast<unsigned long long>(s.max_ahead));
	s = {.next_log = s.next_log};
#endif
}

// Walks the DE stream of one graphics submission with the prefetch register state: register
// packets run their own handlers, draws are prefetched, packets that wait on memory hold the walk
// until the GPU thread passed them (what follows a wait may read memory the wait guards), and
// everything else is skipped. Behind the GPU thread, registers are still followed (they carry over
// to the next submission) but draws are not prefetched.
void GuestGpu::PrefetchSubmission(const PrefetchJob& job, std::stop_token stop) {
	auto& cp = *m_prefetch_cp;
	g_prefetch_walk.submissions++;
	// Once the GPU thread finished a submission the guest may reuse its memory: never walk it
	// then. Giving one up loses the registers it set, so the next walk starts from the GPU
	// thread's own as it starts that submission.
	const auto finished = [&] { return g_prefetch_gpu_done.load(std::memory_order_acquire) >= job.id; };
	const auto give_up  = [&] {
		m_prefetch_lost = true;
		g_prefetch_walk.given_up++;
	};
	if (finished()) {
		give_up();
		return;
	}
	if (m_prefetch_lost) {
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
		while (!stop.stop_requested() && g_prefetch_gpu_submission.load(std::memory_order_acquire) < job.id &&
		       std::chrono::steady_clock::now() < deadline) {
			std::this_thread::sleep_for(std::chrono::microseconds(20));
		}
		std::lock_guard lock(m_prefetch_registers_mutex);
		if (m_prefetch_registers.id != job.id) {
			give_up();
			return;
		}
		cp.GetCtx()   = m_prefetch_registers.ctx;
		cp.GetShCtx() = m_prefetch_registers.sh;
		cp.GetUcfg()  = m_prefetch_registers.ucfg;
		m_prefetch_lost = false;
		g_prefetch_walk.resynced++;
	}
	// Each command buffer is copied with a checked read before it is walked: one the guest
	// unmapped or reused meanwhile is then garbage at worst, never a fault.
	struct Cursor {
		std::vector<uint32_t> words;
		std::span<const uint32_t> commands;
		uint32_t                  offset = 0;
	};
	const auto load = [](uint64_t address, size_t count, Cursor& cursor) {
		cursor.words.resize(count);
		cursor.offset = 0;
		if (address == 0 || count == 0 ||
		    !Libs::LibKernel::Memory::ReadGuestMemory(address, cursor.words.data(), count * sizeof(uint32_t))) {
			cursor.words.clear();
		}
		cursor.commands = cursor.words;
	};
	std::vector<Cursor> stack(1);
	stack.reserve(8); // the spans point into the words: no reallocation
	load(reinterpret_cast<uint64_t>(job.commands.data()), job.commands.size(), stack.back());
	uint64_t            packets = 0;
	const auto behind = [&] {
		const auto gpu = g_prefetch_gpu_submission.load(std::memory_order_acquire);
		return gpu > job.id ||
		       (gpu == job.id && g_prefetch_gpu_packets.load(std::memory_order_acquire) > packets);
	};
	const auto wait_for_gpu = [&] {
		g_prefetch_walk.waits++;
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
		while (!stop.stop_requested() && !behind()) {
			if (std::chrono::steady_clock::now() >= deadline) {
				g_prefetch_walk.wait_timeouts++;
				break;
			}
			std::this_thread::sleep_for(std::chrono::microseconds(20));
		}
	};
	while (!stack.empty() && !stop.stop_requested()) {
		auto& cursor = stack.back();
		if (cursor.offset >= cursor.commands.size()) {
			stack.pop_back();
			continue;
		}
		if (finished()) {
			give_up();
			return;
		}
		const auto* packet    = cursor.commands.data() + cursor.offset;
		const auto  remaining = static_cast<uint32_t>(cursor.commands.size()) - cursor.offset;
		const auto  header    = packet[0];
		if (header == 0x80000000u || Pm4::PacketSizeDw(header) == 1u) {
			cursor.offset++;
			continue;
		}
		const auto length = KYTY_PM4_LEN(header);
		if (remaining < 2 || length == 0 || length > remaining) {
			stack.pop_back();
			continue;
		}
		const auto opcode = (header >> 8u) & 0xffu;
		const auto r      = KYTY_PM4_R(header);
		cursor.offset += length;
		if (g_cp_op_func[opcode] != nullptr) {
			packets++;
		}
		switch (opcode) {
			case Pm4::IT_INDIRECT_BUFFER: {
				if (length != 4u) {
					break; // a branch
				}
				const uint64_t commands = (packet[1] & ~0x3u) | (static_cast<uint64_t>(packet[2]) << 32u);
				const uint32_t control  = packet[3];
				const uint32_t size     = control & 0xfffffu;
				if (commands == 0 || size == 0) {
					break;
				}
				if ((control & (1u << 20u)) != 0) {
					load(commands, size, stack.back()); // chained: replaces this buffer
				} else if (stack.size() < 8u) {
					stack.emplace_back();
					load(commands, size, stack.back());
				}
				break;
			}
			case Pm4::IT_SET_CONTEXT_REG:
			case Pm4::IT_SET_SH_REG:
			case Pm4::IT_SET_UCONFIG_REG:
			case Pm4::IT_SET_UCONFIG_REG_INDEX:
			case Pm4::IT_SET_CONFIG_REG:
				(void)g_cp_op_func[opcode](cp, header & ~1u, packet + 1, remaining, static_cast<uint32_t>(cursor.commands.size()));
				break;
			case Pm4::IT_SET_CONTEXT_REG_INDIRECT:
			case Pm4::IT_SET_SH_REG_INDIRECT:
			case Pm4::IT_SET_UCONFIG_REG_INDIRECT: {
				// The register list lives in guest memory, which may not be readable yet this far
				// ahead: copy it with a checked read and point the handler at the copy.
				if (length != 5u) {
					break;
				}
				const auto     address = (static_cast<uint64_t>(packet[1]) & 0xfffffffcu) |
				                     (static_cast<uint64_t>(packet[2]) << 32u);
				const uint32_t count   = packet[4] & 0x3fffu;
				const bool     pairs   = (packet[3] & Pm4::LOAD_REG_INDEX_OFFSET_AND_DATA) != 0;
				std::vector<uint32_t> list(static_cast<size_t>(count) * (pairs ? 2u : 1u));
				if (address == 0 || list.empty() ||
				    !Libs::LibKernel::Memory::ReadGuestMemory(address, list.data(), list.size() * sizeof(uint32_t))) {
					break;
				}
				const auto copy = reinterpret_cast<uint64_t>(list.data());
				const std::array<uint32_t, 5> local {header, static_cast<uint32_t>(copy), static_cast<uint32_t>(copy >> 32u),
				                                     packet[3], packet[4]};
				(void)g_cp_op_func[opcode](cp, header & ~1u, local.data() + 1, 4u, 5u);
				break;
			}
			case Pm4::IT_INDEX_TYPE:
			case Pm4::IT_NUM_INSTANCES:
			case Pm4::IT_SET_BASE:
			case Pm4::IT_CLEAR_STATE:
			case Pm4::IT_INDEX_BASE:
			case Pm4::IT_INDEX_BUFFER_SIZE:
			case Pm4::IT_CONTEXT_CONTROL:
				(void)g_cp_op_func[opcode](cp, header & ~1u, packet + 1, remaining, static_cast<uint32_t>(cursor.commands.size()));
				break;
			case Pm4::IT_NOP:
				if (r == Pm4::R_CONTEXT_STATE || r == Pm4::R_DISPATCH_RESET) {
					(void)g_cp_op_func[opcode](cp, header & ~1u, packet + 1, remaining, static_cast<uint32_t>(cursor.commands.size()));
				} else if (r == Pm4::R_WAIT_FLIP_DONE) {
					wait_for_gpu();
				}
				break;
			case Pm4::IT_DRAW_INDEX_2:
			case Pm4::IT_DRAW_INDEX_AUTO:
			case Pm4::IT_DRAW_INDEX_OFFSET_2:
				g_prefetch_walk.draws++;
				if (!behind()) {
					if (g_prefetch_gpu_submission.load(std::memory_order_acquire) == job.id) {
						const auto gpu_packets = g_prefetch_gpu_packets.load(std::memory_order_acquire);
						if (packets > gpu_packets) {
							g_prefetch_walk.max_ahead = std::max(g_prefetch_walk.max_ahead, packets - gpu_packets);
						}
					}
					g_prefetch_walk.prefetched +=
					    PrefetchDrawPrograms(m_renderer, cp.GetCtx(), cp.GetShCtx(), cp.GetUcfg(), job.id) ? 1u : 0u;
				} else {
					g_prefetch_walk.behind++;
				}
				LogPrefetchWalk();
				break;
			case Pm4::IT_WAIT_REG_MEM:
			case Pm4::IT_WAIT_REG_MEM_64:
			case Pm4::IT_MEM_SEMAPHORE:
			case Pm4::IT_COND_EXEC:
			case Pm4::IT_SET_PREDICATION:
			case Pm4::IT_WAIT_ON_CE_COUNTER:
			case Pm4::IT_WAIT_ON_DE_COUNTER_DIFF:
			case Pm4::IT_REWIND:
				wait_for_gpu();
				break;
			default: break;
		}
	}
}

void GuestGpu::Enqueue(Submission submission) {
	EXIT_IF(submission.queue_id >= QueueCount);
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	if (submission.type == SubmissionType::Graphics && PipelineCache::PrefetchEnabled()) {
		submission.prefetch_id = ++m_next_prefetch_id;
		Libs::LibKernel::Memory::EnableEmulatorWriteLog(true);
		if (!m_prefetch_thread.joinable()) {
			m_prefetch_thread = std::jthread([this](std::stop_token stop) { PrefetchRun(stop); });
		}
		{
			std::lock_guard prefetch_lock(m_prefetch_mutex);
			m_prefetch_jobs.push_back({submission.prefetch_id, submission.commands});
		}
		m_prefetch_available.notify_one();
	}
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	m_work_available.Signal();
}

void GuestGpu::WaitForIdle() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	Common::LockGuard lock(m_queue_mutex);
	while (m_processing || !m_commands.empty() || m_submission_count != 0) {
		m_idle.Wait(&m_queue_mutex);
	}
}

// The GPU thread is the emulator's busiest: keep it on the cores with the highest maximum clock
// (the scheduler tends to leave it on the mid cores). `setprop debug.capy.gpu_fast_cores 0`
// leaves it to the scheduler.
static void PinGpuThreadToFastestCores() {
#if defined(__ANDROID__) || defined(__linux__)
	static Common::DebugFlags::CachedValue enabled("debug.capy.gpu_fast_cores", 1);
	if (enabled.Get() == 0) {
		return;
	}
	const auto cpus = std::min<long>(sysconf(_SC_NPROCESSORS_CONF), CPU_SETSIZE);
	std::vector<uint64_t> max_freq(static_cast<size_t>(std::max(cpus, 0L)), 0);
	uint64_t fastest = 0;
	for (long cpu = 0; cpu < cpus; cpu++) {
		char path[96];
		std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpufreq/cpuinfo_max_freq", cpu);
		if (auto* file = std::fopen(path, "r"); file != nullptr) {
			unsigned long long khz = 0;
			if (std::fscanf(file, "%llu", &khz) == 1) {
				max_freq[cpu] = khz;
				fastest       = std::max<uint64_t>(fastest, khz);
			}
			std::fclose(file);
		}
	}
	cpu_set_t set;
	CPU_ZERO(&set);
	uint32_t count = 0;
	for (long cpu = 0; cpu < cpus; cpu++) {
		if (fastest != 0 && max_freq[cpu] == fastest) {
			CPU_SET(cpu, &set);
			count++;
		}
	}
	// Nothing to gain when every core is as fast (or the clocks are unknown).
	if (count == 0 || count == static_cast<uint32_t>(cpus)) {
		return;
	}
	const bool ok = sched_setaffinity(0, sizeof(set), &set) == 0;
#if defined(__ANDROID__)
	__android_log_print(ANDROID_LOG_INFO, "CapyPS5-Gpu", "GPU thread %s %u fastest cores (%llu kHz)",
	                    ok ? "pinned to the" : "could not be pinned to the", count,
	                    static_cast<unsigned long long>(fastest));
#else
	(void)ok;
#endif
#endif
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
#if defined(__ANDROID__) || defined(__linux__)
	pthread_setname_np(pthread_self(), "CapyGpu");
#endif
	PinGpuThreadToFastestCores();
	g_gpu_thread = true;
	g_gpu_state  = gpu;

	struct GpuThreadScope {
		GuestGpu* g;
		~GpuThreadScope() {
			if (g) {
				Common::LockGuard lock(g->m_queue_mutex);
				g->m_stopping = true;
				g->m_work_available.SignalAll();
				g->m_idle.SignalAll();
			}
			g_gpu_state  = nullptr;
			g_gpu_thread = false;
		}
	} scope{gpu};

	for (;;) {
		Submission                   submission;
		Common::UniqueFunction<void> command;
		bool                         has_submission = false;
		bool                         should_stop    = false;
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_idle.Signal();
				gpu->m_work_available.Wait(&gpu->m_queue_mutex);
			}
			if (gpu->m_stopping && gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
			} else {
				int selected_queue = -1;
				for (uint32_t offset = 0; offset < QueueCount; offset++) {
					const auto id = (gpu->m_next_queue + offset) % QueueCount;
					if (!gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked) {
						selected_queue = static_cast<int>(id);
						break;
					}
				}
				if (selected_queue < 0) {
					gpu->m_processing = false;
					// A wake that came before this wait must not be lost.
					if (!std::exchange(gpu->m_wake_pending, false)) {
						gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
					}
					for (auto& queue: gpu->m_queues) {
						if (!queue.empty()) {
							queue.front().blocked = false;
						}
					}
					continue;
				}
				auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
				submission  = std::move(queue.front());
				queue.pop_front();
				gpu->m_submission_count--;
				gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
				gpu->m_processing = true;
				has_submission    = true;
			}
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			g_gpu_state  = nullptr;
			g_gpu_thread = false;
			return;
		}

		if (command) {
			EXIT_IF(g_current_processor != nullptr);
			command();

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		EXIT_IF(!has_submission);
		bool       progressed = false;
		const bool complete   = gpu->Process(submission, progressed);

		Common::LockGuard lock(gpu->m_queue_mutex);
		if (!complete) {
			// A submission that ran packets before blocking may have released another queue's
			// wait (async compute and graphics hand labels back and forth every frame): retry the
			// other queues now instead of after the 100 ms stall timeout.
			if (progressed) {
				for (auto& queue: gpu->m_queues) {
					if (!queue.empty()) {
						queue.front().blocked = false;
					}
				}
			}
			const auto queue_id = submission.queue_id;
			submission.blocked  = true;
			gpu->m_queues[queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
		} else {
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

bool GuestGpu::Process(Submission& submission, bool& progressed) {
	const bool first_slice = !submission.started;
	auto&      cp          = GetProcessor(submission.queue_id);

	if (first_slice) {
		submission.started = true;
		g_sync_stream      = submission.type == SubmissionType::Compute ? "compute" : "gfx";
		SyncRecord("submission start", static_cast<uint64_t>(submission.type), submission.queue_id,
		           m_submit_id + 1);
		cp.SetSubmitId(++m_submit_id);
		cp.ResetDeCe();
		if (submission.type == SubmissionType::Graphics && !submission.constant_commands.empty()) {
			SyncRecord("DE/CE sizes", submission.commands.size(), submission.constant_commands.size());
		}
		cp.SetFlip({});
	}

	cp.BufferInit();
	m_renderer.RequestBdaSync();
	bool complete = true;

	switch (submission.type) {
		case SubmissionType::Graphics: {
			submission.constant_complete |= submission.constant_commands.empty();
			for (;;) {
				bool round_progress = false;
				if (!submission.constant_complete) {
					g_sync_stream = "gfx-CE";
					submission.constant_complete =
					    cp.Process(submission.constant_execution, submission.constant_commands) ==
					    Pm4ProcessResult::Complete;
					if (submission.constant_complete) {
						SyncRecord("CE complete", cp.CeCount(), cp.DeCount());
					}
					round_progress |= submission.constant_execution.MadeProgress();
				}
				cp.SetCeComplete(submission.constant_complete);
				if (!submission.command_complete) {
					g_sync_stream = "gfx-DE";
					if (submission.prefetch_id != 0) {
						PipelineCache::SetPrefetchSubmission(submission.prefetch_id);
						if (g_prefetch_gpu_submission.load(std::memory_order_relaxed) < submission.prefetch_id) {
							std::lock_guard registers_lock(m_prefetch_registers_mutex);
							m_prefetch_registers.id   = submission.prefetch_id;
							m_prefetch_registers.ctx  = cp.GetCtx();
							m_prefetch_registers.sh   = cp.GetShCtx();
							m_prefetch_registers.ucfg = cp.GetUcfg();
						}
						g_prefetch_gpu_submission.store(submission.prefetch_id, std::memory_order_release);
						submission.command_execution.PublishProgress(true);
					}
					submission.command_complete =
					    cp.Process(submission.command_execution, submission.commands) ==
					    Pm4ProcessResult::Complete;
					if (submission.command_complete && submission.prefetch_id != 0) {
						g_prefetch_gpu_done.store(submission.prefetch_id, std::memory_order_release);
					}
					if (submission.command_complete && !submission.constant_commands.empty()) {
						SyncRecord("DE complete", cp.CeCount(), cp.DeCount());
					}
					round_progress |= submission.command_execution.MadeProgress();
				}
				progressed |= round_progress;
				complete = submission.command_complete && submission.constant_complete;
				if (complete || !round_progress) {
					break;
				}
			}
			// Unity submits hundreds of small graphics batches per second (Castlevania: ~590/s);
			// flushing each one ended the render pass, so the Adreno stored and reloaded its 4K
			// targets every time. While more work is queued, keep recording into the same command
			// buffer; flush when the queue drains or a batch blocks.
			// `setprop debug.capy.batch_submits 0` flushes after every batch as before.
			static Common::DebugFlags::CachedValue batch_submits("debug.capy.batch_submits", 1);
			bool more_queued = false;
			if (complete && batch_submits.Get() != 0) {
				Common::LockGuard lock(m_queue_mutex);
				more_queued = m_submission_count != 0;
			}
			if (progressed || !complete) {
				if (complete) {
					m_renderer.RunGarbageCollector();
				}
				if (!more_queued) {
					cp.BufferFlush();
				}
			} else if (complete) {
				m_renderer.RunGarbageCollector();
			}
			break;
		}
		case SubmissionType::Compute: {
			const auto      num_dw = static_cast<uint32_t>(submission.commands.size());
			const auto*     buffer = submission.commands.data();
			static uint32_t compute_batch_log_count = 0;
			if (first_slice && num_dw <= 128 && compute_batch_log_count++ < 32) {
				LOGF("compute direct batch: data=0x%016" PRIx64 ", num_dw=%" PRIu32 "\n",
				     reinterpret_cast<uint64_t>(buffer), num_dw);
				for (uint32_t i = 0; i < std::min<uint32_t>(num_dw, 16); i++) {
					LOGF("\t compute[%02" PRIu32 "] = 0x%08" PRIx32 "\n", i, buffer[i]);
				}
			}
			if (first_slice) {
				GraphicsDbgDumpDcb("cc", num_dw, buffer);
			}
			g_sync_stream = "compute";
			complete = cp.Process(submission.command_execution, submission.commands) ==
			           Pm4ProcessResult::Complete;
			progressed = submission.command_execution.MadeProgress();
			if (progressed || !complete) {
				if (complete) {
					m_renderer.RunGarbageCollector();
				}
				cp.BufferFlush();
			} else if (complete) {
				m_renderer.RunGarbageCollector();
			}
			break;
		}
		case SubmissionType::FlipPreparation:
			m_renderer.RunGarbageCollector();
			cp.PrepareCpuFlip(submission.flip_request_id);
			break;
		case SubmissionType::SuspendPoint: {
			// `setprop debug.capy.suspend_early 1`: like completion labels, the point has executed
			// once the CP has submitted every packet before it, so release it without waiting for
			// the host GPU (the guest CPU may then run up to a frame ahead). Off by default: GPU
			// write-backs that complete later (texture downloads) could then land after the guest
			// already reused that memory, and it is unmeasured on the device.
			static Common::DebugFlags::CachedValue suspend_early("debug.capy.suspend_early", 0);
			cp.EmitGlobalBarrier();
			if (suspend_early.Get() != 0) {
				cp.BufferFlush();
				cp.Reset();
				SyncRecord("SuspendPoint reached (parsed)");
				m_suspend_point_ready->Release();
				break;
			}
			m_renderer.GetCommandScheduler().DeferPriorityOperation(
			    [ready = m_suspend_point_ready] {
			    SyncRecord("SuspendPoint reached");
			    ready->Release();
		    }, GuestRange {});
			cp.BufferFlush();
			cp.Reset();
			break;
		}
	}

	if (complete) {
		SyncRecord("submission done", static_cast<uint64_t>(submission.type), submission.queue_id);
	}
	return complete;
}

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		execution.m_buffer_stack.push_back({commands});
		execution.m_wait_retries = 0;
		execution.m_suspend_header = 0;
	}
	execution.m_suspended     = false;
	execution.m_made_progress = false;

	struct ExecutionScope {
		ExecutionScope(CommandProcessor& processor, Pm4Execution& execution)
		    : previous_processor(g_current_processor), previous_execution(g_current_execution) {
			g_current_processor = &processor;
			g_current_execution = &execution;
		}
		~ExecutionScope() {
			g_current_processor = previous_processor;
			g_current_execution = previous_execution;
		}

		CommandProcessor* previous_processor;
		Pm4Execution*     previous_execution;
	} execution_scope(*this, execution);

	ProcessPm4(execution);
	return execution.m_buffer_stack.empty() ? Pm4ProcessResult::Complete
	                                        : Pm4ProcessResult::Blocked;
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain,
                                             bool conditional) {
	EXIT_IF(g_current_execution == nullptr);
	EXIT_IF(!g_current_execution->m_next_buffer.empty());
	// Guest memory ends below 1 TiB (0xfc00000000). A command buffer beyond it would fault the
	// real GPU, not the CPU: skip it and dump the packets that led to it.
	constexpr uint64_t GuestAddressLimit = 1ull << 40u;
	const auto         address           = reinterpret_cast<uint64_t>(commands.data());
	// Nor is one in the first page (a null or unwritten pointer in a stale packet).
	if (address < 0x1000u || address >= GuestAddressLimit ||
	    commands.size() > (GuestAddressLimit - address) / 4u) {
		Common::DebugFlags::NoteOnce("CapyPS5-Pm4", address >> 12u,
		                             "indirect buffer 0x%llx (%zu dwords) is outside guest memory: skipped",
		                             static_cast<unsigned long long>(address), commands.size());
		Pm4TraceAnomaly("indirect buffer outside guest memory", commands.data());
		return;
	}
	g_current_execution->m_next_buffer       = commands;
	g_current_execution->m_chain             = chain;
	g_current_execution->m_chain_conditional = conditional;
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	g_current_execution->m_suspended = true;
}

// ---- PM4 stream tracer --------------------------------------------------------------------
// Remembers the last packets parsed on the GPU thread so that, when the stream looks
// misaligned, the log shows which earlier packet consumed the wrong number of dwords.
namespace {

struct Pm4TraceEntry {
	const uint32_t* packet;
	uint32_t        offset;
	uint32_t        header;
	uint32_t        consumed;
};

constexpr uint32_t                        kPm4TraceSize = 32;
thread_local std::array<Pm4TraceEntry, kPm4TraceSize> g_pm4_trace {};
thread_local uint32_t                     g_pm4_trace_pos = 0;
std::atomic<uint32_t>                     g_pm4_anomaly_dumps {0};

void Pm4TraceRecord(const uint32_t* packet, uint32_t offset, uint32_t header, uint32_t consumed) {
	g_pm4_trace[g_pm4_trace_pos++ % kPm4TraceSize] = {packet, offset, header, consumed};
}

} // namespace

void Pm4TraceAnomaly(const char* reason, const uint32_t* packet) {
	if (g_pm4_anomaly_dumps.fetch_add(1) >= 6) {
		return;
	}
	auto log = [](const std::string& line) {
#if defined(__ANDROID__)
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Pm4", "%s", line.c_str());
#endif
		LOGF("%s\n", line.c_str());
	};
	log(fmt::format("PM4 anomaly: {} at packet=0x{:x}", reason, reinterpret_cast<uint64_t>(packet)));
	for (uint32_t i = 0; i < kPm4TraceSize; i++) {
		const auto& e = g_pm4_trace[(g_pm4_trace_pos + i) % kPm4TraceSize];
		if (e.packet == nullptr) {
			continue;
		}
		log(fmt::format("  prev off=0x{:05x} hdr=0x{:08x} op=0x{:02x} len(hdr)={} consumed={}{}", e.offset,
		                e.header, (e.header >> 8u) & 0xffu, KYTY_PM4_LEN(e.header), e.consumed,
		                e.consumed != KYTY_PM4_LEN(e.header) ? "  <-- MISMATCH" : ""));
	}
	if (packet != nullptr) {
		std::string raw;
		for (int i = -8; i < 16; i++) {
			uint32_t value = 0;
			if (Libs::LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uint64_t>(packet + i), &value,
			                                                  sizeof(value))) {
				raw += fmt::format("{}{:08x} ", i == 0 ? "[" : "", value);
			}
		}
		log("  raw: " + raw);
	}
}

void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	// Submissions can share one host command buffer (batch_submits), so a tick may span several:
	// the guest may have rewritten memory between them.
	m_renderer.GetBufferCache().EndDrawWindow();
	while (!execution.m_buffer_stack.empty()) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->ProcessCommands();
		}
		auto& cursor = execution.m_buffer_stack.back();
		if (cursor.offset_dw >= cursor.commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}

		const auto* const packet        = cursor.commands.data() + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;
		if (execution.m_suspend_header != 0) {
			if (packet_header != execution.m_suspend_header) {
				Pm4TraceAnomaly("command buffer rewritten by the guest while suspended", packet);
			}
			execution.m_suspend_header = 0;
		}

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		if (remaining_dw < 2) {
			cursor.offset_dw = total_dw;
			execution.m_buffer_stack.pop_back();
			continue;
		}

		if (GraphicsRunDebugDumpEnabled()) {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     total_dw - remaining_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		// `debug.capy.sync_pm4 1`: record every packet in the sync event ring, so a GPU stall dump
		// shows the packet the GPU thread is stuck in (header, address, second dword).
		static Common::DebugFlags::CachedValue sync_pm4("debug.capy.sync_pm4", 0);
		if (sync_pm4.Get() != 0) {
			SyncRecord("pm4", packet_header, reinterpret_cast<uint64_t>(packet), packet[1]);
		}
		// `debug.capy.gpu_stats 1`: every 2 s log how many packets of each opcode (and NOP
		// sub-type) the GPU processed, to see what it is busy with when no frame is presented.
		static Common::DebugFlags::CachedValue gpu_stats("debug.capy.gpu_stats", 0);
		if (gpu_stats.Get() != 0) {
			static uint32_t counts[512] = {};
			static auto     next_dump   = std::chrono::steady_clock::now();
			const auto      key = opcode == Pm4::IT_NOP ? 256u + KYTY_PM4_R(packet_header) : opcode;
			counts[key & 511u]++;
			const auto now = std::chrono::steady_clock::now();
			if (now >= next_dump) {
				next_dump = now + std::chrono::seconds(2);
				std::string line;
				for (uint32_t i = 0; i < 512; i++) {
					if (counts[i] != 0) {
						line += fmt::format(" {}{:02x}={}", i >= 256 ? "nop" : "op", i & 255u, counts[i]);
						counts[i] = 0;
					}
				}
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_WARN, "CapyPS5-GpuStats", "%s", line.c_str());
#endif
			}
		}

		if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
			auto packet_dw = KYTY_PM4_LEN(packet_header);
			EXIT_NOT_IMPLEMENTED(packet_dw == 0 || packet_dw > remaining_dw);
			static std::atomic<uint32_t> skip_log_count {0};
			if (skip_log_count.fetch_add(1) < 2048) {
				LOGF("\t predicated skip: op=0x%02" PRIx32 ", r=0x%02" PRIx32 ", len=%" PRIu32
				     ", packet=0x%016" PRIx64 ", cmd_id=0x%08" PRIx32 "\n",
				     opcode, KYTY_PM4_R(packet_header), packet_dw,
				     reinterpret_cast<uint64_t>(packet), packet_header);
			}
			if (opcode == Pm4::IT_NOP && KYTY_PM4_R(packet_header) == Pm4::R_RELEASE_MEM &&
			    packet_dw >= 7) {
				static std::atomic<uint32_t> log_count {0};
				if (log_count.fetch_add(1) < 128) {
					const auto dst = packet[3] | (static_cast<uint64_t>(packet[4]) << 32u);
					const auto val = packet[5] | (static_cast<uint64_t>(packet[6]) << 32u);
					LOGF("\t predicated skip: R_RELEASE_MEM dst=0x%016" PRIx64
					     ", value=0x%016" PRIx64 ", action=0x%08" PRIx32
					     ", gcr/data/int=0x%08" PRIx32 "\n",
					     dst, val, packet[1], packet[2]);
				}
			}
			cursor.offset_dw += packet_dw;
			execution.m_made_progress = true;
			continue;
		}

		auto handler = g_cp_op_func[opcode];

		if (handler == nullptr) {
			Pm4TraceAnomaly("unknown opcode", packet);
			const auto packet_dw = std::min<uint32_t>(KYTY_PM4_LEN(packet_header), remaining_dw);
			static std::unordered_set<uint32_t> s_warned_opcodes;
			if (s_warned_opcodes.insert(opcode).second) {
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gpu",
				                    "Unknown PM4 opcode 0x%02" PRIx32 " (header 0x%08" PRIx32 "), skipping %" PRIu32 " dwords (remaining %" PRIu32 ")",
				                    opcode, packet_header, packet_dw, remaining_dw);
#endif
				LOGF("unknown PM4 packet: opcode=0x%02" PRIx32 ", cmd_id=0x%08" PRIx32 ", len=%" PRIu32 "\n",
				     opcode, packet_header, packet_dw);
			}
			cursor.offset_dw += std::max<uint32_t>(packet_dw, 1u);
			execution.m_made_progress = true;
			continue;
		}

		if (!CpOpKeepsDrawWindow(opcode, KYTY_PM4_R(packet_header))) {
			m_renderer.GetBufferCache().EndDrawWindow();
		}
		auto packet_dw =
		    handler(*this, packet_header & ~1u, packet + 1, remaining_dw, total_dw) + 1;
		// The type-3 header length is authoritative. A handler that consumes less (usually a
		// fallback for an unexpected packet variant) would make us parse payload dwords as
		// headers, dropping draws and eventually faulting on garbage addresses.
		if (!execution.m_suspended && packet_dw < KYTY_PM4_LEN(packet_header)) {
			static std::atomic<uint32_t> short_log {0};
			if (short_log.fetch_add(1) < 32) {
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Pm4",
				                    "handler for op=0x%02" PRIx32 " hdr=0x%08" PRIx32
				                    " consumed %" PRIu32 " of %" PRIu32 " dwords; resyncing to header length",
				                    opcode, packet_header, packet_dw, KYTY_PM4_LEN(packet_header));
#endif
				LOGF("PM4: op=0x%02" PRIx32 " hdr=0x%08" PRIx32 " consumed %" PRIu32 " of %" PRIu32 " dwords\n",
				     opcode, packet_header, packet_dw, KYTY_PM4_LEN(packet_header));
			}
			packet_dw = KYTY_PM4_LEN(packet_header);
		}
		if (!execution.m_suspended) {
			Pm4TraceRecord(packet, total_dw - remaining_dw, packet_header, packet_dw);
			execution.m_packet_counter++;
			if (execution.m_publish_progress) {
				g_prefetch_gpu_packets.store(execution.m_packet_counter, std::memory_order_release);
			}
		}
		if (packet_dw > remaining_dw) {
			Pm4TraceAnomaly("packet overruns its buffer", packet);
			cursor.offset_dw = total_dw;
			execution.m_made_progress = true;
			continue;
		}
		if (execution.m_suspended) {
			// A chain that waits is not a loop on the GPU thread alone: the guest may end it.
			cursor.chain_mark  = nullptr;
			cursor.chain_since = 0;
			cursor.chain_span  = 1;
			execution.m_suspend_header = packet_header;
			if (execution.m_last_suspend_packet != packet) {
				execution.m_last_suspend_packet = packet;
				SyncRecord("PM4 suspend", packet_header, total_dw - remaining_dw,
				           reinterpret_cast<uint64_t>(packet));
			}
			return;
		}
		cursor.offset_dw += packet_dw;
		execution.m_made_progress = true;
		if (!execution.m_next_buffer.empty()) {
			// Chains and taken branches reuse the fetcher; only calls retain a return cursor.
			if (execution.m_chain) {
				Pm4Execution::BufferCursor next {execution.m_next_buffer};
				// Adapted from AnyPS5 a2d778e2 (AnyPS5 contributors): an unconditional chain that
				// leads back to a buffer of its own chain never ends, and the GPU thread would spin
				// in it forever. Brent's cycle detection: the mark moves to the newest buffer after
				// 1, 2, 4, ... chains. A taken COND_INDIRECT_BUFFER branch starts the detection over.
				// `setprop debug.capy.ib_loop_guard 0` follows such a chain again.
				static Common::DebugFlags::CachedValue ib_loop_guard("debug.capy.ib_loop_guard", 1);
				if (!execution.m_chain_conditional && ib_loop_guard.Get() != 0) {
					if (cursor.chain_mark == nullptr) {
						cursor.chain_mark    = cursor.commands.data();
						cursor.chain_mark_dw = cursor.commands.size();
						cursor.chain_since   = 0;
						cursor.chain_span    = 1;
					}
					if (next.commands.data() == cursor.chain_mark &&
					    next.commands.size() == cursor.chain_mark_dw) {
						Common::DebugFlags::NoteOnce(
						    "CapyPS5-Pm4", reinterpret_cast<uint64_t>(next.commands.data()) ^ 0x6c6f6f70ull,
						    "indirect buffer chain 0x%llx (%zu dwords) leads back to itself: ended",
						    static_cast<unsigned long long>(reinterpret_cast<uint64_t>(next.commands.data())),
						    next.commands.size());
						Pm4TraceAnomaly("indirect buffer chain loops back to itself", packet);
						execution.m_next_buffer = {};
						cursor.offset_dw        = total_dw;
						continue;
					}
					next.chain_mark    = cursor.chain_mark;
					next.chain_mark_dw = cursor.chain_mark_dw;
					next.chain_since   = cursor.chain_since + 1;
					next.chain_span    = cursor.chain_span;
					if (next.chain_since == next.chain_span) {
						next.chain_mark    = next.commands.data();
						next.chain_mark_dw = next.commands.size();
						next.chain_since   = 0;
						next.chain_span    = cursor.chain_span * 2;
					}
				}
				cursor = next;
			} else {
				execution.m_buffer_stack.push_back({execution.m_next_buffer});
			}
			execution.m_next_buffer = {};
		}
	}
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances = num_instances;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address, uint32_t count_in_dwords) {
	(void)count_in_dwords;
	uint64_t value = 0;

	switch (op) {
		case 0x00:
			m_predicate_skip = false;
			return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			// One begin/end pair per DB; bit 63 marks each counter ready.
			constexpr uint64_t ready_bit = 1ull << 63u;
			std::array<uint64_t, 32> results {};
			if (!Libs::LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uint64_t>(address), results.data(), sizeof(results))) {
				m_predicate_skip = false;
				return;
			}
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
		} break;
		case 0x03:
			// The wait selector applies only to Z-pass query readiness.
			if (address == nullptr) {
				value = 0;
				break;
			}
			if (!Libs::LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uint64_t>(address), &value, sizeof(value))) {
				value = 0;
			}
			break;
		default:
			LOGF("unknown predication op: 0x%08" PRIx32 " (ignored)\n", op);
			m_predicate_skip = false;
			return;
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default:
			LOGF("unknown predication condition: 0x%08" PRIx32 " (defaulting to no-skip)\n", condition);
			m_predicate_skip = false;
			break;
	}
	if (op == 0x03) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1) < 128) {
			LOGF("\t bool predication: addr=0x%016" PRIx64 ", value=0x%016" PRIx64
			     ", condition=%" PRIu32 ", skip=%u, wait_op=%" PRIu32 "\n",
			     reinterpret_cast<uint64_t>(address), value, condition,
			     m_predicate_skip ? 1u : 0u, wait_op);
		}
	}
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	CountDraw();
	args.index_type_and_size = m_index_type_and_size;
	if (args.instance_count == 0) {
		args.instance_count = m_num_instances;
	}
	if (GraphicsRunDebugDumpEnabled() && (args.base_vertex != 0 || args.first_instance != 0)) {
		LOGF("\t draw indexed offsets: base_vertex = %" PRId32 ", first_instance = %" PRIu32 "\n",
		     args.base_vertex, args.first_instance);
	}
	m_renderer.GetRenderExecutor().DrawIndex(m_submit_id, CurrentBuffer(), args);
	FlushIfIdle();
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	uint64_t index_size = 0;
	switch (m_index_type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default:
			LOGF("unknown index_type_and_size: %u, defaulting to 2\n", m_index_type_and_size);
			index_size = 2;
			break;
	}

	auto* index_addr = reinterpret_cast<const void*>(
	    m_index_base_addr + static_cast<uint64_t>(index_offset) * index_size);

	DrawIndex({.index_count = index_count, .index_addr = index_addr});
}

static void PatchIndirectDrawOffsets(CommandProcessor& cp, IndirectDrawRegisters registers,
                                     uint32_t vertex_offset, uint32_t instance_offset,
                                     uint32_t first_index, uint32_t draw_index) {
	const auto write = [&](uint32_t location, uint32_t value) {
		// PS4 packets leave unused offset registers at 0 rather than SH_NOP.
		if (location == Pm4::SH_NOP || location == 0u) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM ||
		                     g_hw_sh_indirect_func[location] == nullptr);
		if (location >= Pm4::SH_NUM || g_hw_sh_indirect_func[location] == nullptr) {
			return; // a stage with no user-data handler (PS4 ES/LS): nothing reads it
		}
		g_hw_sh_indirect_func[location](cp, location, value);
	};
	write(registers.vertex_offset, vertex_offset);
	write(registers.instance_offset, instance_offset);
	write(registers.index_offset, first_index);
	write(registers.draw_index, draw_index);
}

// UE renders GPU-driven: compute shaders write the indexed draw arguments. Reading them on the
// CPU waited for the GPU every frame (Born of Bread: ~95 ms), so when the arguments are still
// GPU-written, Vulkan reads them instead. The guest layout matches VkDrawIndexedIndirectCommand;
// the vertex shader takes the offset SGPRs from gl_BaseVertex/gl_BaseInstance.
// `setprop debug.capy.gpu_indirect 0` reads the arguments on the CPU again.
bool CommandProcessor::TryGpuIndirectDraw(uint64_t args_addr, uint32_t draw_count,
                                          uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                          bool indexed, uint64_t index_size) {
	static Common::DebugFlags::CachedValue gpu_indirect("debug.capy.gpu_indirect", 1);
	auto& graphics = m_renderer.GetGraphics();
	const auto reject = [&](uint64_t reason) {
		Common::DebugFlags::NoteOnce("CapyPS5-Indirect", 0x494e4400ull + reason,
		                             "GPU indirect draw rejected: reason %llu indexed=%d count=%u "
		                             "vo=0x%x io=0x%x xo=0x%x prim=%u",
		                             static_cast<unsigned long long>(reason), indexed ? 1 : 0,
		                             draw_count, registers.vertex_offset, registers.instance_offset,
		                             registers.index_offset,
		                             static_cast<uint32_t>(CurrentBuffer().GetUserConfig().GetPrimType()));
		return false;
	};
	if (gpu_indirect.Get() == 0) {
		return false;
	}
	if (!ShaderRecompiler::g_host_features.draw_parameters) {
		return reject(10);
	}
	if (!graphics.draw_indirect_first_instance_enabled) {
		return reject(11);
	}
	if (draw_count == 0 || args_addr % 4 != 0) {
		return reject(12);
	}
	if (indexed && ((index_size != 2 && index_size != 4) || m_index_buffer_size == 0)) {
		return reject(13);
	}
	if (registers.index_offset != Pm4::SH_NOP) {
		return reject(14);
	}
	const uint64_t span = static_cast<uint64_t>(draw_count - 1u) * stride_in_bytes +
	                      (indexed ? sizeof(DrawIndexedIndirectArgs) : sizeof(DrawIndirectArgs));
	// Arguments the CPU can read without waiting keep the CPU path.
	if (!m_renderer.GetBufferCache().IsRegionGpuModified(args_addr, span)) {
		return reject(2);
	}
	switch (CurrentBuffer().GetUserConfig().GetPrimType()) {
		// Rect lists draw as 3-vertex patches with the same vertex count (gfx7 numbers them 17).
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy:
		case Prospero::PrimitiveType::kPointList:
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kTriStrip: break;
		default: return reject(3);
	}
	// The offsets must land in the vertex stage's user SGPRs, which start at s8.
	const auto user_sgpr = [](uint32_t location) {
		// PS4 packets leave unused offset registers at 0 rather than SH_NOP; every PS4 indirect
		// draw was rejected here and read its GPU-written arguments on the CPU.
		if (location == Pm4::SH_NOP || location == 0u) {
			return ShaderVertexInputInfo::IndirectNoSgpr;
		}
		return location >= Pm4::SPI_SHADER_USER_DATA_GS_0 && location <= Pm4::SPI_SHADER_USER_DATA_GS_31
		           ? 8u + (location - Pm4::SPI_SHADER_USER_DATA_GS_0)
		           : UINT32_MAX;
	};
	const auto vertex_sgpr   = user_sgpr(registers.vertex_offset);
	const auto instance_sgpr = user_sgpr(registers.instance_offset);
	if (vertex_sgpr == UINT32_MAX || instance_sgpr == UINT32_MAX) {
		return reject(4);
	}
	auto& buffer = CurrentBuffer();
	if (VertexProgramUsesMesh(buffer.GetShaders().GetVs(), buffer.GetRegisters(),
	                          graphics.mesh_shader_enabled)) {
		return reject(5);
	}
	m_num_instances = 1;
	if (!indexed) {
		DrawAutoArgs args {};
		args.vertex_count           = 1;
		args.instance_count         = 1;
		args.offset_source          = DrawOffsetSource::IndirectArgs;
		args.indirect_args          = args_addr;
		args.indirect_count         = draw_count;
		args.indirect_stride        = stride_in_bytes;
		args.indirect_vertex_sgpr   = vertex_sgpr;
		args.indirect_instance_sgpr = instance_sgpr;
		DrawIndexAuto(args);
		return true;
	}
	DrawIndexArgs args {};
	args.index_count            = m_index_buffer_size;
	args.index_addr             = reinterpret_cast<const void*>(m_index_base_addr);
	args.instance_count         = 1;
	args.offset_source          = DrawOffsetSource::IndirectArgs;
	args.indirect_args          = args_addr;
	args.indirect_count         = draw_count;
	args.indirect_stride        = stride_in_bytes;
	args.indirect_vertex_sgpr   = vertex_sgpr;
	args.indirect_instance_sgpr = instance_sgpr;
	m_num_instances             = 1;
	DrawIndex(args);
	return true;
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                         const volatile uint32_t* count_addr,
                                         uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                         uint32_t draw_initiator, bool indexed) {
	CountDraw();
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));

	// A packet read from garbage (a command buffer the game left unwritten, or the CP out of sync
	// with it) carries a null base, a wild count address or an absurd count: skip the draw instead
	// of faulting on the address or looping for billions of records.
	const auto skip = [&](uint64_t reason, const char* what) {
		Common::DebugFlags::NoteOnce("CapyPS5-Indirect", 0x534b4900ull + reason,
		                             "indirect draw skipped: %s (base=0x%llx offset=0x%x count=%u "
		                             "count_addr=0x%llx initiator=0x%x)",
		                             what, static_cast<unsigned long long>(m_draw_indirect_args_base_addr),
		                             data_offset, max_count_or_count,
		                             static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(count_addr)),
		                             draw_initiator);
	};
	if (m_draw_indirect_args_base_addr == 0) {
		skip(0, "no SET_BASE argument address");
		return;
	}

	uint32_t draw_count = max_count_or_count;
	if (count_addr != nullptr) {
		// Read as the guest sees it: unmapped addresses fail instead of raising SIGSEGV, pages the
		// GPU tracker protects still go through its fault handler.
		uint32_t count = 0;
		if (!Libs::LibKernel::Memory::ReadGuestMemory(reinterpret_cast<uintptr_t>(count_addr), &count,
		                                              sizeof(count))) {
			skip(1, "unreadable count address");
			return;
		}
		draw_count = std::min(count, max_count_or_count);
	}

	if (draw_count == 0) {
		return;
	}
	// Far beyond any real multi-draw; each record is a separate host draw on the CPU path.
	constexpr uint32_t MaxIndirectDraws = 1u << 20u;
	if (draw_count > MaxIndirectDraws) {
		skip(2, "absurd draw count");
		return;
	}

	const auto args_size = indexed ? sizeof(DrawIndexedIndirectArgs) : sizeof(DrawIndirectArgs);
	if (stride_in_bytes < args_size) {
		LOGF("DrawIndexIndirectMulti: stride %" PRIu32 " < args_size %zu (ignored)\n", stride_in_bytes, args_size);
		return;
	}

	uint64_t index_size = 0;
	if (indexed) {
		switch (m_index_type_and_size) {
			case 0: index_size = 2; break;
			case 1: index_size = 4; break;
			case 2: index_size = 1; break;
			default:
				LOGF("unknown index_type_and_size: %u, defaulting to 2\n", m_index_type_and_size);
				index_size = 2;
				break;
		}
	}

	// The GPU path issues the records as one draw: it cannot patch a per-record draw index.
	if (registers.draw_index == Pm4::SH_NOP &&
	    TryGpuIndirectDraw(m_draw_indirect_args_base_addr + data_offset, draw_count,
	                       stride_in_bytes, registers, indexed, index_size)) {
		return;
	}
	for (uint32_t i = 0; i < draw_count; i++) {
		const auto args_addr = m_draw_indirect_args_base_addr + data_offset +
		                       static_cast<uint64_t>(i) * stride_in_bytes;

		if (!indexed) {
			DrawIndirectArgs args {};
			if (!Libs::LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args))) {
				continue;
			}
			PatchIndirectDrawOffsets(*this, registers, args.start_vertex_location,
			                         args.start_instance_location, 0, i);
			m_num_instances = args.instance_count;
			DrawIndexAuto({.vertex_count   = args.vertex_count_per_instance,
			               .instance_count = args.instance_count,
			               .first_vertex   = args.start_vertex_location,
			               .first_instance = args.start_instance_location,
			               .offset_source  = DrawOffsetSource::IndirectArgs});
			continue;
		}

		DrawIndexedIndirectArgs args {};
		if (!Libs::LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args))) {
			continue;
		}
		PatchIndirectDrawOffsets(*this, registers, args.base_vertex_location,
		                         args.start_instance_location, args.start_index_location, i);

		auto* index_addr = reinterpret_cast<const void*>(
		    m_index_base_addr + static_cast<uint64_t>(args.start_index_location) * index_size);

		const uint32_t index_count =
		    (m_index_buffer_size != 0
		         ? std::min(args.index_count_per_instance,
		                    m_index_buffer_size -
		                        std::min(args.start_index_location, m_index_buffer_size))
		         : args.index_count_per_instance);
		if (GraphicsRunDebugDumpEnabled() && index_count != args.index_count_per_instance) {
			static std::atomic<uint32_t> log_count {0};
			if (log_count.fetch_add(1, std::memory_order_relaxed) < 64) {
				LOGF("\t DrawIndexIndirectMulti: clamped index_count from %" PRIu32 " to %" PRIu32
				     " using INDEX_BUFFER_SIZE\n",
				     args.index_count_per_instance, index_count);
			}
		}

		m_num_instances = args.instance_count;
		DrawIndex({.index_count    = index_count,
		           .index_addr     = index_addr,
		           .instance_count = args.instance_count,
		           .base_vertex    = static_cast<int32_t>(args.base_vertex_location),
		           .first_instance = args.start_instance_location,
		           .offset_source  = DrawOffsetSource::IndirectArgs});
	}
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode) {
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));

	uint32_t frame_num = 0;

	{
		frame_num = m_renderer.GetGpu().GetFrameNum();
		if (GraphicsRunDebugDumpEnabled()) {
			static std::atomic<uint32_t> log_count {0};
			if (log_count.fetch_add(1, std::memory_order_relaxed) < 1024) {
				const auto& cs = m_sh_ctx.GetCs().cs_regs;
				const auto& oa = m_ucfg.GetGdsOaCounter(m_ucfg.GetGdsOaState().GetIndex());
				LOGF("QueuePoint DispatchDirect: frame=%u submit=%" PRIu64
				     " groups=%ux%ux%u local=%ux%ux%u mode=0x%08" PRIx32 " wave=%u cs=0x%016" PRIx64
				     " oa_index=%u oa_enabled=%s oa_addr=0x%04" PRIx32 " oa_space=0x%08" PRIx32
				     "\n",
				     frame_num, m_submit_id, thread_group_x, thread_group_y, thread_group_z,
				     std::max(cs.num_thread_x, 1u), std::max(cs.num_thread_y, 1u),
				     std::max(cs.num_thread_z, 1u), mode, static_cast<uint32_t>(cs.wave_size),
				     cs.data_addr, m_ucfg.GetGdsOaState().GetIndex(),
				     oa.IsCounterEnabled() ? "true" : "false", oa.GetAddressBytes(),
				     oa.GetSpaceAvailable());
			}
		}

		m_renderer.GetRenderExecutor().DispatchDirect(m_submit_id, CurrentBuffer(), thread_group_x,
		                                              thread_group_y, thread_group_z, mode, IsAsyncComputeQueue());
		FlushIfIdle();
	}
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	if ((mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
		// An earlier dispatch may have written the dimensions: download them from the GPU when
		// they are GPU-owned, as WaitRegMem does, instead of reading stale guest memory.
		vk::DispatchIndirectCommand args;
		bool readable = Libs::LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args));
		if (!readable && m_renderer.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args))) {
			m_renderer.GetBufferCache().ReadMemory(args_addr, sizeof(args));
			readable = Libs::LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args));
		}
		EXIT_NOT_IMPLEMENTED(!readable);
		DispatchDirect(args.x, args.y, args.z, mode);
		return;
	}
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_renderer.GetRenderExecutor().DispatchIndirect(m_submit_id, CurrentBuffer(), args_addr, mode,
	                                                IsAsyncComputeQueue());
	FlushIfIdle();
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	CountDraw();
	if (args.instance_count == 0) {
		args.instance_count = m_num_instances;
	}
	m_renderer.GetRenderExecutor().DrawAuto(m_submit_id, CurrentBuffer(), args);
	FlushIfIdle();
}

void CommandProcessor::WaitFlipDone(uint32_t video_out_handle, uint32_t display_buffer_index) {
	// The SDK stalls only this command processor, not the GPU thread with its other queues: the
	// packet is retried once the buffer's flip is done (FlipQueue wakes the GPU thread).
	if (!m_renderer.GetVideoOut().IsSafeForRendering(static_cast<int>(video_out_handle),
	                                                 static_cast<int>(display_buffer_index))) {
		if (g_current_execution != nullptr && g_current_execution->m_wait_retries++ == 0) {
			SyncRecord("WAIT_FLIP_DONE wait", video_out_handle, display_buffer_index);
		}
		BufferFlush();
		SuspendPm4();
	} else if (g_current_execution != nullptr && g_current_execution->m_wait_retries != 0) {
		SyncRecord("WAIT_FLIP_DONE pass", video_out_handle, display_buffer_index);
		g_current_execution->m_wait_retries = 0;
	}
}

template <typename T>
void CommandProcessor::WriteAtEndOfPipe(uint32_t cache_policy, uint32_t event_write_dest,
                                        uint32_t eop_event_type, uint32_t cache_action,
                                        uint32_t event_index, uint32_t event_write_source,
                                        void* dst_gpu_addr, T value, uint32_t interrupt_selector,
                                        uint32_t interrupt_context_id) {
	static_assert(sizeof(T) == sizeof(uint32_t) || sizeof(T) == sizeof(uint64_t));
	g_gpu_progress.fetch_add(1, std::memory_order_relaxed);
	Common::DebugFlags::WatchWrite("END_OF_PIPE", reinterpret_cast<uint64_t>(dst_gpu_addr), sizeof(T),
	                               static_cast<uint64_t>(value));
	SyncRecord("END_OF_PIPE", reinterpret_cast<uint64_t>(dst_gpu_addr), static_cast<uint64_t>(value),
	           interrupt_selector);

	auto& command = CurrentBuffer();

	if (GraphicsRunDebugDumpEnabled()) {
		const auto bits      = static_cast<unsigned>(sizeof(T) * 8u);
		const auto log_width = static_cast<int>(sizeof(T) * 2u);

		LOGF("CommandProcessor::WriteAtEndOfPipe%u()\n"
		     "\t cache_policy        = 0x%08" PRIx32 "\n"
		     "\t event_write_dest    = 0x%08" PRIx32 "\n"
		     "\t eop_event_type      = 0x%08" PRIx32 "\n"
		     "\t cache_action        = 0x%08" PRIx32 "\n"
		     "\t event_index         = 0x%08" PRIx32 "\n"
		     "\t event_write_source  = 0x%08" PRIx32 "\n"
		     "\t interrupt_selector  = 0x%08" PRIx32 "\n"
		     "\t interrupt_context   = 0x%08" PRIx32 "\n"
		     "\t dst_gpu_addr        = 0x%016" PRIx64 "\n"
		     "\t value               = 0x%0*" PRIx64 "\n",
		     bits, cache_policy, event_write_dest, eop_event_type, cache_action, event_index,
		     event_write_source, interrupt_selector, interrupt_context_id,
		     reinterpret_cast<uint64_t>(dst_gpu_addr), log_width, static_cast<uint64_t>(value));
	}

	EXIT_NOT_IMPLEMENTED(cache_policy != 0x00000000);
	EXIT_NOT_IMPLEMENTED(event_write_dest != 0x00000000);

	bool with_interrupt = false;
	switch (interrupt_selector) {
		case 0x00:
		case 0x03: with_interrupt = false; break;
		case 0x01:
		case 0x02: with_interrupt = true; break;
		default:
			LOGF("unknown interrupt_selector 0x%08" PRIx32 " (defaulting to false)\n", interrupt_selector);
			with_interrupt = false;
			break;
	}

	auto write32 = [&](bool with_writeback) {
		auto* dst  = static_cast<uint32_t*>(dst_gpu_addr);
		auto  data = static_cast<uint32_t>(value);
		if (dst != nullptr) {
			WriteGuestLabel(dst, &data, sizeof(data));
		}

		if (with_interrupt) {
			if (with_writeback) {
				Sync::WriteAtEndOfPipeWithInterruptWriteBack32(m_submit_id, command, dst,
				                                               data, m_interrupt_event_id,
				                                               interrupt_context_id);
			} else {
				Sync::WriteAtEndOfPipeWithInterrupt32(m_submit_id, command, dst, data,
				                                      m_interrupt_event_id, interrupt_context_id);
			}
		} else if (with_writeback) {
			Sync::WriteAtEndOfPipeWithWriteBack32(m_submit_id, command, dst, data);
		} else {
			Sync::WriteAtEndOfPipe32(m_submit_id, command, dst, data);
		}
	};

	switch (event_write_source) {
		case 0x01:
			if constexpr (sizeof(T) == sizeof(uint32_t)) {
				if (eop_event_type == 0x2f && cache_action == 0x00 && event_index == 0x06) {
					auto* dst = static_cast<uint32_t*>(dst_gpu_addr);
					SynchronizeGpu();
					Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(), dst, value & 0xffffu,
					              value >> 16u);
					Sync::WriteAtEndOfPipeGds32(m_submit_id, command, dst, value & 0xffffu,
					                            value >> 16u);
					if (with_interrupt) {
						m_renderer.TriggerInterrupt(m_interrupt_event_id, interrupt_context_id);
					}
					return;
				}
			} else if (eop_event_type == 0x04 && cache_action == 0x00 && event_index == 0x05) {
				write32(false);
				return;
			}
			break;
		case 0x02:
		case 0x04:
			if constexpr (sizeof(T) == sizeof(uint32_t)) {
				if (event_write_source == 0x02 && eop_event_type == 0x2f && event_index == 0x06) {
					switch (cache_action) {
						case 0x00: write32(false); return;
						case 0x38: write32(true); return;
						default: break;
					}
				}
			} else {
				if (event_write_source == 0x04) {
					value = Sync::ReadGpuTimestamp();
				}
				auto write64 = [&](bool with_writeback) {
					auto* dst = static_cast<uint64_t*>(dst_gpu_addr);
					if (dst != nullptr) {
						WriteGuestLabel(dst, &value, sizeof(value));
					}

					if (with_interrupt) {
						if (with_writeback) {
							Sync::WriteAtEndOfPipeWithInterruptWriteBack64(
							    m_submit_id, command, dst, value, m_interrupt_event_id,
							    interrupt_context_id);
						} else {
							Sync::WriteAtEndOfPipeWithInterrupt64(m_submit_id, command, dst,
							                                      value, m_interrupt_event_id,
							                                      interrupt_context_id);
						}
					} else if (with_writeback) {
						Sync::WriteAtEndOfPipeWithWriteBack64(m_submit_id, command, dst,
						                                      value);
					} else {
						Sync::WriteAtEndOfPipe64(m_submit_id, command, dst, value);
					}
				};

				switch (cache_action) {
					case 0x00:
						switch (eop_event_type) {
							case 0x04:
								if (event_index == 0x05) {
									write64(false);
									return;
								}
								break;
							case 0x14:
							case 0x28:
							case 0x2f:
								if (event_index == 0x00) {
									write64(false);
									return;
								}
								break;
							case 0x2b:
							case 0x2d:
							case 0x30:
								if (event_index == 0x00 && !with_interrupt) {
									write64(false);
									return;
								}
								break;
							default: break;
						}
						break;
					case 0x38:
						switch (eop_event_type) {
							case 0x04:
							case 0x14:
							case 0x28:
								if (((eop_event_type == 0x04 || eop_event_type == 0x28) &&
								     event_index == 0x05) ||
								    (event_index == 0x00)) {
									write64(true);
									return;
								}
								break;
							case 0x2b:
							case 0x2d:
								if (event_index == 0x00 && !with_interrupt) {
									write64(true);
									return;
								}
								break;
							case 0x2f:
								if (event_index == 0x06 && !with_interrupt) {
									write64(true);
									return;
								}
								break;
							default: break;
						}
						break;
					case 0x3b:
						if (eop_event_type == 0x04 && event_index == 0x05 && with_interrupt) {
							write64(true);
							return;
						}
						break;
					default: break;
				}
			}
			break;
		default: break;
	}

	static std::atomic<uint32_t> s_unknown_eop_log{0};
	if (s_unknown_eop_log.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("WriteAtEndOfPipe: unhandled combo: src=0x%" PRIx32 ", event=0x%" PRIx32
		     ", cache_act=0x%" PRIx32 ", idx=0x%" PRIx32 ", with_intr=%d, dst=%p, val=0x%" PRIx64
		     " (fallback write)\n",
		     event_write_source, eop_event_type, cache_action, event_index, (int)with_interrupt,
		     dst_gpu_addr, static_cast<uint64_t>(value));
	}
	if constexpr (sizeof(T) == sizeof(uint32_t)) {
		write32(cache_action != 0);
	} else {
		if (event_write_source == 0x04) {
			value = Sync::ReadGpuTimestamp();
		}
		auto* dst = static_cast<uint64_t*>(dst_gpu_addr);
		if (dst != nullptr) {
			WriteGuestLabel(dst, &value, sizeof(value));
		}
		if (with_interrupt) {
			if (cache_action != 0) {
				Sync::WriteAtEndOfPipeWithInterruptWriteBack64(
				    m_submit_id, command, dst, value, m_interrupt_event_id,
				    interrupt_context_id);
			} else {
				Sync::WriteAtEndOfPipeWithInterrupt64(m_submit_id, command, dst,
				                                      value, m_interrupt_event_id,
				                                      interrupt_context_id);
			}
		} else if (cache_action != 0) {
			Sync::WriteAtEndOfPipeWithWriteBack64(m_submit_id, command, dst,
			                                      value);
		} else {
			Sync::WriteAtEndOfPipe64(m_submit_id, command, dst, value);
		}
	}
	return;
}

void CommandProcessor::WriteAtEndOfPipe32(uint32_t cache_policy, uint32_t event_write_dest,
                                          uint32_t eop_event_type, uint32_t cache_action,
                                          uint32_t event_index, uint32_t event_write_source,
                                          void* dst_gpu_addr, uint32_t value,
                                          uint32_t interrupt_selector,
                                          uint32_t interrupt_context_id) {
	WriteAtEndOfPipe(cache_policy, event_write_dest, eop_event_type, cache_action, event_index,
	                 event_write_source, dst_gpu_addr, value, interrupt_selector,
	                 interrupt_context_id);
}

void CommandProcessor::WriteAtEndOfPipe64(uint32_t cache_policy, uint32_t event_write_dest,
                                          uint32_t eop_event_type, uint32_t cache_action,
                                          uint32_t event_index, uint32_t event_write_source,
                                          void* dst_gpu_addr, uint64_t value,
                                          uint32_t interrupt_selector,
                                          uint32_t interrupt_context_id) {
	WriteAtEndOfPipe(cache_policy, event_write_dest, eop_event_type, cache_action, event_index,
	                 event_write_source, dst_gpu_addr, value, interrupt_selector,
	                 interrupt_context_id);
}

void CommandProcessor::EmitGlobalBarrier() {
	Common::LockGuard lock(m_renderer.GetMutex());

	vk::MemoryBarrier2 barrier {};
	barrier.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.srcAccessMask = vk::AccessFlagBits2::eMemoryWrite;
	barrier.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
	barrier.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;

	vk::DependencyInfo dependency {};
	dependency.memoryBarrierCount = 1;
	dependency.pMemoryBarriers    = &barrier;
	if (GpuProfiler::Enabled() && CurrentBuffer().IsRendering()) {
		GpuProfiler::SetEndCaller(__builtin_return_address(0));
	}
	GetScheduler().EndRendering();
	CurrentBuffer().Handle().pipelineBarrier2(dependency);
}

// Partial flushes, cache writebacks and releases only order GPU work, which the renderer's
// resource barriers (compute write hazards, draw write barriers, texture cache transitions)
// already order; KytyPS5 dropped these global barriers (70668fb). Experimental here:
// `setprop debug.capy.event_barriers 0` skips them, 1 (default) keeps them.
static bool EventBarriers() {
	static Common::DebugFlags::CachedValue event_barriers("debug.capy.event_barriers", 1);
	return event_barriers.Get() != 0;
}

void CommandProcessor::EmitReleaseBarrier() {
	if (!EventBarriers()) {
		return;
	}
	// Release labels are written when the packet is parsed, and later GPU work that depends on
	// earlier writes is ordered by its own events or the texture cache. UE4 releases after every
	// occlusion query, so ending the pass here split it at each 4800x2700 depth-only draw.
	// `setprop debug.capy.defer_release_barrier 0` ends the pass as before.
	static Common::DebugFlags::CachedValue defer("debug.capy.defer_release_barrier", 1);
	if (defer.Get() != 0 && CurrentBuffer().IsRendering()) {
		CurrentBuffer().DeferGlobalBarrier();
		return;
	}
	EmitGlobalBarrier();
}

void CommandProcessor::TriggerEopEventAtEndOfPipe(uint32_t interrupt_context_id) {
	Sync::TriggerEopEventAtEndOfPipe(CurrentBuffer(), m_interrupt_event_id, interrupt_context_id);
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (GraphicsRunDebugDumpEnabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}
	// `debug.capy.gpu_profile 2`: log each event and whether it is inside a render pass.
	if (GpuProfiler::Enabled()) {
		static Common::DebugFlags::CachedValue mode("debug.capy.gpu_profile", 0);
		if (mode.Get() == 2) {
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-GpuPass", "event 0x%x index %u rendering %d",
			                    event_type, event_index, CurrentBuffer().IsRendering() ? 1 : 0);
		}
	}

	switch (event_type) {
		// CsPartialFlush, GsPartialFlush, PsPartialFlush, VsPartialFlush.
		case 0x00000007:
		case 0x0000000f:
		case 0x00000010:
		case 0x00000026:
			if (EventBarriers()) EmitGlobalBarrier();
			break;
		// CbDbDataWritebackInvalidate, CbDataWritebackInvalidate.
		case 0x00000016:
		case 0x00000031:
		// DbDataWritebackInvalidate, DbMetadataWritebackInvalidate, CbMetadataWritebackInvalidate.
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (EventBarriers()) EmitGlobalBarrier();
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				LOGF("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64 " (ignored)\n",
				     event_index, event_address);
				break;
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are currently treated as "
				            "always visible; GPU usage may be higher and FPS may be lower.\n");
			});

			// Until host occlusion queries are implemented, publish an always-visible result. The
			// PS5 layout contains one interleaved begin/end pair per DB, and bit 63 marks a result
			// ready.
			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + 1u) & counter_mask;
			break;
		}
		default:
			LOGF_COLOR(Log::Color::Yellow, "unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
			EmitGlobalBarrier();
			break;
	}
}

void CommandProcessor::WriteBackImages() {
	// GPU-written images are copied back without holding any signal: a held signal exposes the host
	// GPU's speed. Guest accesses to them wait for the copies.
	if (m_renderer.GetTextureCache().WriteBackImages()) {
		GetScheduler().Flush();
	}
}

void CommandProcessor::Flip() {
	if (GraphicsRunDebugDumpEnabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}

	// A flip carries a GL2 writeback.
	WriteBackImages();
	auto& command = CurrentBuffer();
	auto request = Sync::PrepareVideoOutFlip(command, m_flip.handle, m_flip.index, m_flip.flip_mode,
	                                         m_flip.flip_arg);
	Sync::WriteAtEndOfPipeOnlyFlip(m_submit_id, command, m_flip.handle, m_flip.index,
	                               m_flip.flip_mode, m_flip.flip_arg, request);
	GetScheduler().Flush();
}

void CommandProcessor::Flip(void* dst_gpu_addr, uint32_t value) {
	// A flip carries a GL2 writeback.
	WriteBackImages();
	auto& command = CurrentBuffer();

	if (GraphicsRunDebugDumpEnabled()) {
		LOGF("CommandProcessor::Flip()\n"
		     "\t dst_gpu_addr = 0x%016" PRIx64 "\n"
		     "\t value        = 0x%08" PRIx32 "\n",
		     reinterpret_cast<uint64_t>(dst_gpu_addr), value);
	}

	PrepareGuestWrite(dst_gpu_addr, sizeof(value));
	std::memcpy(dst_gpu_addr, &value, sizeof(value));
	auto request = Sync::PrepareVideoOutFlip(command, m_flip.handle, m_flip.index, m_flip.flip_mode,
	                                         m_flip.flip_arg);
	Sync::WriteAtEndOfPipeWithFlip32(m_submit_id, command, static_cast<uint32_t*>(dst_gpu_addr),
	                                 value, m_flip.handle, m_flip.index, m_flip.flip_mode,
	                                 m_flip.flip_arg, request);
	GetScheduler().Flush();
}

void CommandProcessor::FlipWithInterrupt(uint32_t eop_event_type, uint32_t cache_action,
                                         void* dst_gpu_addr, uint32_t value) {
	// A flip carries a GL2 writeback.
	WriteBackImages();
	auto& command = CurrentBuffer();

	if (GraphicsRunDebugDumpEnabled()) {
		LOGF("CommandProcessor::FlipWithInterrupt()\n"
		     "\t eop_event_type      = 0x%08" PRIx32 "\n"
		     "\t cache_action        = 0x%08" PRIx32 "\n"
		     "\t dst_gpu_addr        = 0x%016" PRIx64 "\n"
		     "\t value               = 0x%08" PRIx32 "\n",
		     eop_event_type, cache_action, reinterpret_cast<uint64_t>(dst_gpu_addr), value);
	}

	if (eop_event_type != 0x00000004 || cache_action != 0x00000038) {
		LOGF("FlipWithInterrupt: unexpected event type: 0x%08" PRIx32 ", cache_action: 0x%08" PRIx32 " (continuing flip)\n",
		     eop_event_type, cache_action);
	}
	if (dst_gpu_addr != nullptr) {
		PrepareGuestWrite(dst_gpu_addr, sizeof(value));
	std::memcpy(dst_gpu_addr, &value, sizeof(value));
	}
	auto request = Sync::PrepareVideoOutFlip(command, m_flip.handle, m_flip.index, m_flip.flip_mode,
	                                         m_flip.flip_arg);
	Sync::WriteAtEndOfPipeWithInterruptWriteBackFlip32(
	    m_submit_id, command, static_cast<uint32_t*>(dst_gpu_addr), value, m_flip.handle,
	    m_flip.index, m_flip.flip_mode, m_flip.flip_arg, request, m_interrupt_event_id);
	GetScheduler().Flush();
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	auto& command = CurrentBuffer();
	if (g_current_processor != nullptr) {
		LOGF("invalid graphics-thread CPU flip preparation (continuing)\n");
	}
	struct ProcessorScope {
		explicit ProcessorScope(CommandProcessor& processor) { g_current_processor = &processor; }
		~ProcessorScope() { g_current_processor = nullptr; }
	};
	ProcessorScope processor_scope(*this);

	m_renderer.GetVideoOut().PrepareFlip(request_id, command);
	GetScheduler().DeferPriorityOperation(
	    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); }, GuestRange {});
	GetScheduler().Flush();
}

void CommandProcessor::SynchronizeGpu() {
	GetScheduler().Finish();
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_thread;
}

} // namespace Libs::Graphics
