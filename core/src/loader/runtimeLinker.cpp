// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "loader/runtimeLinker.h"

#include "cpu/cpuBackend.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/debugFlags.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/hostException.h"
#include "common/logging/log.h"
#include "common/platform/sysDbg.h"
#include "common/profiler.h"
#include "common/singleton.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/virtualMemory.h"
#include "graphics/host_gpu/pageManager.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/aprHistory.h"
#include "loader/elf.h"
#include "loader/fexGuestPatches.h"
#include "loader/gamePatch.h"
#include "loader/guestInstructionPatcher.h"
#include "loader/jit.h"
#include "loader/symbolDatabase.h"
#include "loader/x64InstructionEmulator.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <magic_enum.hpp>
#include <memory>
#include <set>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#include <ucontext.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <dlfcn.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__ANDROID__)
#include <android/log.h>
#endif
#endif
#endif

namespace Libs::LibKernel {
void SetProgName(const std::string& name);
} // namespace Libs::LibKernel

namespace Loader {

Program::Program() = default;

Program::~Program() = default;

static void FreeTlsBlock(ThreadLocalStorage::Block* block) {
	if (block == nullptr || block->ptr == nullptr) {
		return;
	}

	if (block->free_func != nullptr) {
		block->free_func(block->ptr);
	} else if (block->vm_alloc) {
		EXIT_IF(!Libs::LibKernel::Memory::FreeGuestMemory(reinterpret_cast<uint64_t>(block->ptr),
		                                                  block->alloc_size));
	} else {
		delete[] block->ptr;
	}

	block->ptr        = nullptr;
	block->free_func  = nullptr;
	block->vm_alloc   = false;
	block->alloc_size = 0;
}

static uint64_t AlignUp(uint64_t value, uint64_t alignment) {
	return alignment != 0 ? (value + alignment - 1) & ~(alignment - 1) : value;
}

ThreadLocalStorage::~ThreadLocalStorage() {
	for (auto& [_, block]: tlss) {
		FreeTlsBlock(&block);
	}
}

using atexit_func_t = KYTY_SYSV_ABI void (*)();
using entry_func_t  = KYTY_SYSV_ABI void (*)(EntryParams* params, atexit_func_t atexit_func);
using module_ini_fini_func_t = KYTY_SYSV_ABI int (*)(size_t args, const void* argp,
                                                     module_func_t func);

enum class BindType { Unknown, Local, Global, Weak };

struct RelocationInfo {
	bool        resolved   = false;
	BindType    bind       = BindType::Unknown;
	SymbolType  type       = SymbolType::Unknown;
	uint64_t    value      = 0;
	uint64_t    vaddr      = 0;
	uint64_t    base_vaddr = 0;
	std::string name;
	std::string dbg_name;
	bool        bind_self = false;
};

struct StubbedImportRecord {
	uint32_t    index       = 0;
	uint64_t    patch_vaddr = 0;
	uint64_t    thunk_vaddr = 0;
	std::string name;
	SymbolType  type = SymbolType::Unknown;
	BindType    bind = BindType::Unknown;
	std::string program;
};

static std::vector<StubbedImportRecord> g_stubbed_imports;
static std::atomic_uint32_t             g_unresolved_stub_call_log_count {0};
static std::vector<uint64_t>            g_unresolved_stub_thunk_pages;
static uint64_t                         g_unresolved_stub_thunk_offset = 0;
static constexpr uint64_t               UNRESOLVED_STUB_PAGE_SIZE      = 4096;

static KYTY_SYSV_ABI uint64_t UnresolvedImportStub(uint64_t record_id);

static bool PatchGuestMemory64(uint64_t vaddr, uint64_t value) {
	auto* ptr     = reinterpret_cast<uint64_t*>(vaddr);
	bool  changed = (*ptr != value);
	std::memcpy(ptr, &value, sizeof(value));
	return changed;
}

static uint64_t AllocateUnresolvedImportThunk(uint64_t record_id) {
	constexpr uint64_t thunk_size = 34;

	if (g_unresolved_stub_thunk_pages.empty() ||
	    g_unresolved_stub_thunk_offset + thunk_size > UNRESOLVED_STUB_PAGE_SIZE) {
		auto page = Libs::LibKernel::Memory::AllocateRuntimeMemory(
		    0, UNRESOLVED_STUB_PAGE_SIZE, Common::VirtualMemory::Mode::ExecuteReadWrite,
		    "unresolved_import_thunk");
		EXIT_NOT_IMPLEMENTED(page == 0);
		g_unresolved_stub_thunk_pages.push_back(page);
		g_unresolved_stub_thunk_offset = 0;
	}

	auto* code = reinterpret_cast<uint8_t*>(g_unresolved_stub_thunk_pages.back() +
	                                        g_unresolved_stub_thunk_offset);
	g_unresolved_stub_thunk_offset += thunk_size;

	uint8_t bytes[thunk_size] = {
	    0x48, 0x83, 0xec, 0x08,               // sub rsp, 8
	    0x48, 0xbf, 0, 0, 0, 0, 0, 0, 0, 0, // mov rdi, record_id
	    0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, // mov rax, UnresolvedImportStub
	    0xff, 0xd0,                           // call rax
	    0x48, 0x83, 0xc4, 0x08,               // add rsp, 8
	    0x0f, 0x57, 0xc0,                     // xorps xmm0, xmm0
	    0xc3,                                 // ret
	};
#if !defined(__x86_64__) && !defined(_M_X64)
	const auto target = Cpu::GetOrCreateHleTrampoline(reinterpret_cast<uint64_t>(UnresolvedImportStub), "UnresolvedImportStub");
#else
	const auto target = reinterpret_cast<uint64_t>(UnresolvedImportStub);
#endif
	std::memcpy(bytes + 6, &record_id, sizeof(record_id));
	std::memcpy(bytes + 16, &target, sizeof(target));
	std::memcpy(code, bytes, sizeof(bytes));
	Common::VirtualMemory::FlushInstructionCache(reinterpret_cast<uint64_t>(code), thunk_size);
	return reinterpret_cast<uint64_t>(code);
}

static uint64_t RegisterStubbedImport(uint32_t index, const Program* program,
                                      const RelocationInfo& ri) {
	for (const auto& record: g_stubbed_imports) {
		if (record.patch_vaddr == ri.vaddr) {
			return record.thunk_vaddr;
		}
	}

	StubbedImportRecord record {};
	record.index       = index;
	record.patch_vaddr = ri.vaddr;
	record.name        = ri.name;
	record.type        = ri.type;
	record.bind        = ri.bind;
	record.program     = Common::PathToString(program->file_name);
	g_stubbed_imports.push_back(record);
	const auto record_id                     = g_stubbed_imports.size() - 1;
	const auto thunk                         = AllocateUnresolvedImportThunk(record_id);
	g_stubbed_imports[record_id].thunk_vaddr = thunk;
	return thunk;
}

static KYTY_SYSV_ABI uint64_t UnresolvedImportStub(uint64_t record_id) {
	// A few lines per import: one polled every frame must not use up the log for the others.
	static std::array<std::atomic<uint32_t>, 8192> calls_per_import {};
	const bool first_calls = record_id >= calls_per_import.size() ||
	                         calls_per_import[record_id].fetch_add(1, std::memory_order_relaxed) < 3u;
	const auto log_index   = first_calls ? g_unresolved_stub_call_log_count.fetch_add(1) : 1024u;
	if (log_index < 1024) {
		if (record_id < g_stubbed_imports.size()) {
			const auto& record = g_stubbed_imports[record_id];
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Core",
			                    "Unresolved import stub called [%u]: symbol=%s (record_id=%llu)",
			                    log_index, record.name.c_str(), static_cast<unsigned long long>(record_id));
#endif
			printf("Unresolved import stub called: %s\n", record.name.c_str());
			LOGF("Unresolved import stub called [%u]: patch_vaddr=0x%016" PRIx64
			     " jmprela_index=%" PRIu32 " symbol=%s type=%s bind=%s program=%s\n",
			     log_index, record.patch_vaddr, record.index, record.name.c_str(),
			     magic_enum::enum_name(record.type), magic_enum::enum_name(record.bind),
			     record.program.c_str());
		} else {
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Core",
			                    "Unresolved import stub called [%u]: record_id=%llu <bad-record>",
			                    log_index, static_cast<unsigned long long>(record_id));
#endif
			printf("Unresolved import stub called: <bad-record>\n");
			LOGF("Unresolved import stub called [%u]: record_id=%" PRIu64 " symbol=<bad-record>\n",
			     log_index, record_id);
		}
	}
	return 0;
}

constexpr uint64_t SYSTEM_RESERVED  = 0x800000000u;
constexpr uint64_t CODE_BASE_INCR   = 0x010000000u;
constexpr uint64_t INVALID_OFFSET   = 0x040000000u;
constexpr uint64_t CODE_BASE_OFFSET = 0x100000000u;
constexpr uint64_t INVALID_MEMORY   = SYSTEM_RESERVED + INVALID_OFFSET;

static uint64_t g_desired_base_addr = SYSTEM_RESERVED + CODE_BASE_OFFSET;
static uint64_t g_invalid_memory    = 0;

static Program*              g_tls_main_program        = nullptr;
static thread_local Program* g_tls_cached_main_program = nullptr;
static thread_local uint8_t* g_tls_cached_main_tcb     = nullptr;

static KYTY_SYSV_ABI void RunEntry(uint64_t addr, EntryParams* params, atexit_func_t atexit_func,
                                   void* stack_top) {
#if defined(__x86_64__) || defined(_M_X64)
	auto* func = reinterpret_cast<entry_func_t>(addr);

	if (stack_top != nullptr) {
		const auto aligned_stack_top =
		    reinterpret_cast<uintptr_t>(stack_top) & ~static_cast<uintptr_t>(0x0f);
		const auto guest_rsp = aligned_stack_top - 2u * sizeof(uintptr_t);
		const auto guest_rbp = guest_rsp;

		auto* guest_root_frame = reinterpret_cast<uintptr_t*>(guest_rbp);
		guest_root_frame[0]    = 0;
		guest_root_frame[1]    = 0;

#if defined(__APPLE__)
		// Clang on macOS can allocate plain "r" inputs to r12/r13, which the template
		// clobbers before consuming them. Pin the inputs to registers the SysV guest
		// preserves without changing register allocation on Windows or Linux.
		register entry_func_t func_reg asm("rbx")      = func;
		register uintptr_t    guest_rsp_reg asm("r14") = guest_rsp;
		register uintptr_t    guest_rbp_reg asm("r15") = guest_rbp;
#endif

#if defined(__APPLE__)
		asm volatile(
		    "pushq %%r12\n\t"
		    "pushq %%r13\n\t"
		    "movq %%rsp, %%r12\n\t"
		    "movq %%rbp, %%r13\n\t"
		    "movq %[guest_rsp], %%rsp\n\t"
		    "movq %[guest_rbp], %%rbp\n\t"
		    "callq *%[func]\n\t"
		    "movq %%r13, %%rbp\n\t"
		    "movq %%r12, %%rsp\n\t"
		    "popq %%r13\n\t"
		    "popq %%r12\n\t"
		    :
		    : [func] "r"(func_reg), "D"(params),
		      "S"(atexit_func), [guest_rsp] "r"(guest_rsp_reg), [guest_rbp] "r"(guest_rbp_reg)
		    : "cc", "memory", "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2",
		      "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12",
		      "xmm13", "xmm14", "xmm15");
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		// Windows stack probes use the TEB stack limits during the guest stack switch.
		// bounds, which describe the host stack and are invalid while RSP is in guest memory.
		register entry_func_t func_reg asm("rbx")     = func;
		register uintptr_t    guest_rsp_reg asm("r8") = guest_rsp;
		register uintptr_t    guest_rbp_reg asm("r9") = guest_rbp;
		asm volatile("pushq %%r12\n\t"
		             "pushq %%r13\n\t"
		             "pushq %%r14\n\t"
		             "pushq %%r15\n\t"
		             "movq %%gs:0x08, %%r14\n\t"
		             "movq %%gs:0x10, %%r15\n\t"
		             "xorq %%rcx, %%rcx\n\t"
		             "movq %%rcx, %%gs:0x08\n\t"
		             "movq %%rcx, %%gs:0x10\n\t"
		             "movq %%rsp, %%r12\n\t"
		             "movq %%rbp, %%r13\n\t"
		             "movq %[guest_rsp], %%rsp\n\t"
		             "movq %[guest_rbp], %%rbp\n\t"
		             "callq *%[func]\n\t"
		             "movq %%r13, %%rbp\n\t"
		             "movq %%r12, %%rsp\n\t"
		             "movq %%r14, %%gs:0x08\n\t"
		             "movq %%r15, %%gs:0x10\n\t"
		             "popq %%r15\n\t"
		             "popq %%r14\n\t"
		             "popq %%r13\n\t"
		             "popq %%r12\n\t"
		             : [guest_rsp] "+r"(guest_rsp_reg), [guest_rbp] "+r"(guest_rbp_reg)
		             : [func] "r"(func_reg), "D"(params), "S"(atexit_func)
		             : "cc", "memory", "rax", "rcx", "rdx", "r10", "r11", "xmm0", "xmm1", "xmm2",
		               "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11",
		               "xmm12", "xmm13", "xmm14", "xmm15");
#else
		// Clobbers prevent inputs from being allocated to r12/r13.
		asm volatile("movq %%rsp, %%r12\n\t"
		             "movq %%rbp, %%r13\n\t"
		             "movq %[guest_rsp], %%rsp\n\t"
		             "movq %[guest_rbp], %%rbp\n\t"
		             "callq *%[func]\n\t"
		             "movq %%r13, %%rbp\n\t"
		             "movq %%r12, %%rsp\n\t"
		             :
		             : [func] "r"(func), "D"(params),
		               "S"(atexit_func), [guest_rsp] "r"(guest_rsp), [guest_rbp] "r"(guest_rbp)
		             : "cc", "memory", "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "r12", "r13",
		               "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
		               "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
#endif
		return;
	}

	uintptr_t guest_root_frame[2] = {};

#if defined(__APPLE__)
	register entry_func_t func_reg asm("rbx")      = func;
	register uintptr_t    guest_rbp_reg asm("r14") = reinterpret_cast<uintptr_t>(guest_root_frame);
#endif

#if defined(__APPLE__) || KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	asm volatile("pushq %%r12\n\t"
	             "pushq %%r13\n\t"
	             "movq %%rbp, %%r12\n\t"
	             "movq %[guest_rbp], %%rbp\n\t"
	             "callq *%[func]\n\t"
	             "movq %%r12, %%rbp\n\t"
	             "popq %%r13\n\t"
	             "popq %%r12\n\t"
	             :
#if defined(__APPLE__)
	             : [func] "r"(func_reg), "D"(params),
	               "S"(atexit_func), [guest_rbp] "r"(guest_rbp_reg)
#else
	             : [func] "r"(func), "D"(params),
	               "S"(atexit_func), [guest_rbp] "r"(guest_root_frame)
#endif
	             : "cc", "memory", "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "xmm0", "xmm1",
	               "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11",
	               "xmm12", "xmm13", "xmm14", "xmm15");
#else
	// Keep inputs out of r12.
	asm volatile("movq %%rbp, %%r12\n\t"
	             "movq %[guest_rbp], %%rbp\n\t"
	             "callq *%[func]\n\t"
	             "movq %%r12, %%rbp\n\t"
	             :
	             : [func] "r"(func), "D"(params),
	               "S"(atexit_func), [guest_rbp] "r"(guest_root_frame)
	             : "cc", "memory", "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "r12", "xmm0",
	               "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
	               "xmm11", "xmm12", "xmm13", "xmm14", "xmm15");
#endif
#else
	Cpu::CpuBackend::Instance()->RunEntry(addr, params, atexit_func, stack_top);
#endif
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
struct MainEntryStackTestState {
	bool      called = false;
	uintptr_t rsp    = 0;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	uintptr_t teb_stack_base  = UINTPTR_MAX;
	uintptr_t teb_stack_limit = UINTPTR_MAX;
#endif
};

static KYTY_SYSV_ABI void TestMainEntryStackCallback(EntryParams* params,
                                                     atexit_func_t /*atexit_func*/) {
	auto* state = reinterpret_cast<MainEntryStackTestState*>(const_cast<char*>(params->argv[0]));
	asm volatile("pushq %%r15\n\t"
	             "pushq %%r14\n\t"
	             "popq %%r14\n\t"
	             "popq %%r15\n\t"
	             :
	             :
	             : "memory");
	asm volatile("movq %%rsp, %0" : "=r"(state->rsp) : : "memory");
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	asm volatile("movq %%gs:0x08, %0\n\t"
	             "movq %%gs:0x10, %1\n\t"
	             : "=r"(state->teb_stack_base), "=r"(state->teb_stack_limit)
	             :
	             : "memory");
#endif
	state->called = true;
}

bool TestMainEntryUsesGuestStack() {
	constexpr uint64_t stack_size = 0x10000;
	const auto         stack_base = Libs::LibKernel::Memory::AllocateRuntimeMemory(
	    0, stack_size, Common::VirtualMemory::Mode::ReadWrite, "main_entry_stack_test");
	if (stack_base == 0) {
		return false;
	}

	MainEntryStackTestState state {};
	EntryParams             params {};
	params.argv[0] = reinterpret_cast<const char*>(&state);
	std::memset(reinterpret_cast<void*>(stack_base), 0xcd, stack_size);
	auto* root_frame = reinterpret_cast<const uintptr_t*>(stack_base + stack_size) - 2;

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	uintptr_t original_teb_stack_base  = 0;
	uintptr_t original_teb_stack_limit = 0;
	asm volatile("movq %%gs:0x08, %0\n\t"
	             "movq %%gs:0x10, %1\n\t"
	             : "=r"(original_teb_stack_base), "=r"(original_teb_stack_limit)
	             :
	             : "memory");
#endif

	RunEntry(reinterpret_cast<uint64_t>(TestMainEntryStackCallback), &params, nullptr,
	         reinterpret_cast<void*>(stack_base + stack_size));

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	uintptr_t restored_teb_stack_base  = 0;
	uintptr_t restored_teb_stack_limit = 0;
	asm volatile("movq %%gs:0x08, %0\n\t"
	             "movq %%gs:0x10, %1\n\t"
	             : "=r"(restored_teb_stack_base), "=r"(restored_teb_stack_limit)
	             :
	             : "memory");
	const bool teb_ok = state.teb_stack_base == 0 && state.teb_stack_limit == 0 &&
	                    restored_teb_stack_base == original_teb_stack_base &&
	                    restored_teb_stack_limit == original_teb_stack_limit;
#else
	constexpr bool teb_ok = true;
#endif

	const bool rsp_ok  = state.rsp >= stack_base && state.rsp < stack_base + stack_size;
	const bool root_ok = root_frame[0] == 0 && root_frame[1] == 0;
	const bool freed   = Libs::LibKernel::Memory::FreeGuestMemory(stack_base, stack_size);
	return state.called && rsp_ok && root_ok && teb_ok && freed;
}

bool TestModuleRelocationUsesWritableHostMapping() {
	constexpr uint64_t page_size = 0x4000;
	constexpr uint64_t value     = 0x4b59545950415443;
	const auto         base      = Libs::LibKernel::Memory::AllocateProgramMemory(
	    0, page_size, Common::VirtualMemory::Mode::ReadWrite, "host_only_patch_test");
	if (base == 0) {
		return false;
	}
	Libs::LibKernel::Memory::SetProgramMemoryProtection(base, page_size,
	                                                    Common::VirtualMemory::Mode::Read);

	Libs::LibKernel::Memory::VirtualQueryInfo before {};
	Libs::LibKernel::Memory::VirtualQueryInfo after {};
	const bool                                before_ok =
	    Libs::LibKernel::Memory::KernelVirtualQuery(reinterpret_cast<const void*>(base), 0, &before,
	                                                sizeof(before)) == 0;
	const bool changed  = PatchGuestMemory64(base, value);
	const bool after_ok = Libs::LibKernel::Memory::KernelVirtualQuery(
	                          reinterpret_cast<const void*>(base), 0, &after, sizeof(after)) == 0;
	const bool value_ok = *reinterpret_cast<const uint64_t*>(base) == value;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	MEMORY_BASIC_INFORMATION mbi {};
	const bool               host_mode_ok =
	    VirtualQuery(reinterpret_cast<const void*>(base), &mbi, sizeof(mbi)) != 0 &&
	    mbi.Protect == PAGE_READWRITE;
#else
	constexpr bool host_mode_ok = true;
#endif
	const bool freed = Libs::LibKernel::Memory::FreeGuestMemory(base, page_size);

	return before_ok && after_ok && changed && value_ok && host_mode_ok && freed &&
	       before.protection == after.protection;
}
#endif

static uint64_t GetAlignedSize(const Elf64_Phdr* p) {
	return (p->p_align != 0 ? (p->p_memsz + (p->p_align - 1)) & ~(p->p_align - 1) : p->p_memsz);
}

static void DbgDumpSymbols(const std::string& folder, Elf64_Sym* symbols, uint64_t size,
                           const char* names) {
	auto folder_str = Common::FixDirectorySlash(folder);

	Common::File::CreateDirectories(folder_str);

	Common::File f;
	f.Create(folder_str + "symbols.txt");

	for (auto* sym = symbols;
	     reinterpret_cast<uint8_t*>(sym) < reinterpret_cast<uint8_t*>(symbols) + size; sym++) {
		f.Printf("----\n");
		f.Printf("st_name = %" PRIu32 ", %s\n", sym->st_name, names + sym->st_name);
		f.Printf("st_info = 0x%02" PRIx8 "\n", sym->st_info);
		f.Printf("st_other = 0x%02" PRIx8 "\n", sym->st_other);
		f.Printf("st_shndx = 0x%04" PRIx16 "\n", sym->st_shndx);
		f.Printf("st_value = 0x%016" PRIx64 "\n", sym->st_value);
		f.Printf("st_size = %" PRIu64 "\n", sym->st_size);
	}

	f.Close();
}

static void DbgDumpRela(const std::string& folder, Elf64_Rela* records, uint64_t size,
                        const char* /*names*/, const char* file_name) {
	auto folder_str = Common::FixDirectorySlash(folder);

	Common::File::CreateDirectories(folder_str);

	Common::File f;
	f.Create(folder_str + file_name);

	for (auto* r = records;
	     reinterpret_cast<uint8_t*>(r) < reinterpret_cast<uint8_t*>(records) + size; r++) {
		f.Printf("----\n"
		         "r_offset = 0x%016" PRIx64 "\n"
		         "r_info = 0x%016" PRIx64 "\n"
		         "r_addend = %" PRId64 "\n",
		         r->r_offset, r->r_info, r->r_addend);
	}

	f.Close();
}

static Common::VirtualMemory::Mode GetMode(Elf64_Word flags) {
	switch (flags) {
		case PF_R: return Common::VirtualMemory::Mode::Read;
		case PF_W: return Common::VirtualMemory::Mode::Write;
		case PF_R | PF_W: return Common::VirtualMemory::Mode::ReadWrite;
		case PF_X: return Common::VirtualMemory::Mode::Execute;
		case PF_X | PF_R: return Common::VirtualMemory::Mode::ExecuteRead;
		case PF_X | PF_W: return Common::VirtualMemory::Mode::ExecuteWrite;
		case PF_X | PF_W | PF_R: return Common::VirtualMemory::Mode::ExecuteReadWrite;

		default: return Common::VirtualMemory::Mode::NoAccess;
	}
}

struct GuestStackFrame {
	GuestStackFrame* next;
	uintptr_t        return_address;
};

static bool IsReadableRange(uint64_t addr, uint64_t size);

static int WalkGuestStack(uint64_t rbp, uint64_t rsp, void** stack, int capacity) {
	constexpr uintptr_t STACK_SIZE = 1024u * 1024u;
	const uintptr_t     code_start = SYSTEM_RESERVED + CODE_BASE_OFFSET;
	const uintptr_t     stack_end  = rsp + STACK_SIZE;
	if (stack == nullptr || capacity <= 0 || rsp == 0 || rbp < rsp || stack_end < rsp ||
	    g_desired_base_addr <= code_start) {
		return 0;
	}

	auto* frame = reinterpret_cast<GuestStackFrame*>(rbp);

	int depth = 0;
	while (depth < capacity) {
		const auto frame_addr = reinterpret_cast<uintptr_t>(frame);
		if (frame_addr < rsp || frame_addr > stack_end - sizeof(GuestStackFrame) ||
		    !IsReadableRange(frame_addr, sizeof(GuestStackFrame)) ||
		    frame->return_address < code_start || frame->return_address >= g_desired_base_addr) {
			break;
		}
		stack[depth++] = reinterpret_cast<void*>(frame->return_address);
		if (reinterpret_cast<uintptr_t>(frame->next) <= frame_addr) {
			break;
		}
		frame = frame->next;
	}
	return depth;
}

// Probe diagnostic ranges without raising another fault.
static bool IsReadableRange(uint64_t addr, uint64_t size) {
	if (addr == 0 || size == 0) {
		return false;
	}

	const uint64_t end = addr + size;
	if (end < addr) {
		return false;
	}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	uint64_t current = addr;
	while (current < end) {
		MEMORY_BASIC_INFORMATION mbi {};
		if (VirtualQuery(reinterpret_cast<const void*>(current), &mbi, sizeof(mbi)) == 0 ||
		    mbi.State != MEM_COMMIT || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0) {
			return false;
		}
		const auto region_end = reinterpret_cast<uint64_t>(mbi.BaseAddress) + mbi.RegionSize;
		if (region_end <= current) {
			return false;
		}
		current = std::min(region_end, end);
	}
#elif defined(__APPLE__)
	// Walk the Mach regions covering the range and require read permission. The fatal
	// report dumps memory behind raw register values, and a fault inside the reporter
	// re-enters the signal handler and wedges the reporting thread.
	uint64_t current = addr;
	while (current < end) {
		mach_vm_address_t              region_addr = current;
		mach_vm_size_t                 region_size = 0;
		vm_region_basic_info_data_64_t info {};
		mach_msg_type_number_t         count       = VM_REGION_BASIC_INFO_COUNT_64;
		mach_port_t                    object_name = MACH_PORT_NULL;
		if (mach_vm_region(mach_task_self(), &region_addr, &region_size, VM_REGION_BASIC_INFO_64,
		                   reinterpret_cast<vm_region_info_t>(&info), &count,
		                   &object_name) != KERN_SUCCESS ||
		    region_addr > current || (info.protection & VM_PROT_READ) == 0) {
			return false;
		}
		current = region_addr + region_size;
	}
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	const auto page_size = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
	if (page_size == 0) {
		return false;
	}

	for (uint64_t current = addr; current < end;) {
		uint8_t probe = 0;

		iovec local {&probe, sizeof(probe)};
		iovec remote {reinterpret_cast<void*>(current), sizeof(probe)};

		if (process_vm_readv(getpid(), &local, 1, &remote, 1, 0) !=
		    static_cast<ssize_t>(sizeof(probe))) {
			return false;
		}

		const uint64_t next = (current & ~(page_size - 1)) + page_size;
		if (next <= current) { // wrapped at the top of the address space
			break;
		}
		current = next;
	}
#else
	(void)end;
#endif
	return true;
}

// One line of the crash report, on stdout and in the Android log.
static void ReportLine(const std::string& line) {
	std::printf("%s\n", line.c_str());
#if defined(__ANDROID__)
	// Not __android_log_print, which cuts the line at 1024 bytes.
	__android_log_write(ANDROID_LOG_ERROR, "CapyPS5-Core", line.c_str());
#endif
}

// Printable ASCII text at `addr` (empty when there is none).
static std::string ReadableText(uint64_t addr) {
	std::string text;
	for (uint64_t i = 0; i < 128; i++) {
		if (((addr + i) & 0xfffu) == 0 || i == 0) {
			if (!IsReadableRange(addr + i, 1)) {
				break;
			}
		}
		const auto c = *reinterpret_cast<const uint8_t*>(addr + i);
		if (c < 0x20 || c >= 0x7f) {
			return c == 0 ? text : std::string();
		}
		text += static_cast<char>(c);
	}
	return text;
}

// Texts the code around the fault refers to: `lea reg, [rip + disp32]`. They name what the game
// was working on when a report is all there is.
static void ReportCodeTexts(uint64_t guest_rip) {
	const uint64_t start = guest_rip - 256;
	if (!IsReadableRange(start, 320)) {
		return;
	}
	const auto* code = reinterpret_cast<const uint8_t*>(start);
	for (uint64_t i = 0; i + 7 <= 320; i++) {
		if ((code[i] & 0xfbu) != 0x48 || code[i + 1] != 0x8d || (code[i + 2] & 0xc7u) != 0x05) {
			continue;
		}
		int32_t disp = 0;
		std::memcpy(&disp, code + i + 3, sizeof(disp));
		const auto target = start + i + 7 + static_cast<int64_t>(disp);
		if (const auto text = ReadableText(target); text.size() >= 2) {
			ReportLine(fmt::format("code text {:+d}: \"{}\"", static_cast<int64_t>(start + i - guest_rip), text));
		}
	}
}

static bool KytyExceptionHandler(const Common::HostException::ExceptionInfo& exception_info) {
	const auto* info = &exception_info;

	if (info->type == Common::HostException::ExceptionType::IllegalInstruction &&
	    Loader::X64InstructionEmulator::TryEmulate(info->native_context)) {
		return true;
	}

	if (info->type == Common::HostException::ExceptionType::AccessViolation) {
		using CoreAccess = Common::HostException::AccessViolationType;
		using GpuAccess  = Libs::Graphics::PageFaultAccess;
		GpuAccess access;
		switch (info->access_violation_type) {
			case CoreAccess::Read: access = GpuAccess::Read; break;
			case CoreAccess::Write: access = GpuAccess::Write; break;
			case CoreAccess::Execute: access = GpuAccess::Execute; break;
			case CoreAccess::Unknown: return false;
		}
#if defined(__ANDROID__)
		if (access == GpuAccess::Write && Common::DebugFlags::VideoProbeEnabled()) {
			const auto start = Common::DebugFlags::g_video_probe_address.load(std::memory_order_acquire);
			const auto size = Common::DebugFlags::g_video_probe_size.load(std::memory_order_relaxed);
			if (start != 0 && info->access_violation_vaddr >= start &&
			    info->access_violation_vaddr - start < size) {
				static std::atomic_uint logged {0};
				if (logged.fetch_add(1, std::memory_order_relaxed) < 48) {
					const auto rip = Cpu::GuestRipFromHostPc(info->exception_address);
					__android_log_print(ANDROID_LOG_WARN, "CapyPS5-VideoProbe",
					                    "CPU write image=0x%llx offset=0x%llx guest_rip=0x%llx host_pc=0x%llx",
					                    static_cast<unsigned long long>(start),
					                    static_cast<unsigned long long>(info->access_violation_vaddr - start),
					                    static_cast<unsigned long long>(rip),
					                    static_cast<unsigned long long>(info->exception_address));
				}
			}
		}
#endif
		if (Libs::LibKernel::Memory::HandleGpuFault(access, info->access_violation_vaddr)) {
			return true;
		}
	}
	// Report whatever guest context can be read safely before terminating: which guest thread
	// faulted, the register file, the faulting code bytes and the top of its stack.
	{
		char thread_name[64] = "(host thread)";
		if (auto self = Libs::LibKernel::PthreadSelfOrNull(); self != nullptr) {
			if (Libs::LibKernel::PthreadGetname(self, thread_name) != 0) {
				std::snprintf(thread_name, sizeof(thread_name), "(unnamed guest thread)");
			}
		}
		char buf[1024];
		std::snprintf(buf, sizeof(buf),
		              "--- Guest fault context ---\nthread: %s\n"
		              "rax=%016" PRIx64 " rbx=%016" PRIx64 " rcx=%016" PRIx64 " rdx=%016" PRIx64 "\n"
		              "rsi=%016" PRIx64 " rdi=%016" PRIx64 " rbp=%016" PRIx64 " rsp=%016" PRIx64 "\n"
		              "r8 =%016" PRIx64 " r9 =%016" PRIx64 " r10=%016" PRIx64 " r11=%016" PRIx64 "\n"
		              "r12=%016" PRIx64 " r13=%016" PRIx64 " r14=%016" PRIx64 " r15=%016" PRIx64,
		              thread_name, info->rax, info->rbx, info->rcx, info->rdx, info->rsi, info->rdi,
		              info->rbp, info->rsp, info->r8, info->r9, info->r10, info->r11, info->r12,
		              info->r13, info->r14, info->r15);
		std::printf("%s\n", buf);
#if defined(__ANDROID__)
		__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", buf);
#endif
		if (const auto guest_rip = Cpu::GuestRipFromHostPc(info->exception_address); guest_rip != 0) {
			const auto* program = Common::Singleton<Loader::RuntimeLinker>::Instance()->FindProgramByAddr(guest_rip);
			std::snprintf(buf, sizeof(buf), "guest rip=0x%016" PRIx64 " (%s +0x%" PRIx64 ")", guest_rip,
			              program != nullptr ? program->file_name.filename().string().c_str() : "?",
			              program != nullptr ? guest_rip - program->base_vaddr : 0);
			std::printf("%s\n", buf);
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", buf);
#endif
			// A wider window, 256 bytes before and 64 after, so the function around the fault can be
			// disassembled from a user's report without the game's executable.
			for (uint64_t start = guest_rip - 256; start < guest_rip + 64; start += 64) {
				if (!IsReadableRange(start, 64)) {
					continue;
				}
				const auto* bytes = reinterpret_cast<const uint8_t*>(start);
				std::string line  = fmt::format("guest code {:+d}:", static_cast<int64_t>(start - guest_rip));
				for (int i = 0; i < 64; i++) {
					line += fmt::format(" {:02x}", bytes[i]);
				}
				std::printf("%s\n", line.c_str());
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", line.c_str());
#endif
			}
			ReportCodeTexts(guest_rip);
			// The x86 bytes around the guest instruction, so a report shows which instruction the
			// JIT stopped on (the host code below is the translation).
			if (IsReadableRange(guest_rip - 16, 32)) {
				const auto* guest_code = reinterpret_cast<const uint8_t*>(guest_rip - 16);
				std::string guest_hex  = "guest code (rip-16 .. rip+16):";
				for (int i = 0; i < 32; i++) {
					char byte_buf[8];
					std::snprintf(byte_buf, sizeof(byte_buf), i == 16 ? " [%02x" : " %02x", guest_code[i]);
					guest_hex += byte_buf;
				}
				guest_hex += " ...";
				std::printf("%s\n", guest_hex.c_str());
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", guest_hex.c_str());
#endif
			}
		}
		if (IsReadableRange(info->exception_address - 48, 96)) {
			const auto* code = reinterpret_cast<const uint8_t*>(info->exception_address - 48);
			std::string hex_str = "code (pc-48 .. pc+48): ";
			for (int i = 0; i < 96; i++) {
				char byte_buf[8];
				std::snprintf(byte_buf, sizeof(byte_buf), "%02x ", code[i]);
				hex_str += byte_buf;
			}
			std::printf("%s\n", hex_str.c_str());
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", hex_str.c_str());
#endif
		}
		if (IsReadableRange(info->rsp, 32 * sizeof(uint64_t))) {
			const auto* stack = reinterpret_cast<const uint64_t*>(info->rsp);
			std::string stack_str = "stack:";
			for (int i = 0; i < 16; i++) {
				char word_buf[32];
				std::snprintf(word_buf, sizeof(word_buf), " %016" PRIx64, stack[i]);
				stack_str += word_buf;
			}
			std::printf("%s\n", stack_str.c_str());
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", stack_str.c_str());
#endif
		}
		// Words on the guest stack that point into a loaded module: a rough guest backtrace. In JIT
		// code FEX keeps guest registers in host ones (arm64: RSP in x8, reported as r8 above).
		{
			uint64_t stack_pointer = info->rsp;
#if defined(__aarch64__)
			if (Cpu::GuestRipFromHostPc(info->exception_address) != 0) {
				stack_pointer = info->r8;
				// FEX keeps the 16 guest registers in fixed host ones (FEXCore Arm64Emitter x64::SRA):
				// rax x4, rcx x7, rdx x5, rbx x6, rsp x8, rbp x9, rsi x10, rdi x11, r8-r11 x12-x15,
				// r12 x16, r13 x17, r14 x19, r15 x29.
				std::string regs = "guest regs:";
				std::string text;
				std::string objects;
#if defined(__ANDROID__)
				if (info->native_context != nullptr) {
					const auto& mc = static_cast<const ucontext_t*>(info->native_context)->uc_mcontext;
					static constexpr std::array<std::pair<const char*, int>, 16> map {{
					    {"rax", 4}, {"rbx", 6}, {"rcx", 7}, {"rdx", 5}, {"rsi", 10}, {"rdi", 11}, {"rbp", 9},
					    {"rsp", 8}, {"r8", 12}, {"r9", 13}, {"r10", 14}, {"r11", 15}, {"r12", 16}, {"r13", 17},
					    {"r14", 19}, {"r15", 29}}};
					for (const auto& [name, reg]: map) {
						const auto value = static_cast<uint64_t>(mc.regs[reg]);
						regs += fmt::format(" {}={:016x}", name, value);
						// Registers that point at text (a name or path the game passed along), as
						// ASCII or UTF-16.
						if (value < 0x10000 || !IsReadableRange(value, 64)) {
							continue;
						}
						// Registers that point at a C++ object: its virtual functions name its class.
						if (value % 8 == 0) {
							auto*      modules = Common::Singleton<Loader::RuntimeLinker>::Instance();
							const auto vtable  = *reinterpret_cast<const uint64_t*>(value);
							const auto* owner = vtable > 0x100000 ? modules->FindProgramByAddr(vtable) : nullptr;
							if (owner != nullptr && vtable % 8 == 0 && IsReadableRange(vtable, 8 * sizeof(uint64_t))) {
								std::string functions;
								int         known = 0;
								for (int i = 0; i < 8; i++) {
									const auto entry = reinterpret_cast<const uint64_t*>(vtable)[i];
									const bool in    = entry > 0x100000 && modules->FindProgramByAddr(entry) == owner;
									known += in ? 1 : 0;
									functions += fmt::format(" {:x}", in ? entry - owner->base_vaddr : 0);
								}
								// Otherwise it is any other pointer into the module, such as a return address.
								if (known >= 2) {
									objects += fmt::format(" {}=+0x{:x}[{} ]", name, vtable - owner->base_vaddr, functions);
								}
							}
						}
						const auto* bytes = reinterpret_cast<const uint8_t*>(value);
						const bool  wide  = bytes[1] == 0 && bytes[0] >= 0x20 && bytes[0] < 0x7f;
						std::string found;
						for (size_t i = 0; i < 64; i += wide ? 2 : 1) {
							const auto c = bytes[i];
							if (c == 0 || (wide && bytes[i + 1] != 0)) {
								break;
							}
							if (c < 0x20 || c >= 0x7f) {
								found.clear();
								break;
							}
							found += static_cast<char>(c);
						}
						if (found.size() >= 4) {
							text += fmt::format(" {}=\"{}\"", name, found);
						}
					}
				}
#endif
				if (regs.size() < 16) {
					regs += fmt::format(" rax={:016x} rdx={:016x} rsp={:016x} rbp={:016x} rsi={:016x} rdi={:016x}",
					                    info->rsi, info->rdi, info->r8, info->r9, info->r10, info->r11);
				}
				std::printf("%s\n", regs.c_str());
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", regs.c_str());
				if (!text.empty()) {
					__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "guest reg text:%s", text.c_str());
				}
				if (!objects.empty()) {
					__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "guest reg objects (vtable[functions]):%s", objects.c_str());
				}
#endif
			}
#endif
			auto*       linker = Common::Singleton<Loader::RuntimeLinker>::Instance();
			std::string trace  = "guest stack code:";
			int         found  = 0;
			std::vector<uint64_t> returns;
			for (uint64_t offset = 0; offset < 4096 * sizeof(uint64_t) && found < 20; offset += sizeof(uint64_t)) {
				if (!IsReadableRange(stack_pointer + offset, sizeof(uint64_t))) {
					break;
				}
				const auto value   = *reinterpret_cast<const uint64_t*>(stack_pointer + offset);
				const auto* program = value > 0x100000 ? linker->FindProgramByAddr(value) : nullptr;
				if (program == nullptr) {
					continue;
				}
				char entry[96];
				std::snprintf(entry, sizeof(entry), " %s+0x%" PRIx64, program->file_name.filename().string().c_str(),
				              value - program->base_vaddr);
				trace += entry;
				found++;
				if (returns.size() < 12) {
					returns.push_back(value);
				}
			}
			std::printf("%s\n", trace.c_str());
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", trace.c_str());
#endif
			// The 24 bytes before each of those words that follows a call instruction (the rest are
			// data that happens to point into a module); a direct call (e8) also names its target.
			for (const auto value: returns) {
				if (!IsReadableRange(value - 24, 24)) {
					continue;
				}
				const auto* bytes   = reinterpret_cast<const uint8_t*>(value - 24);
				const auto  before  = [bytes](int k) { return bytes[24 - k]; };
				const auto  reg2    = [](uint8_t modrm, uint8_t mod) { return (modrm >> 6u) == mod && ((modrm >> 3u) & 7u) == 2; };
				const bool  is_call = before(5) == 0xe8 ||                                 // call rel32
				                     (before(2) == 0xff && reg2(before(1), 3)) ||          // call reg
				                     (before(2) == 0xff && reg2(before(1), 0)) ||          // call [reg]
				                     (before(3) == 0xff && reg2(before(2), 1)) ||          // call [reg+disp8]
				                     (before(4) == 0xff && reg2(before(3), 1)) ||          // call [reg+sib+disp8]
				                     (before(6) == 0xff && (reg2(before(5), 2) || before(5) == 0x15)) || // [reg+disp32], [rip+disp32]
				                     (before(7) == 0xff && reg2(before(6), 2));            // call [reg+sib+disp32]
				if (!is_call) {
					continue;
				}
				const auto* program = linker->FindProgramByAddr(value);
				std::string line    = fmt::format("call site {}+0x{:x}:", program->file_name.filename().string(),
				                                  value - program->base_vaddr);
				for (int i = 0; i < 24; i++) {
					line += fmt::format(" {:02x}", bytes[i]);
				}
				if (bytes[19] == 0xe8) {
					int32_t rel = 0;
					std::memcpy(&rel, bytes + 20, sizeof(rel));
					const uint64_t target = value + static_cast<int64_t>(rel);
					if (const auto* callee = linker->FindProgramByAddr(target); callee != nullptr) {
						line += fmt::format(" -> {}+0x{:x}", callee->file_name.filename().string(),
						                    target - callee->base_vaddr);
					}
				}
				std::printf("%s\n", line.c_str());
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", line.c_str());
#endif
			}
			ReportLine("recent file streaming:");
			for (const auto& line: Libs::LibAmpr::RecentAprActivity()) {
				ReportLine("  " + line);
			}
			// What the game asked the system for just before the fault, on this thread.
			for (const bool failed: {true, false}) {
				std::array<Cpu::HleCallRecord, 24> calls {};
				const auto count  = Cpu::RecentHleCalls(calls.data(), failed ? 12 : 24, failed);
				const auto header = fmt::format("{} ({}):", failed ? "recent failed system calls" : "recent system calls", count);
				std::printf("%s\n", header.c_str());
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", header.c_str());
#endif
				for (size_t i = 0; i < count; i++) {
					const auto& call = calls[i];
					char        name[96];
					const auto* caller = linker->FindProgramByAddr(call.caller);
					const auto  line   = fmt::format("  {}({:#x}, {:#x}, {:#x}) = {:#x} from {}+0x{:x}",
					                                 Cpu::HleFunctionNameNoWait(call.func, name, sizeof(name)), call.a0,
					                                 call.a1, call.a2, call.ret,
					                                 caller != nullptr ? caller->file_name.filename().string() : "?",
					                                 caller != nullptr ? call.caller - caller->base_vaddr : call.caller);
					std::printf("%s\n", line.c_str());
#if defined(__ANDROID__)
					__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", line.c_str());
#endif
				}
			}
		}
		std::fflush(stdout);
	}
#if !defined(_WIN32)
	Dl_info dlinfo {};
	if (dladdr(reinterpret_cast<void*>(info->exception_address), &dlinfo)) {
		char sym_msg[512];
		std::snprintf(sym_msg, sizeof(sym_msg), "Host fault symbol: %s in %s (base %p, offset 0x%lx)\n",
		              dlinfo.dli_sname ? dlinfo.dli_sname : "unknown",
		              dlinfo.dli_fname ? dlinfo.dli_fname : "unknown",
		              dlinfo.dli_fbase,
		              static_cast<unsigned long>(reinterpret_cast<uintptr_t>(reinterpret_cast<void*>(info->exception_address)) - reinterpret_cast<uintptr_t>(dlinfo.dli_fbase)));
		std::printf("%s", sym_msg);
#if defined(__ANDROID__)
		__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "%s", sym_msg);
#endif
	}
	if (IsReadableRange(info->rsp, 32 * sizeof(uint64_t))) {
		const auto* stack = reinterpret_cast<const uint64_t*>(info->rsp);
		for (int i = 0; i < 32; i++) {
			Dl_info frame_info {};
			if (dladdr(reinterpret_cast<void*>(stack[i]), &frame_info) && frame_info.dli_fname) {
				unsigned long offset = static_cast<unsigned long>(stack[i] - reinterpret_cast<uintptr_t>(frame_info.dli_fbase));
#if defined(__ANDROID__)
				__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Core", "Stack frame [%d]: %s (%s base %p + 0x%lx)",
				                    i, frame_info.dli_sname ? frame_info.dli_sname : "unknown",
				                    frame_info.dli_fname, frame_info.dli_fbase, offset);
#endif
			}
		}
	}
#endif
	EXIT("Unhandled host exception: type=%u code=%u pc=0x%016" PRIx64
	     " access=%u address=0x%016" PRIx64 "\n",
	     static_cast<unsigned>(info->type), info->native_code, info->exception_address,
	     static_cast<unsigned>(info->access_violation_type), info->access_violation_vaddr);
}

static void EncodeId64(uint16_t in_id, std::string* out_id) {
	static const char* str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-";
	if (in_id < 0x40u) {
		*out_id += str[in_id];
	} else {
		if (in_id < 0x1000u) {
			*out_id += str[static_cast<uint16_t>(in_id >> 6u) & 0x3fu];
			*out_id += str[in_id & 0x3fu];
		} else {
			*out_id += str[static_cast<uint16_t>(in_id >> 12u) & 0x3fu];
			*out_id += str[static_cast<uint16_t>(in_id >> 6u) & 0x3fu];
			*out_id += str[in_id & 0x3fu];
		}
	}
}

template <class T>
static void GetDynDataOs(Elf64* elf, T* out, Elf64_Sxword tag) {
	if (const auto* dyn = elf->GetDynValue(tag); dyn != nullptr) {
		*out = elf->GetDynamicData<T>(dyn->d_un.d_ptr);
	}
}

template <class T>
static void GetDynData(Elf64* elf, uint64_t base_vaddr, T* out, Elf64_Sxword tag) {
	if (const auto* dyn = elf->GetDynValue(tag); dyn != nullptr) {
		*out = reinterpret_cast<T>(base_vaddr + dyn->d_un.d_ptr);
	}
}

template <class T>
static void GetDynValue(Elf64* elf, T* out, Elf64_Sxword tag) {
	if (const auto* dyn = elf->GetDynValue(tag); dyn != nullptr) {
		*out = dyn->d_un.d_val;
	}
}

template <class T>
static void GetDynValues(Elf64* elf, T* out, Elf64_Sxword tag) {
	for (const auto* dyn: elf->GetDynList(tag)) {
		out->push_back(dyn->d_un.d_val);
	}
}

template <class T>
static void GetDynPtr(Elf64* elf, T* out, Elf64_Sxword tag) {
	if (const auto* dyn = elf->GetDynValue(tag); dyn != nullptr) {
		*out = dyn->d_un.d_ptr;
	}
}

static void KYTY_SYSV_ABI ProgramExitHandler() {
	Common::Singleton<RuntimeLinker>::Instance()->StopAllModules();

	LOGF("exit!!!\n");
}

template <class T>
static void GetDynModules(Elf64* elf, T* out, const char* names, Elf64_Sxword tag) {
	std::vector<uint64_t> needed_modules;
	GetDynValues(elf, &needed_modules, tag);
	for (auto need: needed_modules) {
		ModuleId id {};
		// id.id            = static_cast<int>((need >> 48u) & 0xffffu);
		EncodeId64(static_cast<uint16_t>((need >> 48u) & 0xffffu), &id.id);
		id.version_major = static_cast<int>((need >> 40u) & 0xffu);
		id.version_minor = static_cast<int>((need >> 32u) & 0xffu);
		id.name          = names + (need & 0xffffffff);
		out->push_back(id);
	}
}

template <class T>
static void GetDynLibs(Elf64* elf, T* out, const char* names, Elf64_Sxword tag) {
	std::vector<uint64_t> needed_modules;
	GetDynValues(elf, &needed_modules, tag);
	for (auto need: needed_modules) {
		LibraryId id {};
		// id.id      = static_cast<int>((need >> 48u) & 0xffffu);
		EncodeId64(static_cast<uint16_t>((need >> 48u) & 0xffffu), &id.id);
		id.version = static_cast<int>((need >> 32u) & 0xffffu);
		id.name    = names + (need & 0xffffffff);
		out->push_back(id);
	}
}

// `debug.capy.tls_import_relocs 0`: DTPMOD64 always names the relocated module and the
// DTPOFF64/TPOFF64 relocations stop the emulator, as before.
static bool TlsImportRelocsEnabled() {
	static Common::DebugFlags::CachedValue enabled("debug.capy.tls_import_relocs", 1);
	return enabled.Get() != 0;
}

static RelocationInfo GetRelocationInfo(Elf64_Rela* r, Program* program) {
	KYTY_PROFILER_FUNCTION();

	RelocationInfo ret;
	// SymbolRecord   sr {};

	auto         type    = r->GetType();
	auto         symbol  = r->GetSymbol();
	Elf64_Sxword addend  = r->r_addend;
	auto*        symbols = program->dynamic_info->symbol_table;
	auto*        names   = program->dynamic_info->str_table;
	ret.base_vaddr       = program->base_vaddr;
	ret.vaddr            = ret.base_vaddr + r->r_offset;
	ret.bind_self        = false;

	switch (type) {
		case R_X86_64_GLOB_DAT:
		case R_X86_64_JUMP_SLOT:
		case 1025 /* R_AARCH64_GLOB_DAT */:
		case 1026 /* R_AARCH64_JUMP_SLOT */: addend = 0; [[fallthrough]];
		case R_X86_64_64:
		case 257 /* R_AARCH64_ABS64 */: {
			auto         sym          = symbols[symbol];
			auto         bind         = sym.GetBind();
			auto         sym_type     = sym.GetType();
			uint64_t     symbol_vaddr = 0;
			SymbolRecord sr {};
			switch (sym_type) {
				case STT_NOTYPE: ret.type = SymbolType::NoType; break;
				case STT_FUNC: ret.type = SymbolType::Func; break;
				case STT_OBJECT: ret.type = SymbolType::Object; break;
				default: EXIT("unknown symbol type: %d\n", (int)sym_type);
			}
			switch (bind) {
				case STB_LOCAL:
					symbol_vaddr = ret.base_vaddr + sym.st_value;
					ret.bind     = BindType::Local;
					break;
				case STB_GLOBAL: ret.bind = BindType::Global; [[fallthrough]];
				case STB_WEAK: {
					ret.bind = (ret.bind == BindType::Unknown ? BindType::Weak : ret.bind);
					ret.name = names + sym.st_name;
					program->rt->Resolve(ret.name, ret.type, program, &sr, &ret.bind_self);
					symbol_vaddr = sr.vaddr;
				} break;
				default: EXIT("unknown bind: %d\n", (int)bind);
			}
			ret.resolved = (symbol_vaddr != 0);
			ret.value    = (ret.resolved ? symbol_vaddr + addend : 0);
			ret.name     = sr.name;
			ret.dbg_name = sr.dbg_name;
		} break;
		case R_X86_64_RELATIVE:
		case 1027 /* R_AARCH64_RELATIVE */:
			ret.value    = ret.base_vaddr + addend;
			ret.resolved = true;
			break;
		case R_X86_64_DTPMOD64: {
			// The module id is the Program behind the TLS block (see tls_get_addr). Against a
			// named undefined symbol it is the module that exports it, as FreeBSD's rtld does.
			Program* provider = program;
			if (TlsImportRelocsEnabled() && symbol != 0) {
				const auto& sym = symbols[symbol];
				if (sym.st_shndx == SHN_UNDEF && sym.st_name != 0 &&
				    (sym.GetBind() == STB_GLOBAL || sym.GetBind() == STB_WEAK)) {
					uint64_t offset = 0;
					if (!program->rt->ResolveTls(names + sym.st_name, program, &provider, &offset)) {
						LOGF("Relocate: TLS import %s not found, using the module's own block\n",
						     names + sym.st_name);
						provider = program;
					}
				}
			}
			ret.value    = reinterpret_cast<uint64_t>(provider);
			ret.resolved = true;
			ret.type     = SymbolType::TlsModule;
			ret.bind     = BindType::Local;
			ret.dbg_name = Common::PathToString(provider->file_name);
		} break;
		case R_X86_64_DTPOFF64:
		case R_X86_64_TPOFF64: {
			// Adapted from AnyPS5 e104c894dd and 3ea06c72aa (AnyPS5 contributors).
			if (!TlsImportRelocsEnabled()) {
				EXIT("unknown type: %d\n", (int)type);
			}
			const auto& sym      = symbols[symbol];
			const bool  imported = symbol != 0 && sym.st_shndx == SHN_UNDEF;
			uint64_t    offset   = sym.st_value;
			if (imported) {
				Program* provider = nullptr;
				if (sym.st_name == 0 ||
				    !program->rt->ResolveTls(names + sym.st_name, program, &provider, &offset)) {
					EXIT("TLS relocation %d against unknown import %s in %s\n", (int)type,
					     sym.st_name != 0 ? names + sym.st_name : "<unnamed>",
					     Common::PathToString(program->file_name).c_str());
				}
				// A static TLS offset into another module's block: the blocks are not laid out
				// next to the main one here.
				EXIT_IF(type == R_X86_64_TPOFF64 && provider != program);
			}
			if (type == R_X86_64_DTPOFF64) {
				// Offset of the variable in its module's TLS block.
				ret.value = offset + addend;
			} else {
				// Offset from the thread pointer: only the main executable's block sits right
				// below its TCB (TlsMainGetAddr).
				if (program->elf == nullptr || program->elf->IsShared()) {
					EXIT("TPOFF64 relocation in a shared module: %s\n",
					     Common::PathToString(program->file_name).c_str());
				}
				ret.value = offset + addend - program->tls.tcb_offset;
			}
			ret.resolved = true;
			ret.type     = SymbolType::Tls;
			ret.bind     = BindType::Local;
			ret.name     = sym.st_name != 0 ? names + sym.st_name : "";
		} break;
		default: EXIT("unknown type: %d\n", (int)type);
	}

	return ret;
}

static bool RelocateRecord(uint32_t index, Elf64_Rela* r, Program* program, bool jmprela_table) {
	KYTY_PROFILER_FUNCTION();

	const auto ri      = GetRelocationInfo(r, program);
	auto       value   = ri.value;
	bool       stubbed = false;
	if (!ri.resolved) {
		const bool weak = ri.bind == BindType::Weak || !program->fail_if_global_not_resolved;
		if (!weak) {
			LOGF("Stubbed: %s\n",
			     fmt::format("[{:016x}] <- {:016x}, {}, {}, {}, {}", ri.vaddr, ri.value, ri.name,
			                 magic_enum::enum_name(ri.type), magic_enum::enum_name(ri.bind),
			                 ri.dbg_name).c_str());
		}
		if (ri.type == SymbolType::Object) {
			value = g_invalid_memory;
		} else {
			value   = RegisterStubbedImport(index, program, ri);
			stubbed = true;
		}
	}

	// The target comes from the file: never write outside the module image. A fixed-address
	// executable has base_vaddr 0 and absolute addresses, so its image starts at map_vaddr.
	const uint64_t image_begin = program->map_vaddr;
	const uint64_t image_end   = program->base_vaddr + program->base_size;
	if (image_end < image_begin || image_end - image_begin < sizeof(uint64_t) ||
	    ri.vaddr < image_begin || ri.vaddr - image_begin > image_end - image_begin - sizeof(uint64_t)) {
		EXIT("relocation target 0x%016" PRIx64 " outside module image [0x%016" PRIx64
		     ", 0x%016" PRIx64 "): %s\n",
		     ri.vaddr, image_begin, image_end, Common::PathToString(program->file_name).c_str());
	}
	const bool patched = PatchGuestMemory64(ri.vaddr, value);
	// The TLS initialization image is copied after the module's first relocation pass, and every
	// new thread's block starts from that copy. A relocation into it that resolves later (an
	// import of a module loaded afterwards) patches the copy too, or new threads keep the stub
	// value. `setprop debug.capy.tls_late_relocs 0` patches only the image. Adapted from AnyPS5
	// d659be5632 (AnyPS5 contributors).
	static Common::DebugFlags::CachedValue tls_late_relocs("debug.capy.tls_late_relocs", 1);
	auto& tls = program->tls;
	if (patched && tls_late_relocs.Get() != 0 && tls.init_image.size() >= sizeof(uint64_t) &&
	    ri.vaddr >= tls.image_vaddr && ri.vaddr - tls.image_vaddr <= tls.init_image.size() - sizeof(uint64_t)) {
		std::memcpy(tls.init_image.data() + (ri.vaddr - tls.image_vaddr), &value, sizeof(value));
	}
	if (patched && stubbed) {
		LOGF("Relocate: unresolved %s import patched to stub [%u] [%016" PRIx64 "] <- %016" PRIx64
		     ", %s, %s, %s, %s\n",
		     jmprela_table ? "PLT" : "non-PLT", index, ri.vaddr, value, ri.name.c_str(),
		     magic_enum::enum_name(ri.type), magic_enum::enum_name(ri.bind),
		     Common::PathToString(program->file_name).c_str());
	}

	if (program->dbg_print_reloc && patched && !ri.bind_self &&
	    (ri.bind == BindType::Global || ri.bind == BindType::Weak ||
	     ri.type == SymbolType::TlsModule)) {
		LOGF("Relocate: %s\n",
		     fmt::format("[{:016x}] <- {:016x}, {}, {}, {}, {}", ri.vaddr, ri.value, ri.name,
		                 magic_enum::enum_name(ri.type), magic_enum::enum_name(ri.bind),
		                 ri.dbg_name).c_str());
	}
	return ri.resolved;
}

static void ForEachRelocation(Program* program, auto&& func) {
	const auto& info = *program->dynamic_info;
	for (uint32_t i = 0; i < info.rela_table_total_size / sizeof(Elf64_Rela); ++i) {
		func(info.rela_table + i, i, false);
	}
	for (uint32_t i = 0; i < info.jmprela_table_size / sizeof(Elf64_Rela); ++i) {
		func(info.jmprela_table + i, i, true);
	}
}

static KYTY_MS_ABI uint8_t* TlsMainGetAddr() {
	EXIT_IF(g_tls_main_program == nullptr);

	if (g_tls_cached_main_program == g_tls_main_program && g_tls_cached_main_tcb != nullptr) {
		return g_tls_cached_main_tcb;
	}

	g_tls_cached_main_program = g_tls_main_program;
	g_tls_cached_main_tcb =
	    RuntimeLinker::TlsGetAddr(g_tls_main_program) + g_tls_main_program->tls.tcb_offset;
	return g_tls_cached_main_tcb;
}

static void PatchProgram(Program* program, uint64_t address, uint64_t size) {
	EXIT_IF(program == nullptr);
	EXIT_IF(program->elf == nullptr);

	if (size >= 12) {
		// Replace guest stack-canary/errno stores through fs:[0x28] with nops.
		// Windows x64 cannot host guest FS directly, and an unpatched shared-library access faults
		// at address 0x28.
		const uint8_t fs_store_pattern[8] = {0x64, 0xc7, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00};
		auto*         start_ptr           = reinterpret_cast<uint8_t*>(address);
		auto*         end_ptr             = start_ptr + size - 12;

		for (auto* ptr = start_ptr; ptr <= end_ptr; ptr++) {
			if (memcmp(ptr, fs_store_pattern, sizeof(fs_store_pattern)) == 0) {
				LOGF("Patch fs:[0x28] store at addr: [%016" PRIx64 "]\n",
				     reinterpret_cast<uint64_t>(ptr));
				if (ptr + 16 < start_ptr + size && ptr[12] == 0xcd && ptr[13] == 0x45 &&
				    ptr[14] == 0x90 && ptr[15] == 0x0f && ptr[16] == 0x0b) {
					ptr[0] = 0x5d; // pop rbp
					ptr[1] = 0xc3; // ret
					std::memset(ptr + 2, 0x90, 15);
				} else {
					std::memset(ptr, 0x90, 12);
				}
			}
		}
	}

	if (!program->elf->IsShared() && program->tls.handler_vaddr != 0 &&
	    size >= Jit::Call9::GetSize()) {
		// Replace:
		//   66 66 66
		//   mov <reg>, qword ptr fs:[0x00]
		// with:
		//   call <handler>
		//   mov <reg>,rax
		//   nop ...
		const uint8_t tls_pattern[5]       = {0x64, 0x48, 0x8B, 0x00, 0x25};
		const uint8_t zero_displacement[4] = {};

		EXIT_IF(Jit::Call9::GetSize() != 9);

		auto* start_ptr = reinterpret_cast<uint8_t*>(address);
		auto* end_ptr   = start_ptr + size - Jit::Call9::GetSize();

		for (auto* ptr = start_ptr; ptr <= end_ptr; ptr++) {
			auto*  inst_ptr     = ptr;
			size_t prefix_count = 0;
			while (prefix_count < 3 && inst_ptr < start_ptr + size && *inst_ptr == 0x66) {
				inst_ptr++;
				prefix_count++;
			}

			if (inst_ptr + Jit::Call9::GetSize() > start_ptr + size) {
				break;
			}

			const uint8_t modrm = inst_ptr[3];
			if (memcmp(inst_ptr, tls_pattern, 3) == 0 && (modrm & 0xc7u) == 0x04u &&
			    inst_ptr[4] == tls_pattern[4] &&
			    memcmp(inst_ptr + 5, zero_displacement, sizeof(zero_displacement)) == 0) {
				LOGF("Patch tls at addr: [%016" PRIx64 "]\n", reinterpret_cast<uint64_t>(inst_ptr));

				const auto reg = (modrm >> 3u) & 7u;
				EXIT_NOT_IMPLEMENTED(reg == 4u);

				// A raw scan can encounter a 0x66 in the preceding instruction, so do not
				// overwrite it. Call9 starts with REX.W to neutralize genuine 0x66
				// prefixes on AMD processors (before it could turn E8 into callw 16bit).
				auto* code = new (inst_ptr) Jit::Call9;
				code->SetFunc(reg == 0
				                  ? program->tls.handler_vaddr
				                  : program->tls.handler_vaddr + Jit::TlsRegStub::GetOffset(reg));
				ptr += prefix_count + Jit::Call9::GetSize() - 1;
			}
		}
	}
}

uint64_t RuntimeLinker::GetEntry() {
	// EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);

	for (const auto* p: m_programs) {
		if (p->elf != nullptr && !p->elf->IsShared()) {
			return p->elf->GetEntry() + p->base_vaddr;
		}
	}
	return 0;
}

uint64_t RuntimeLinker::GetProcParam() {
	// EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);

	for (const auto* p: m_programs) {
		if (p->elf != nullptr && !p->elf->IsShared()) {
			return p->proc_param_vaddr;
		}
	}
	return 0;
}

void RuntimeLinker::DbgDump(const std::string& folder) {
	KYTY_PROFILER_FUNCTION();

	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);

	for (const auto* p: m_programs) {
		auto folder_str = Common::FixDirectorySlash(folder);
		folder_str += Common::FilenameWithoutDirectory(Common::PathToGenericString(p->file_name));

		EXIT_IF(p->elf == nullptr);

		p->elf->DbgDump(folder_str);

		if (p->dynamic_info != nullptr) {
			EXIT_NOT_IMPLEMENTED(p->dynamic_info->symbol_table_entry_size != 0 &&
			                     p->dynamic_info->symbol_table_entry_size != sizeof(Elf64_Sym));
			EXIT_NOT_IMPLEMENTED(p->dynamic_info->rela_table_entry_size != 0 &&
			                     p->dynamic_info->rela_table_entry_size != sizeof(Elf64_Rela));
			// EXIT_NOT_IMPLEMENTED(p->dynamic_info->jmprela_table == nullptr);
			// EXIT_NOT_IMPLEMENTED(p->dynamic_info->rela_table == nullptr);
			// EXIT_NOT_IMPLEMENTED(p->dynamic_info->symbol_table == nullptr);

			if (p->dynamic_info->symbol_table != nullptr) {
				DbgDumpSymbols(folder_str, p->dynamic_info->symbol_table,
				               p->dynamic_info->symbol_table_total_size,
				               p->dynamic_info->str_table);
			}
			if (p->dynamic_info->jmprela_table != nullptr) {
				DbgDumpRela(folder_str, p->dynamic_info->jmprela_table,
				            p->dynamic_info->jmprela_table_size, p->dynamic_info->str_table,
				            "jmprela_table.txt");
			}
			if (p->dynamic_info->rela_table != nullptr) {
				DbgDumpRela(folder_str, p->dynamic_info->rela_table,
				            p->dynamic_info->rela_table_total_size, p->dynamic_info->str_table,
				            "rela_table.txt");
			}
		}

		if (p->export_symbols != nullptr) {
			p->export_symbols->DbgDump(folder_str, "export_symbols.txt");
		}
		if (p->import_symbols != nullptr) {
			p->import_symbols->DbgDump(folder_str, "import_symbols.txt");
		}
	}
}

void RuntimeLinker::RelocateAll() {
	// EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);

	for (auto* p: m_programs) {
		Relocate(p);
	}
}

void RuntimeLinker::RelocateProgram(Program* program) {
	Common::LockGuard lock(m_mutex);

	EXIT_IF(program == nullptr);
	EXIT_IF(std::find(m_programs.begin(), m_programs.end(), program) == m_programs.end());

	RelocateAll();
	if (!GamePatch::ApplyPending(program)) {
		EXIT("Failed to apply pending game cheat\n");
	}
}

void RuntimeLinker::UnloadProgram(Program* program) {
	// EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);

	auto it = std::find(m_programs.begin(), m_programs.end(), program);
	EXIT_IF(it == m_programs.end());
	m_programs.erase(it);

	for (auto* importer: m_programs) {
		const auto& info = *importer->dynamic_info;
		const auto rela_count =
		    static_cast<uint32_t>(info.rela_table_total_size / sizeof(Elf64_Rela));
		ForEachRelocation(importer, [&](Elf64_Rela* r, uint32_t index, bool jmprela) {
			const auto bit_index = (jmprela ? rela_count : 0) + index;
			auto&      bits      = importer->rela_bits[bit_index >> 3u];
			const auto mask      = 1u << (bit_index & 7u);
			const auto type      = r->GetType();
			if ((bits & mask) == 0 || (type != R_X86_64_64 && type != R_X86_64_GLOB_DAT &&
			                           type != R_X86_64_JUMP_SLOT)) {
				return;
			}
			const auto& symbol = info.symbol_table[r->GetSymbol()];
			if (symbol.GetBind() != STB_GLOBAL && symbol.GetBind() != STB_WEAK) {
				return;
			}
			const auto value =
			    *reinterpret_cast<const uint64_t*>(importer->base_vaddr + r->r_offset);
			const auto address = value - (type == R_X86_64_64 ? r->r_addend : 0);
			if (address < program->base_vaddr ||
			    address >= program->base_vaddr + program->mapped_size) {
				return;
			}
			SymbolType symbol_type;
			switch (symbol.GetType()) {
				case STT_NOTYPE: symbol_type = SymbolType::NoType; break;
				case STT_FUNC: symbol_type = SymbolType::Func; break;
				case STT_OBJECT: symbol_type = SymbolType::Object; break;
				default: return;
			}
			const std::string name = info.str_table + symbol.st_name;
			if (program->export_symbols->FindByNid(name.substr(0, name.find('#')), symbol_type,
			                                       address) != nullptr) {
				bits &= ~mask;
				if (RelocateRecord(index, r, importer, jmprela)) {
					bits |= mask;
				}
			}
		});
	}
	DeleteProgram(program);
}

RuntimeLinker::RuntimeLinker(): m_symbols(std::make_unique<SymbolDatabase>()) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
}

RuntimeLinker::~RuntimeLinker() {
	Clear();
}

Program* RuntimeLinker::LoadProgram(const std::filesystem::path& elf_name) {
	KYTY_PROFILER_FUNCTION();

	Common::LockGuard lock(m_mutex);

	static int32_t id_seq = 0;

	LOGF("Loading: %s\n", Common::PathToString(elf_name).c_str());

	auto  program_owner = std::make_unique<Program>();
	auto* program       = program_owner.get();

	program->rt        = this;
	program->file_name = elf_name;
	program->unique_id = ++id_seq;

	program->elf = std::make_unique<Elf64>();
	program->elf->Open(elf_name);

	if (program->elf->IsValid()) {
		LoadProgramToMemory(program);
		ParseProgramDynamicInfo(program);
		CreateSymbolDatabase(program);
	} else {
		EXIT("elf is not valid: %s\n", Common::PathToString(elf_name).c_str());
	}

	if (m_programs.empty()) {
		m_main_is_ps4.store(!program->elf->IsNextGen(), std::memory_order_relaxed);
	}
	m_programs.push_back(program_owner.release());

	if (!program->elf->IsShared()) {
		program->fail_if_global_not_resolved = false;
		Libs::LibKernel::SetProgName(elf_name.filename().string());
	}

	if (Common::ToLower(Common::DirectoryWithoutFilename(Common::PathToGenericString(elf_name)))
	        .ends_with("_module/")) {
		program->fail_if_global_not_resolved = false;
	}

	return program;
}

void RuntimeLinker::SaveMainProgram(const std::filesystem::path& elf_name) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);

	for (const auto* p: m_programs) {
		EXIT_IF(p->elf == nullptr);

		if (!p->elf->IsShared()) {
			p->elf->Save(elf_name);
			break;
		}
	}
}

void RuntimeLinker::SaveProgram(Program* program, const std::filesystem::path& elf_name) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);

	if (auto it = std::find(m_programs.begin(), m_programs.end(), program);
	    it != m_programs.end()) {
		EXIT_IF((*it)->elf == nullptr);

		(*it)->elf->Save(elf_name);
	} else {
		EXIT("program not found");
	}
}

void RuntimeLinker::Execute(const std::filesystem::path& game_patch) {
	KYTY_PROFILER_THREAD("Thread_Main");

	Libs::LibKernel::PthreadInitSelfForMainThread();
	auto* main_stack_top = Libs::LibKernel::PthreadCreateMainGuestStack();

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	// Guest code has no Windows stack probes and may jump over the guard page. Module
	// initializers execute on the host stack too, so grow it before calling any guest code.
	size_t expanded_size = 0;
	while (expanded_size < static_cast<size_t>(768) * 1024) {
		sys_dbg_stack_info_t stack {};
		SysStackUsage(stack);
		*reinterpret_cast<uint32_t*>(stack.guard_addr) = 0;
		expanded_size += stack.guard_size;
	}
#endif

	// The runtime automatically loads libc; other PRXs are requested by the application. PS4
	// executables also get the modules they import that the game ships in sce_module (Fios2,
	// NpToolkit...): the PS4 system loads those at startup.
	const auto libc_path = Libs::LibKernel::FileSystem::GetRealFilename("/app0/sce_module/libc.prx");
	auto* libc = Common::File::IsFileExisting(libc_path) ? LoadProgram(libc_path) : nullptr;
	std::vector<Program*> shipped_modules;
	if (auto* main_program = m_programs.empty() ? nullptr : m_programs.front();
	    main_program != nullptr && main_program->elf != nullptr && !main_program->elf->IsNextGen() &&
	    main_program->dynamic_info != nullptr) {
		// Modules import modules too: libc.prx is what needs libSceFios2 in some games.
		std::vector<Program*> pending {main_program};
		if (libc != nullptr) {
			pending.push_back(libc);
		}
		std::set<std::string> requested {"libc"};
		while (!pending.empty()) {
			const auto* importer = pending.back();
			pending.pop_back();
			if (importer->dynamic_info == nullptr) {
				continue;
			}
			for (const auto& module: importer->dynamic_info->import_modules) {
				if (module.name.empty() || !requested.insert(module.name).second) {
					continue;
				}
				const auto path = Libs::LibKernel::FileSystem::GetRealFilename("/app0/sce_module/" +
				                                                               module.name + ".prx");
				if (Common::File::IsFileExisting(path)) {
					auto* loaded = LoadProgram(path);
					shipped_modules.push_back(loaded);
					pending.push_back(loaded);
				}
			}
		}
	}
	RelocateAll();
	// The process parameters size a PS4 title's direct memory; read them relocated, before libc's
	// startup allocates.
	if (MainProgramIsPs4()) {
		Libs::LibKernel::Memory::ConfigurePs4DirectMemory(GetProcParam());
	}

	if (!game_patch.empty()) {
		if (!GamePatch::Apply(game_patch, m_programs.empty() ? nullptr : m_programs.front(),
		                      m_programs)) {
			EXIT("Failed to apply game cheat\n");
		}
	}
	// The PS4 libc has no DT_INIT: its startup (heap, the game's malloc replacement) sits in
	// DT_PREINIT_ARRAY, which the PS4 dynamic linker runs before anything else. PS5 modules are
	// left as they were.
	const auto run_preinit = [](Program* program) {
		if (program == nullptr || program->elf == nullptr || program->elf->IsNextGen()) {
			return;
		}
		const auto& info = *program->dynamic_info;
		for (uint64_t i = 0; info.preinit_array_vaddr != 0 && i < info.preinit_array_size / 8; i++) {
			const auto func = *reinterpret_cast<const uint64_t*>(program->base_vaddr + info.preinit_array_vaddr + i * 8);
			if (func == 0 || func == ~uint64_t {0}) {
				continue;
			}
			LOGF("--- Preinit: %s [%" PRIu64 "] = 0x%016" PRIx64 "\n", Common::PathToString(program->file_name).c_str(), i,
			     func);
#if !defined(__x86_64__) && !defined(_M_X64)
			Cpu::CpuBackend::Instance()->RunModuleInit(func, 0, nullptr, nullptr);
#else
			reinterpret_cast<module_ini_fini_func_t>(func)(0, nullptr, nullptr);
#endif
		}
	};
	// A PS4 module may start at address 0 of its text: libc.prx's DT_INIT is 0, and that routine
	// runs its static constructors (the classic locale C++ streams read, among others).
	const auto has_init = [](const Program* program) {
		return program != nullptr && (program->dynamic_info->init_vaddr != 0 ||
		                              (program->dynamic_info->has_init && !program->elf->IsNextGen()));
	};
	run_preinit(libc);
	if (has_init(libc)) {
		StartModule(libc, 0, nullptr, nullptr);
	}
	for (auto* module: shipped_modules) {
		run_preinit(module);
		if (has_init(module)) {
			StartModule(module, 0, nullptr, nullptr);
		}
	}

	LOGF_COLOR(Log::Color::BrightYellow, "---\n--- Execute: %s\n---\n", "Main");

	if (auto entry = GetEntry(); entry != 0) {
		const auto& arguments = Config::GetGuestArguments();
		std::vector<std::string> effective_args = arguments;
		if (effective_args.empty() || effective_args[0].empty()) {
			effective_args = {"/app0/eboot.bin"};
		}

		size_t total_str_bytes = 0;
		for (const auto& arg: effective_args) {
			total_str_bytes += arg.size() + 1;
		}

		const auto params_size = offsetof(EntryParams, argv) +
		                         (effective_args.size() + 2) * sizeof(const char*);
		uintptr_t stack_cursor = reinterpret_cast<uintptr_t>(main_stack_top) - 0x100u;
		stack_cursor -= total_str_bytes;
		char* guest_str_buf = reinterpret_cast<char*>(stack_cursor);
		stack_cursor = (stack_cursor - params_size) & ~static_cast<uintptr_t>(0x0f);
		auto* params = reinterpret_cast<EntryParams*>(stack_cursor);
		std::memset(params, 0, params_size);

		size_t str_offset = 0;
		for (const auto& arg: effective_args) {
			char* dst = guest_str_buf + str_offset;
			std::memcpy(dst, arg.c_str(), arg.size() + 1);
			params->argv[params->argc++] = dst;
			str_offset += arg.size() + 1;
		}
		params->argv[params->argc] = nullptr;

		LOGF("stack_addr = %" PRIx64 "\n", reinterpret_cast<uint64_t>(params));

		RunEntry(entry, params, ProgramExitHandler,
		         reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(params) - 0x1000u));
	}
}

void RuntimeLinker::Clear() {
	// EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());

	Common::LockGuard lock(m_mutex);
	GamePatch::Clear();

	for (auto* p: m_programs) {
		DeleteProgram(p);
	}
	m_programs.clear();
	for (const auto page: g_unresolved_stub_thunk_pages) {
		EXIT_IF(!Libs::LibKernel::Memory::FreeGuestMemory(page, UNRESOLVED_STUB_PAGE_SIZE));
	}
	g_unresolved_stub_thunk_pages.clear();
	g_unresolved_stub_thunk_offset = 0;
	g_stubbed_imports.clear();
	g_unresolved_stub_call_log_count.store(0);
	if (g_invalid_memory != 0) {
		EXIT_IF(!Libs::LibKernel::Memory::FreeGuestMemory(g_invalid_memory, 4096));
		g_invalid_memory = 0;
	}
	g_tls_main_program        = nullptr;
	g_tls_cached_main_program = nullptr;
	g_tls_cached_main_tcb     = nullptr;
	g_desired_base_addr       = SYSTEM_RESERVED + CODE_BASE_OFFSET;
	m_symbols.reset();
}

bool RuntimeLinker::ResolveTls(const std::string& name, Program* program, Program** provider,
                               uint64_t* offset) {
	EXIT_IF(program == nullptr || provider == nullptr || offset == nullptr);

	Common::LockGuard lock(m_mutex);

	auto ids = Common::Split(name, '#');
	if (ids.size() != 3) {
		return false;
	}
	const LibraryId* l = FindLibrary(*program, ids.at(1));
	const ModuleId*  m = FindModule(*program, ids.at(2));
	if (l == nullptr || m == nullptr) {
		return false;
	}
	SymbolResolve sr {};
	sr.name                 = ids.at(0);
	sr.library              = l->name;
	sr.library_version      = l->version;
	sr.module               = m->name;
	sr.module_version_major = m->version_major;
	sr.module_version_minor = m->version_minor;
	sr.type                 = SymbolType::Tls;

	for (auto* p: m_programs) {
		if (p == nullptr || p->tls_export_symbols == nullptr) {
			continue;
		}
		const auto& libs    = p->dynamic_info->export_libs;
		const auto& modules = p->dynamic_info->export_modules;
		if (std::find(libs.begin(), libs.end(), *l) == libs.end() ||
		    std::find(modules.begin(), modules.end(), *m) == modules.end()) {
			continue;
		}
		if (const auto* rec = p->tls_export_symbols->Find(sr); rec != nullptr) {
			*provider = p;
			*offset   = rec->vaddr;
			LOGF("Link: TLS import %s -> %s+0x%" PRIx64 "\n", name.c_str(),
			     Common::PathToString(p->file_name).c_str(), rec->vaddr);
			return true;
		}
	}
	return false;
}

void RuntimeLinker::Resolve(const std::string& name, SymbolType type, Program* program,
                            SymbolRecord* out_info, bool* bind_self) {
	KYTY_PROFILER_FUNCTION();

	Common::LockGuard lock(m_mutex);

	EXIT_IF(out_info == nullptr);

	auto ids = Common::Split(name, '#');

	if (bind_self != nullptr) {
		*bind_self = false;
	}

	if (ids.size() == 3) {
		const LibraryId* l = FindLibrary(*program, ids.at(1));
		const ModuleId*  m = FindModule(*program, ids.at(2));

		// `library` (as SymbolDatabase::LibraryOfName gives it) restricts the search to exports of
		// that library, under any version or module; nullptr searches every library.
		auto find_by_nid = [this, type](const std::string& nid, const std::string* library,
		                                SymbolRecord* out) -> bool {
			if (m_symbols != nullptr) {
				if (const auto* rec = m_symbols->FindByNid(nid, type, 0, library); rec != nullptr) {
					*out = *rec;
					return true;
				}
			}

			for (auto* p: m_programs) {
				if (p != nullptr && p->export_symbols != nullptr) {
					if (const auto* rec = p->export_symbols->FindByNid(nid, type, 0, library);
					    rec != nullptr) {
						*out = *rec;
						return true;
					}
				}
			}

			return false;
		};

		// An export of the same library (other version or module) is preferred. A match in another
		// library can have another ABI behind the same mangled name (libSceJson v1 imports would
		// land in the libSceJson2 HLE), so each one is logged, and
		// `debug.capy.nid_fallback_cross_lib 0` refuses them. The default keeps the cross-library
		// fallback, which titles may rely on today. Prompted by AnyPS5 e3bf64c8da.
		auto resolve_by_nid = [&find_by_nid](const std::string& nid, const std::string* library,
		                                     SymbolRecord* out) -> bool {
			EXIT_IF(out == nullptr);

			if (library == nullptr) {
				return find_by_nid(nid, nullptr, out);
			}
			if (find_by_nid(nid, library, out)) {
				return true;
			}
			SymbolRecord other {};
			if (!find_by_nid(nid, nullptr, &other)) {
				return false;
			}
			static Common::DebugFlags::CachedValue cross_lib("debug.capy.nid_fallback_cross_lib", 1);
			const bool allowed = cross_lib.Get() != 0;
			LOGF_COLOR(Log::Color::Yellow, "PS5 NID fallback across libraries (%s): %s from %s -> %s\n",
			           allowed ? "bound" : "refused", nid.c_str(), library->c_str(), other.name.c_str());
#if defined(__ANDROID__)
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Link",
			                    "NID fallback across libraries (%s): %s from %s -> %s",
			                    allowed ? "bound" : "refused", nid.c_str(), library->c_str(),
			                    other.name.c_str());
#endif
			if (!allowed) {
				return false;
			}
			*out = other;
			return true;
		};

		if (l != nullptr && m != nullptr) {
			SymbolResolve sr {};
			sr.name                 = ids.at(0);
			sr.library              = l->name;
			sr.library_version      = l->version;
			sr.module               = m->name;
			sr.module_version_major = m->version_major;
			sr.module_version_minor = m->version_minor;
			sr.type                 = type;

			const SymbolRecord* rec = nullptr;

			const auto find_in_programs = [&]() -> const SymbolRecord* {
				for (auto* p: m_programs) {
					const auto& libs = p->dynamic_info->export_libs;
					const auto& modules = p->dynamic_info->export_modules;
					if (p->export_symbols == nullptr ||
					    std::find(libs.begin(), libs.end(), *l) == libs.end() ||
					    std::find(modules.begin(), modules.end(), *m) == modules.end()) {
						continue;
					}
					if (const auto* found = p->export_symbols->Find(sr); found != nullptr) {
						if (bind_self != nullptr) {
							*bind_self = (p == program);
						}
						return found;
					}
				}
				return nullptr;
			};

			// PS4 executables (backward compatibility) run the system modules they ship, as on a
			// PS4: libc.prx's own startup sets up its heap and the game's malloc replacement, which
			// the HLE libc written for PS5 games would bypass. HLE covers what no module exports.
			// Keyed on the main executable so PS5 games keep HLE first even for PS4-built modules.
			const auto* main_program  = m_programs.empty() ? nullptr : m_programs.front();
			const bool  modules_first = main_program != nullptr && main_program->elf != nullptr &&
			                           !main_program->elf->IsNextGen();
			const auto find_exact = [&]() -> const SymbolRecord* {
				const SymbolRecord* found = nullptr;
				if (modules_first) {
					found = find_in_programs();
				}
				if (found == nullptr && m_symbols != nullptr) {
					found = m_symbols->Find(sr);
				}
				if (found == nullptr && !modules_first) {
					found = find_in_programs();
				}
				return found;
			};
			rec = find_exact();

			// An export and its import can disagree on the symbol type (an untyped export of a
			// game's own module, a typed import of an HLE function): any non-TLS type satisfies
			// another. `debug.capy.link_loose_exports 0` keeps the exact match only.
			// Adapted from AnyPS5 7e5700d2e3 (AnyPS5 contributors).
			static Common::DebugFlags::CachedValue loose_exports("debug.capy.link_loose_exports", 1);
			if (rec == nullptr && loose_exports.Get() != 0 &&
			    (type == SymbolType::Func || type == SymbolType::Object || type == SymbolType::NoType)) {
				for (const auto other: {SymbolType::Func, SymbolType::Object, SymbolType::NoType}) {
					if (other == type) {
						continue;
					}
					sr.type = other;
					rec     = find_exact();
					if (rec != nullptr) {
						LOGF("Link: %s (%s) bound to the %s export %s\n", name.c_str(),
						     std::string(magic_enum::enum_name(type)).c_str(),
						     std::string(magic_enum::enum_name(other)).c_str(), rec->name.c_str());
						break;
					}
				}
				sr.type = type;
			}

			if (rec == nullptr) {
				const auto import_library = SymbolDatabase::LibraryOfName(SymbolDatabase::GenerateName(sr));
				if (resolve_by_nid(sr.name, &import_library, out_info)) {
					LOGF("PS5 NID fallback: %s -> %s\n", sr.name.c_str(), out_info->name.c_str());
					return;
				}
			}

			if (rec != nullptr) {
				*out_info = *rec;
			} else {
				out_info->vaddr    = 0;
				out_info->name     = SymbolDatabase::GenerateName(sr);
				out_info->dbg_name = "";
#if defined(__ANDROID__)
				// `setprop debug.capy.link_trace 1`: why an import found no export (tag CapyPS5-Link).
				static Common::DebugFlags::CachedValue link_trace("debug.capy.link_trace", 0);
				if (link_trace.Get() != 0) {
					__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Link",
					                    "unresolved %s lib=%s v%d mod=%s %d.%d type=%d in %s", name.c_str(),
					                    sr.library.c_str(), sr.library_version, sr.module.c_str(),
					                    sr.module_version_major, sr.module_version_minor,
					                    static_cast<int>(type), Common::PathToString(program->file_name).c_str());
					for (auto* p: m_programs) {
						std::string exports;
						for (const auto& lib: p->dynamic_info->export_libs) {
							exports += " " + lib.name + ":v" + std::to_string(lib.version);
						}
						for (const auto& mod: p->dynamic_info->export_modules) {
							exports += " [" + mod.name + " " + std::to_string(mod.version_major) + "." +
							           std::to_string(mod.version_minor) + "]";
						}
						__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Link", "  loaded %s:%s",
						                    Common::PathToString(p->file_name).c_str(), exports.c_str());
					}
				}
#endif
			}
		} else {
			if (resolve_by_nid(ids.at(0), nullptr, out_info)) {
				LOGF("PS5 NID fallback: %s -> %s (missing lib/module metadata)\n",
				     ids.at(0).c_str(), out_info->name.c_str());
				return;
			}

			EXIT("l == nullptr || m == nullptr");
		}
	} else {
		if (m_symbols != nullptr) {
			if (const auto* rec = m_symbols->FindByName(name, type); rec != nullptr) {
				*out_info = *rec;
				return;
			}
			if (const auto* rec = m_symbols->FindByNid(name, type); rec != nullptr) {
				*out_info = *rec;
				return;
			}
		}
		out_info->vaddr    = 0;
		out_info->name     = name;
		out_info->dbg_name = "";
	}
}

uint64_t RuntimeLinker::ReadFromElf(Program* program, uint64_t vaddr) {
	EXIT_IF(program == nullptr);
	EXIT_IF(program->map_vaddr == 0 || program->base_size == 0);
	EXIT_IF(program->elf == nullptr);

	uint64_t ret = 0;

	const auto* ehdr = program->elf->GetEhdr();
	const auto* phdr = program->elf->GetPhdr();

	EXIT_IF(phdr == nullptr || ehdr == nullptr);

	for (Elf64_Half i = 0; i < ehdr->e_phnum; i++) {
		if (phdr[i].p_memsz != 0 && (phdr[i].p_type == PT_LOAD || phdr[i].p_type == PT_OS_RELRO)) {
			uint64_t segment_addr      = phdr[i].p_vaddr + program->base_vaddr;
			uint64_t segment_file_size = phdr[i].p_filesz;

			if (vaddr >= segment_addr && vaddr < segment_addr + segment_file_size) {
				program->elf->LoadSegment(reinterpret_cast<uint64_t>(&ret),
				                          phdr[i].p_offset + vaddr - segment_addr, sizeof(ret));
				break;
			}
		}
	}

	return ret;
}

Program* RuntimeLinker::FindProgramById(int32_t id) {
	Common::LockGuard lock(m_mutex);

	// Id 0 is reserved for main program
	if (id == 0 && !m_programs.empty()) {
		return m_programs.front();
	}

	for (auto* p: m_programs) {
		if (p->unique_id == id) {
			return p;
		}
	}

	return nullptr;
}

std::vector<int32_t> RuntimeLinker::GetProgramIds() {
	Common::LockGuard    lock(m_mutex);
	std::vector<int32_t> ids;
	ids.reserve(m_programs.size());
	for (const auto* p: m_programs) {
		ids.push_back(p->unique_id);
	}
	return ids;
}

Program* RuntimeLinker::FindProgramByFileName(const std::filesystem::path& elf_name) {
	Common::LockGuard lock(m_mutex);

	auto fixed_name = Common::FixFilenameSlash(Common::PathToGenericString(elf_name));
	for (auto* p: m_programs) {
		if (Common::EqualNoCase(Common::FixFilenameSlash(Common::PathToGenericString(p->file_name)),
		                        fixed_name)) {
			return p;
		}
	}

	return nullptr;
}

Program* RuntimeLinker::FindProgramByAddr(uint64_t vaddr) {
	Common::LockGuard lock(m_mutex);

	for (auto* p: m_programs) {
		const auto* ehdr = p->elf->GetEhdr();
		const auto* phdr = p->elf->GetPhdr();

		EXIT_IF(phdr == nullptr || ehdr == nullptr);

		for (Elf64_Half i = 0; i < ehdr->e_phnum; i++) {
			if (phdr[i].p_memsz != 0 &&
			    (phdr[i].p_type == PT_LOAD || phdr[i].p_type == PT_OS_RELRO)) {
				uint64_t segment_addr = phdr[i].p_vaddr + p->base_vaddr;
				uint64_t segment_size = GetAlignedSize(phdr + i);

				if (vaddr >= segment_addr && vaddr < segment_addr + segment_size) {
					return p;
				}
			}
		}
	}

	return nullptr;
}

void RuntimeLinker::StackTrace(uint64_t frame_ptr, uint64_t stack_ptr) {
	void* stack[20];
	int   depth = WalkGuestStack(frame_ptr, stack_ptr, stack, static_cast<int>(std::size(stack)));

	LOGF("Stack trace [thread = %d]:\n", Common::Thread::GetThreadIdUnique());

	for (int i = 0; i < depth; i++) {
		auto  vaddr = reinterpret_cast<uint64_t>(stack[i]);
		auto* p     = FindProgramByAddr(vaddr);
		LOGF("[%d] %016" PRIx64 ", off=%016" PRIx64 ", %s\n", i, vaddr,
		     (p == nullptr ? 0 : vaddr - p->base_vaddr),
		     (p == nullptr
		          ? "???"
		          : Common::FilenameWithoutDirectory(Common::PathToGenericString(p->file_name))
		                .c_str()));
	}
}

void RuntimeLinker::StopAllModules() {
	Common::LockGuard lock(m_mutex);

	for (auto* p: m_programs) {
		if (p->elf->IsShared() && p->dynamic_info->fini_vaddr != 0) {
			StopModule(p, 0, nullptr, nullptr);
		}
	}
}

int RuntimeLinker::StartModule(Program* program, size_t args, const void* argp,
                               module_func_t func) {
	EXIT_IF(program == nullptr);
	EXIT_IF(program->dynamic_info == nullptr);
	EXIT_IF(program->elf == nullptr);
	EXIT_IF(!program->elf->IsShared());

	EXIT_IF(std::find(m_programs.begin(), m_programs.end(), program) == m_programs.end());

	LOGF_COLOR(Log::Color::BrightYellow, "---\n--- Start module: %s\n---\n",
	           Common::PathToString(program->file_name).c_str());

#if !defined(__x86_64__) && !defined(_M_X64)
	return Cpu::CpuBackend::Instance()->RunModuleInit(
	    program->dynamic_info->init_vaddr + program->base_vaddr, args, argp, func);
#else
	return reinterpret_cast<module_ini_fini_func_t>(program->dynamic_info->init_vaddr +
	                                                program->base_vaddr)(args, argp, func);
#endif
}

int RuntimeLinker::StopModule(Program* program, size_t args, const void* argp, module_func_t func) {
	EXIT_IF(program == nullptr);
	EXIT_IF(program->dynamic_info == nullptr);
	EXIT_IF(program->elf == nullptr);
	EXIT_IF(!program->elf->IsShared());

	EXIT_IF(std::find(m_programs.begin(), m_programs.end(), program) == m_programs.end());

	LOGF_COLOR(Log::Color::BrightYellow, "---\n--- Stop module: %s\n---\n",
	           Common::PathToString(program->file_name).c_str());

#if !defined(__x86_64__) && !defined(_M_X64)
	int result = Cpu::CpuBackend::Instance()->RunModuleFini(
	    program->dynamic_info->fini_vaddr + program->base_vaddr, args, argp, func);
#else
	int result = reinterpret_cast<module_ini_fini_func_t>(program->dynamic_info->fini_vaddr +
	                                                      program->base_vaddr)(args, argp, func);
#endif

	Libs::LibKernel::PthreadDeleteStaticObjects(program);

	return result;
}

uint8_t* RuntimeLinker::TlsGetAddr(Program* program) {
	EXIT_IF(program == nullptr);

	Common::LockGuard lock(program->tls.mutex);

	auto& tls = program->tls.tlss[Common::Thread::GetThreadIdUnique()];

	if (tls.ptr == nullptr) {
		constexpr uint64_t TCB_SIZE  = 0x40;
		constexpr uint64_t TCB_ALIGN = 0x20;

		const auto tcb_offset =
		    program->tls.tcb_offset != 0 ? program->tls.tcb_offset : program->tls.image_size;
		const auto alloc_size = AlignUp(tcb_offset, TCB_ALIGN) + TCB_SIZE;
		tls.ptr        = reinterpret_cast<uint8_t*>(Libs::LibKernel::Memory::AllocateRuntimeMemory(
		    0, alloc_size, Common::VirtualMemory::Mode::ReadWrite, "thread_local_storage"));
		tls.free_func  = nullptr;
		tls.vm_alloc   = true;
		tls.alloc_size = alloc_size;

		EXIT_IF(tls.ptr == nullptr);

		std::memset(tls.ptr, 0, alloc_size);

		if (!program->tls.init_image.empty()) {
			std::memcpy(tls.ptr, program->tls.init_image.data(), program->tls.init_image.size());
		} else {
			std::memcpy(tls.ptr, reinterpret_cast<void*>(program->tls.image_vaddr),
			            program->tls.init_size);
		}

		auto* tcb = reinterpret_cast<uint64_t*>(tls.ptr + tcb_offset);
		tcb[0]    = reinterpret_cast<uint64_t>(tcb);
	}

	return tls.ptr;
}

void RuntimeLinker::DeleteTls(Program* program, int thread_id) {
	EXIT_IF(program == nullptr);

	if (thread_id == Common::Thread::GetThreadIdUnique() && g_tls_cached_main_program == program) {
		g_tls_cached_main_program = nullptr;
		g_tls_cached_main_tcb     = nullptr;
	}

	Common::LockGuard lock(program->tls.mutex);

	if (auto it = program->tls.tlss.find(thread_id); it != program->tls.tlss.end()) {
		FreeTlsBlock(&it->second);
		program->tls.tlss.erase(it);
	}
}

uint8_t* RuntimeLinker::GetCurrentTcb() {
	if (g_tls_main_program != nullptr) {
		return TlsMainGetAddr();
	}
	return nullptr;
}

static uint64_t CalcBaseSize(const Elf64_Ehdr* ehdr, const Elf64_Phdr* phdr) {
	uint64_t base_size = 0;
	for (Elf64_Half i = 0; i < ehdr->e_phnum; i++) {
		if (phdr[i].p_memsz != 0 && (phdr[i].p_type == PT_LOAD || phdr[i].p_type == PT_OS_RELRO)) {
			uint64_t last_addr = phdr[i].p_vaddr + GetAlignedSize(phdr + i);
			if (last_addr > base_size) {
				base_size = last_addr;
			}
		}
	}
	return base_size;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void RuntimeLinker::LoadProgramToMemory(Program* program) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(program == nullptr || program->base_vaddr != 0 || program->base_size != 0 ||
	        program->elf == nullptr);

	// static uint64_t desired_base_addr = DESIRED_BASE_ADDR;

	bool is_shared   = program->elf->IsShared();
	bool is_next_gen = program->elf->IsNextGen();
	// PS4 executables (backward compatibility) are not next-gen; early SDKs also fix their address.
	const bool is_fixed = program->elf->IsFixedAddress();

	const auto* ehdr = program->elf->GetEhdr();
	const auto* phdr = program->elf->GetPhdr();

	EXIT_IF(phdr == nullptr || ehdr == nullptr);

	program->base_size                 = CalcBaseSize(ehdr, phdr);
	constexpr uint64_t GUEST_PAGE_SIZE = 0x4000;
	EXIT_IF(program->base_size > UINT64_MAX - (GUEST_PAGE_SIZE - 1));
	program->base_size_aligned = AlignUp(program->base_size, GUEST_PAGE_SIZE);

	uint64_t tls_handler_size = is_shared ? 0 : Jit::SafeCall::GetSize();
	EXIT_IF(tls_handler_size > UINT64_MAX - program->base_size_aligned);
	program->mapped_size = program->base_size_aligned + tls_handler_size;
	const bool emulate_amd = Config::AmdCpuEnabled();
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	const bool protect_memory_faults = Config::RedZoneProtectionEnabled();
#else
	const bool protect_memory_faults = false;
#endif
	const bool patch_guest_instructions = protect_memory_faults || emulate_amd;
#if defined(__x86_64__) || defined(_M_X64)
	constexpr bool patch_fex_instructions = false;
#else
	constexpr bool patch_fex_instructions = true;
#endif

	constexpr uint64_t INSTRUCTION_TRAMPOLINE_SIZE = 8u * 1024u * 1024u;
	if (patch_guest_instructions) {
		EXIT_IF(INSTRUCTION_TRAMPOLINE_SIZE > UINT64_MAX - program->mapped_size);
		program->mapped_size += INSTRUCTION_TRAMPOLINE_SIZE;
	}

	if (is_fixed) {
		// Map from the first loaded segment; addresses in the headers are absolute.
		uint64_t first = UINT64_MAX;
		for (Elf64_Half i = 0; i < ehdr->e_phnum; i++) {
			if (phdr[i].p_memsz != 0 && (phdr[i].p_type == PT_LOAD || phdr[i].p_type == PT_OS_RELRO)) {
				first = std::min(first, phdr[i].p_vaddr & ~(GUEST_PAGE_SIZE - 1));
			}
		}
		EXIT_IF(first == UINT64_MAX || first >= program->base_size_aligned);
		program->mapped_size -= first;
		program->map_vaddr = Libs::LibKernel::Memory::AllocateProgramMemoryAt(
		    first, program->mapped_size, Common::VirtualMemory::Mode::ExecuteReadWrite,
		    Common::PathToString(program->file_name.filename()).c_str());
		EXIT_IF(program->map_vaddr != first);
		program->base_vaddr = 0;
	} else {
		program->base_vaddr = Libs::LibKernel::Memory::AllocateProgramMemory(
		    g_desired_base_addr, program->mapped_size, Common::VirtualMemory::Mode::ExecuteReadWrite,
		    Common::PathToString(program->file_name.filename()).c_str());
		EXIT_IF(program->base_vaddr == 0);
		program->map_vaddr = program->base_vaddr;
	}

	if (patch_guest_instructions) {
		const auto trampoline_addr           = program->base_vaddr + program->base_size_aligned;
		program->instruction_trampoline_size = INSTRUCTION_TRAMPOLINE_SIZE;
		RegisterGuestInstructionPatchModule(
		    reinterpret_cast<void*>(program->map_vaddr), program->base_size_aligned - (program->map_vaddr - program->base_vaddr),
		    reinterpret_cast<void*>(trampoline_addr), program->instruction_trampoline_size);
	}
	if (!is_shared) {
		program->tls.handler_vaddr =
		    program->base_vaddr + program->base_size_aligned + program->instruction_trampoline_size;
	}

	if (!is_fixed) {
		g_desired_base_addr += CODE_BASE_INCR * (1 + program->mapped_size / CODE_BASE_INCR);
	}

	EXIT_IF(program->base_size_aligned < program->base_size);
	LOGF("base_vaddr             = 0x%016" PRIx64 "\n"
	     "base_size              = 0x%016" PRIx64 "\n"
	     "base_size_aligned      = 0x%016" PRIx64 "\n"
	     "mapped_size            = 0x%016" PRIx64 "\n",
	     program->base_vaddr, program->base_size, program->base_size_aligned, program->mapped_size);
	if (!is_shared) {
		LOGF("tls_handler_size       = 0x%016" PRIx64 "\n", tls_handler_size);
	}

	if (!Common::HostException::InstallHandler(KytyExceptionHandler)) {
		EXIT("Failed to install the required vectored exception handler\n");
	}

	std::vector<std::pair<uint64_t, uint64_t>> executable_segments;
	uint64_t                                   eh_frame_header_addr = 0;
	uint64_t                                   eh_frame_header_size = 0;

	for (Elf64_Half i = 0; i < ehdr->e_phnum; i++) {
		if (phdr[i].p_memsz != 0 && (phdr[i].p_type == PT_LOAD || phdr[i].p_type == PT_OS_RELRO)) {
			uint64_t segment_addr        = phdr[i].p_vaddr + program->base_vaddr;
			uint64_t segment_file_size   = phdr[i].p_filesz;
			uint64_t segment_memory_size = GetAlignedSize(phdr + i);
			auto     mode                = GetMode(phdr[i].p_flags);

			LOGF("[%d] addr        = 0x%016" PRIx64 "\n"
			     "[%d] file_size   = %" PRIu64 "\n"
			     "[%d] memory_size = %" PRIu64 "\n"
			     "[%d] mode        = %s\n",
			     i, segment_addr, i, segment_file_size, i, segment_memory_size, i,
			     magic_enum::enum_name(mode));

			program->elf->LoadSegment(segment_addr, phdr[i].p_offset, segment_file_size);

			bool skip_protect = (phdr[i].p_type == PT_LOAD && is_next_gen &&
			                     mode == Common::VirtualMemory::Mode::NoAccess);

			if (Common::VirtualMemory::IsExecute(mode)) {
				PatchProgram(program, segment_addr, segment_memory_size);
				executable_segments.emplace_back(segment_addr, segment_file_size);
			}

			if (!skip_protect) {
				Libs::LibKernel::Memory::SetProgramMemoryProtection(segment_addr,
				                                                    segment_memory_size, mode);

				if (Common::VirtualMemory::IsExecute(mode)) {
					Common::VirtualMemory::FlushInstructionCache(segment_addr, segment_memory_size);
				}
			}
		}

		if (phdr[i].p_type == PT_TLS) {
			EXIT_IF(phdr[i].p_vaddr >= program->base_size);

			program->tls.image_vaddr = phdr[i].p_vaddr + program->base_vaddr;
			program->tls.init_size   = std::min(phdr[i].p_filesz, GetAlignedSize(phdr + i));
			program->tls.image_size  = GetAlignedSize(phdr + i);
			program->tls.tcb_offset  = program->tls.image_size;

			LOGF("tls addr = 0x%016" PRIx64 "\n"
			     "tls init   = %" PRIu64 "\n"
			     "tls size   = %" PRIu64 "\n"
			     "tls offset = %" PRIu64 "\n",
			     program->tls.image_vaddr, program->tls.init_size, program->tls.image_size,
			     program->tls.tcb_offset);
		}

		if (phdr[i].p_type == PT_OS_PROCPARAM) {
			EXIT_IF(program->proc_param_vaddr != 0);
			EXIT_IF(phdr[i].p_vaddr >= program->base_size);

			program->proc_param_vaddr = phdr[i].p_vaddr + program->base_vaddr;
		}

		if ((patch_guest_instructions || patch_fex_instructions) &&
		    phdr[i].p_type == PT_GNU_EH_FRAME) {
			eh_frame_header_addr = phdr[i].p_vaddr + program->base_vaddr;
			eh_frame_header_size = phdr[i].p_memsz;
		}
	}

	if (patch_guest_instructions) {
		std::vector<uintptr_t> function_starts;
		const bool             have_function_starts =
		    DecodeEhFrameFunctionStarts(eh_frame_header_addr, eh_frame_header_size,
		                                &function_starts) &&
		    !function_starts.empty();
		const auto module_name = Common::PathToString(program->file_name.filename());
		if (!have_function_starts) {
			Log::WriteToConsoleAndLog(
			    fmt::format("{}: {} not patched (function boundaries unavailable)\n",
			                emulate_amd ? "AMD CPU compatibility" : "Guest red-zone protection",
			                module_name));
		}
		GuestInstructionPatchResult totals {};
		for (const auto& [segment_addr, segment_size]: executable_segments) {
			const auto result = PatchGuestInstructions(segment_addr, segment_size, function_starts,
			                                           protect_memory_faults, emulate_amd);
			totals.reciprocal_sqrt += result.reciprocal_sqrt;
			totals.extrq += result.extrq;
			totals.insertq += result.insertq;
			totals.rdpid += result.rdpid;
			totals.clwb += result.clwb;
			if (protect_memory_faults) {
				LOGF("Windows guest red-zone patching: %s, functions=%" PRIu64 ", red_zone=%" PRIu64
				     ", memory=%" PRIu64 ", patched=%" PRIu64 ", short=%" PRIu64 ", stack=%" PRIu64
				     ", control=%" PRIu64 ", unrelocatable=%" PRIu64 "\n",
				     module_name.c_str(),
				     result.function_count, result.red_zone_function_count,
				     result.memory_instruction_count, result.patched_memory_instruction_count,
				     result.short_memory_instruction_count,
				     result.stack_dependent_memory_instruction_count,
				     result.control_flow_memory_instruction_count,
				     result.unrelocatable_memory_instruction_count);
			}
		}
		if (emulate_amd && have_function_starts) {
			InstructionPatchCounts combined {};
			std::string            details;
			for (const auto& [name, counts]: {std::pair {"VRSQRTPS", totals.reciprocal_sqrt},
			                                  {"EXTRQ", totals.extrq},
			                                  {"INSERTQ", totals.insertq},
			                                  {"RDPID", totals.rdpid},
			                                  {"CLWB", totals.clwb}}) {
				combined += counts;
				if (!details.empty()) details += "; ";
				details += fmt::format("{}: native={}, trapped={}, skipped={}", name, counts.native,
				                       counts.trapped, counts.Skipped());
			}
			const auto  found   = combined.found;
			const auto  skipped = combined.Skipped();
			const char* status  = found == 0         ? "no matching instructions"
			                      : skipped == found ? "not patched"
			                      : skipped != 0     ? "partially patched"
			                                         : "patched";
			Log::WriteToConsoleAndLog(
			    fmt::format("AMD CPU compatibility: {} {} ({})\n", module_name, status, details));
		}
	}

	if (patch_fex_instructions && eh_frame_header_size != 0) {
		std::vector<uintptr_t> function_starts;
		if (DecodeEhFrameFunctionStarts(eh_frame_header_addr, eh_frame_header_size,
		                                &function_starts)) {
			uint64_t patched = 0;
			for (const auto& [segment_addr, segment_size]: executable_segments) {
				const auto count =
				    PatchFexUnsupportedInstructions(segment_addr, segment_size, function_starts);
				if (count != 0) {
					Common::VirtualMemory::FlushInstructionCache(segment_addr, segment_size);
				}
				patched += count;
			}
			if (patched != 0) {
				Log::WriteToConsoleAndLog(
				    fmt::format("{}: {} MONITORX/MWAITX instructions turned into NOPs\n",
				                Common::PathToString(program->file_name.filename()), patched));
			}
		}
	}

	if (!is_shared) {
		SetupTlsHandler(program);
	}

	LOGF("entry = 0x%016" PRIx64 "\n", program->elf->GetEntry() + program->base_vaddr);
}

void RuntimeLinker::DeleteProgram(Program* p) {
	auto program = std::unique_ptr<Program>(p);
	if (g_tls_main_program == program.get()) {
		g_tls_main_program = nullptr;
	}
	if (g_tls_cached_main_program == program.get()) {
		g_tls_cached_main_program = nullptr;
		g_tls_cached_main_tcb     = nullptr;
	}
	for (auto& record: g_stubbed_imports) {
		if (record.patch_vaddr >= program->base_vaddr &&
		    record.patch_vaddr < program->base_vaddr + program->mapped_size) {
			record.patch_vaddr = 0;
		}
	}

	if (program->map_vaddr != 0 || program->mapped_size != 0) {
		EXIT_IF(program->map_vaddr == 0 || program->mapped_size == 0);
		if (program->instruction_trampoline_size != 0) {
			UnregisterGuestInstructionPatchModule(reinterpret_cast<void*>(program->map_vaddr));
		}
		EXIT_IF(
		    !Libs::LibKernel::Memory::FreeGuestMemory(program->map_vaddr, program->mapped_size));
	}
}

void RuntimeLinker::ParseProgramDynamicInfo(Program* program) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(program == nullptr);
	EXIT_IF(program->elf == nullptr);
	EXIT_IF(program->dynamic_info != nullptr);

	program->dynamic_info = std::make_unique<DynamicInfo>();

	auto* elf = program->elf.get();

	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_HASH) && elf->HasDynValue(DT_HASH));
	GetDynDataOs(elf, &program->dynamic_info->hash_table, DT_OS_HASH);
	GetDynData(elf, program->base_vaddr, &program->dynamic_info->hash_table, DT_HASH);
	GetDynValue(elf, &program->dynamic_info->hash_table_size, DT_OS_HASHSZ);

	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_STRTAB) && elf->HasDynValue(DT_STRTAB));
	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_STRSZ) && elf->HasDynValue(DT_STRSZ));
	GetDynDataOs(elf, &program->dynamic_info->str_table, DT_OS_STRTAB);
	GetDynData(elf, program->base_vaddr, &program->dynamic_info->str_table, DT_STRTAB);
	GetDynValue(elf, &program->dynamic_info->str_table_size, DT_OS_STRSZ);
	GetDynValue(elf, &program->dynamic_info->str_table_size, DT_STRSZ);

	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_SYMTAB) && elf->HasDynValue(DT_SYMTAB));
	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_SYMENT) && elf->HasDynValue(DT_SYMENT));
	GetDynDataOs(elf, &program->dynamic_info->symbol_table, DT_OS_SYMTAB);
	GetDynData(elf, program->base_vaddr, &program->dynamic_info->symbol_table, DT_SYMTAB);
	GetDynValue(elf, &program->dynamic_info->symbol_table_total_size, DT_OS_SYMTABSZ);
	GetDynValue(elf, &program->dynamic_info->symbol_table_entry_size, DT_OS_SYMENT);
	GetDynValue(elf, &program->dynamic_info->symbol_table_entry_size, DT_SYMENT);

	GetDynPtr(elf, &program->dynamic_info->init_vaddr, DT_INIT);
	GetDynPtr(elf, &program->dynamic_info->fini_vaddr, DT_FINI);
	{
		std::vector<uint64_t> init_values;
		GetDynValues(elf, &init_values, DT_INIT);
		program->dynamic_info->has_init = !init_values.empty();
	}
	GetDynPtr(elf, &program->dynamic_info->init_array_vaddr, DT_INIT_ARRAY);
	GetDynPtr(elf, &program->dynamic_info->fini_array_vaddr, DT_FINI_ARRAY);
	GetDynPtr(elf, &program->dynamic_info->preinit_array_vaddr, DT_PREINIT_ARRAY);
	GetDynValue(elf, &program->dynamic_info->init_array_size, DT_INIT_ARRAYSZ);
	GetDynValue(elf, &program->dynamic_info->fini_array_size, DT_FINI_ARRAYSZ);
	GetDynValue(elf, &program->dynamic_info->preinit_array_size, DT_PREINIT_ARRAYSZ);

	Elf64_Sxword jmprel_type = 0;
	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_PLTREL) && elf->HasDynValue(DT_PLTREL));
	GetDynValue(elf, &jmprel_type, DT_OS_PLTREL);
	GetDynValue(elf, &jmprel_type, DT_PLTREL);

	EXIT_NOT_IMPLEMENTED(jmprel_type != DT_RELA);
	if (jmprel_type == DT_RELA) {
		EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_JMPREL) && elf->HasDynValue(DT_JMPREL));
		EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_PLTRELSZ) && elf->HasDynValue(DT_PLTRELSZ));
		GetDynDataOs(elf, &program->dynamic_info->jmprela_table, DT_OS_JMPREL);
		GetDynData(elf, program->base_vaddr, &program->dynamic_info->jmprela_table, DT_JMPREL);
		GetDynValue(elf, &program->dynamic_info->jmprela_table_size, DT_OS_PLTRELSZ);
		GetDynValue(elf, &program->dynamic_info->jmprela_table_size, DT_PLTRELSZ);
	}

	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_RELA) && elf->HasDynValue(DT_RELA));
	GetDynDataOs(elf, &program->dynamic_info->rela_table, DT_OS_RELA);
	GetDynData(elf, program->base_vaddr, &program->dynamic_info->rela_table, DT_RELA);
	GetDynValue(elf, &program->dynamic_info->rela_table_total_size, DT_OS_RELASZ);
	GetDynValue(elf, &program->dynamic_info->rela_table_total_size, DT_RELASZ);
	GetDynValue(elf, &program->dynamic_info->rela_table_entry_size, DT_OS_RELAENT);
	GetDynValue(elf, &program->dynamic_info->rela_table_entry_size, DT_RELAENT);
	EXIT_NOT_IMPLEMENTED(program->dynamic_info->rela_table_total_size % sizeof(Elf64_Rela) != 0 ||
	                     program->dynamic_info->jmprela_table_size % sizeof(Elf64_Rela) != 0);
	const auto rela_count = program->dynamic_info->rela_table_total_size / sizeof(Elf64_Rela);
	const auto jmprela_count = program->dynamic_info->jmprela_table_size / sizeof(Elf64_Rela);
	program->rela_bits.resize((rela_count + jmprela_count + 7u) / 8u);

	GetDynValue(elf, &program->dynamic_info->relative_count, DT_RELACOUNT);

	GetDynValue(elf, &program->dynamic_info->debug, DT_DEBUG);
	GetDynValue(elf, &program->dynamic_info->flags, DT_FLAGS);
	GetDynValue(elf, &program->dynamic_info->textrel, DT_TEXTREL);

	EXIT_NOT_IMPLEMENTED(program->dynamic_info->debug != 0);
	EXIT_NOT_IMPLEMENTED(program->dynamic_info->textrel != 0);

	uint64_t so_name = 0;
	GetDynValue(elf, &so_name, DT_SONAME);
	program->dynamic_info->so_name = program->dynamic_info->str_table + so_name;

	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_NEEDED_MODULE) &&
	                     elf->HasDynValue(DT_OS_NEEDED_MODULE_1));
	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_MODULE_INFO) &&
	                     elf->HasDynValue(DT_OS_MODULE_INFO_1));
	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_IMPORT_LIB) &&
	                     elf->HasDynValue(DT_OS_IMPORT_LIB_1));
	EXIT_NOT_IMPLEMENTED(elf->HasDynValue(DT_OS_EXPORT_LIB) &&
	                     elf->HasDynValue(DT_OS_EXPORT_LIB_1));
	GetDynModules(elf, &program->dynamic_info->import_modules, program->dynamic_info->str_table,
	              DT_OS_NEEDED_MODULE);
	GetDynModules(elf, &program->dynamic_info->import_modules, program->dynamic_info->str_table,
	              DT_OS_NEEDED_MODULE_1);
	GetDynModules(elf, &program->dynamic_info->export_modules, program->dynamic_info->str_table,
	              DT_OS_MODULE_INFO);
	GetDynModules(elf, &program->dynamic_info->export_modules, program->dynamic_info->str_table,
	              DT_OS_MODULE_INFO_1);
	GetDynLibs(elf, &program->dynamic_info->import_libs, program->dynamic_info->str_table,
	           DT_OS_IMPORT_LIB);
	GetDynLibs(elf, &program->dynamic_info->import_libs, program->dynamic_info->str_table,
	           DT_OS_IMPORT_LIB_1);
	GetDynLibs(elf, &program->dynamic_info->export_libs, program->dynamic_info->str_table,
	           DT_OS_EXPORT_LIB);
	GetDynLibs(elf, &program->dynamic_info->export_libs, program->dynamic_info->str_table,
	           DT_OS_EXPORT_LIB_1);
}

void RuntimeLinker::Relocate(Program* program) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(program == nullptr);

	if (g_invalid_memory == 0) {
		g_invalid_memory = Libs::LibKernel::Memory::AllocateRuntimeMemory(
		    INVALID_MEMORY, 4096, Common::VirtualMemory::Mode::NoAccess, "invalid_memory", true);
		EXIT_NOT_IMPLEMENTED(g_invalid_memory == 0);
	}

	LOGF_COLOR(Log::Color::White, "--- Relocate program: %s ---\n",
	           Common::PathToString(program->file_name).c_str());

	EXIT_NOT_IMPLEMENTED(program->dynamic_info->symbol_table_entry_size != sizeof(Elf64_Sym));
	EXIT_NOT_IMPLEMENTED(program->dynamic_info->rela_table_entry_size != sizeof(Elf64_Rela));
	EXIT_NOT_IMPLEMENTED(program->dynamic_info->jmprela_table == nullptr);
	EXIT_NOT_IMPLEMENTED(program->dynamic_info->rela_table == nullptr);
	EXIT_NOT_IMPLEMENTED(program->dynamic_info->symbol_table == nullptr);

	const auto rela_count = static_cast<uint32_t>(
	    program->dynamic_info->rela_table_total_size / sizeof(Elf64_Rela));

	ForEachRelocation(program, [&](Elf64_Rela* r, uint32_t index, bool jmprela) {
		const auto bit_index = (jmprela ? rela_count : 0) + index;
		if ((program->rela_bits[bit_index >> 3u] & (1u << (bit_index & 7u))) == 0 &&
		    RelocateRecord(index, r, program, jmprela)) {
			program->rela_bits[bit_index >> 3u] |= 1u << (bit_index & 7u);
		}
	});

	if (program->tls.image_vaddr != 0 && program->tls.init_size != 0 &&
	    program->tls.init_image.empty()) {
		const auto* src = reinterpret_cast<const uint8_t*>(program->tls.image_vaddr);
		program->tls.init_image.assign(src, src + program->tls.init_size);
	}
}

const ModuleId* RuntimeLinker::FindModule(const Program& program, const std::string& id) {
	const auto& import_modules = program.dynamic_info->import_modules;

	if (auto it = std::find_if(import_modules.begin(), import_modules.end(),
	                           [&id](const auto& module) { return module.id == id; });
	    it != import_modules.end()) {
		return &(*it);
	}

	const auto& export_modules = program.dynamic_info->export_modules;

	if (auto it = std::find_if(export_modules.begin(), export_modules.end(),
	                           [&id](const auto& module) { return module.id == id; });
	    it != export_modules.end()) {
		return &(*it);
	}

	return nullptr;
}

const LibraryId* RuntimeLinker::FindLibrary(const Program& program, const std::string& id) {
	const auto& import_libs = program.dynamic_info->import_libs;

	if (auto it = std::find_if(import_libs.begin(), import_libs.end(),
	                           [&id](const auto& lib) { return lib.id == id; });
	    it != import_libs.end()) {
		return &(*it);
	}

	const auto& export_libs = program.dynamic_info->export_libs;

	if (auto it = std::find_if(export_libs.begin(), export_libs.end(),
	                           [&id](const auto& lib) { return lib.id == id; });
	    it != export_libs.end()) {
		return &(*it);
	}

	return nullptr;
}

// A symbol the module defines. Code linked at offset 0 (PS4 libc.prx, game-own modules) has an
// export at st_value 0, which the value alone took for an import; the section index tells them
// apart. `debug.capy.link_loose_exports 0` goes back to the value test.
// Adapted from AnyPS5 dbfb4d1190 (AnyPS5 contributors).
static bool IsDefinedSymbol(const Elf64_Sym& sym) {
	static Common::DebugFlags::CachedValue loose_exports("debug.capy.link_loose_exports", 1);
	if (sym.st_value != 0) {
		return true;
	}
	return loose_exports.Get() != 0 && sym.st_shndx != SHN_UNDEF;
}

void RuntimeLinker::CreateSymbolDatabase(Program* program) {
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(program == nullptr);
	EXIT_IF(program->export_symbols != nullptr);
	EXIT_IF(program->import_symbols != nullptr);

	program->export_symbols     = std::make_unique<SymbolDatabase>();
	program->import_symbols     = std::make_unique<SymbolDatabase>();
	program->tls_export_symbols = std::make_unique<SymbolDatabase>();

	auto syms = [](Program* program, SymbolDatabase* symbols, bool is_export) {
		if (program->dynamic_info->symbol_table == nullptr ||
		    program->dynamic_info->str_table == nullptr) {
			return;
		}

		for (auto* sym = program->dynamic_info->symbol_table;
		     reinterpret_cast<uint8_t*>(sym) <
		     reinterpret_cast<uint8_t*>(program->dynamic_info->symbol_table) +
		         program->dynamic_info->symbol_table_total_size;
		     sym++) {
			std::string id   = std::string(program->dynamic_info->str_table + sym->st_name);
			auto        bind = sym->GetBind();
			auto        type = sym->GetType();
			auto        ids  = Common::Split(id, '#');

			if (ids.size() == 3) {
				const auto* l = FindLibrary(*program, ids.at(1));
				const auto* m = FindModule(*program, ids.at(2));

				// TLS exports, with their offset in the module's TLS block (which may be 0).
				if (is_export && l != nullptr && m != nullptr && type == STT_TLS &&
				    (bind == STB_GLOBAL || bind == STB_WEAK) && sym->st_shndx != SHN_UNDEF &&
				    TlsImportRelocsEnabled()) {
					SymbolResolve sr {};
					sr.name                 = ids.at(0);
					sr.library              = l->name;
					sr.library_version      = l->version;
					sr.module               = m->name;
					sr.module_version_major = m->version_major;
					sr.module_version_minor = m->version_minor;
					sr.type                 = SymbolType::Tls;
					program->tls_export_symbols->Add(sr, sym->st_value);
				}
				if (l != nullptr && m != nullptr && (bind == STB_GLOBAL || bind == STB_WEAK) &&
				    (type == STT_FUNC || type == STT_OBJECT || type == STT_NOTYPE) &&
				    is_export == IsDefinedSymbol(*sym)) {
					SymbolResolve sr {};
					sr.name                 = ids.at(0);
					sr.library              = l->name;
					sr.library_version      = l->version;
					sr.module               = m->name;
					sr.module_version_major = m->version_major;
					sr.module_version_minor = m->version_minor;
					switch (type) {
						case STT_NOTYPE: sr.type = SymbolType::NoType; break;
						case STT_FUNC: sr.type = SymbolType::Func; break;
						case STT_OBJECT: sr.type = SymbolType::Object; break;
						default: sr.type = SymbolType::Unknown; break;
					}
					symbols->Add(sr, (is_export ? sym->st_value + program->base_vaddr : 0));
				}
			}
		}
	};

	syms(program, program->export_symbols.get(), true);
	syms(program, program->import_symbols.get(), false);
}

void RuntimeLinker::SetupTlsHandler(Program* program) {
	EXIT_IF(program == nullptr);
	EXIT_IF(g_tls_main_program != nullptr);
	EXIT_IF(program->elf == nullptr);
	EXIT_IF(program->elf->IsShared());
	EXIT_IF(program->tls.handler_vaddr == 0);

	g_tls_main_program = program;

	auto* code = new (reinterpret_cast<void*>(program->tls.handler_vaddr)) Jit::SafeCall;

#if !defined(__x86_64__) && !defined(_M_X64)
	// The stub is guest x86 code: on ARM64 it must call an HLE trampoline, not the host function
	// (Unity games jumped into TlsMainGetAddr's ARM bytes and faulted).
	// Every guest thread runs with its main TCB as FS base (ExecuteGuestCode installs
	// GetCurrentTcb), so the handler reads it in guest code: UE titles call it millions of times a
	// second. An FS base of 0 falls back to the trap. From tarek369/KytyPS5-Android def7519d.
	const uint64_t slow = Cpu::GetOrCreateHleTrampoline(reinterpret_cast<uint64_t>(TlsMainGetAddr), "TlsMainGetAddr");
	static Common::DebugFlags::CachedValue guest_native("debug.capy.guest_native", 1);
	uint64_t                               target = slow;
	if (guest_native.Get() != 0) {
		std::vector<uint8_t> fast = {
		    0xF3, 0x48, 0x0F, 0xAE, 0xC0,       // rdfsbase rax
		    0x48, 0x85, 0xC0,                   // test rax, rax
		    0x74, 0x01,                         // jz slow
		    0xC3,                               // ret
		    0xFF, 0x25, 0x00, 0x00, 0x00, 0x00, // slow: jmp [rip] -> trap
		};
		for (int i = 0; i < 8; i++) {
			fast.push_back(static_cast<uint8_t>(slow >> (8 * i)));
		}
		target = Cpu::AllocateGuestCode(fast);
	}
	code->SetFunc(reinterpret_cast<Jit::SafeCall::func_t>(target));
#else
	code->SetFunc(TlsMainGetAddr);
#endif

	for (uint8_t reg = 1; reg < 8; reg++) {
		if (reg == 4) {
			continue;
		}

		auto* stub = new (reinterpret_cast<void*>(program->tls.handler_vaddr +
		                                          Jit::TlsRegStub::GetOffset(reg))) Jit::TlsRegStub;
		stub->SetFunc(program->tls.handler_vaddr);
		stub->SetOutputReg(reg);
	}

	EXIT_IF(!Libs::LibKernel::Memory::ProtectGuestMemory(program->tls.handler_vaddr,
	                                                     Jit::SafeCall::GetSize(),
	                                                     Common::VirtualMemory::Mode::Execute));
	Common::VirtualMemory::FlushInstructionCache(program->tls.handler_vaddr,
	                                             Jit::SafeCall::GetSize());
}

void RuntimeLinker::DeleteTlss(int thread_id) {
	Common::LockGuard lock(m_mutex);

	for (auto* p: m_programs) {
		DeleteTls(p, thread_id);
	}
}

void RuntimeLinker::SetApplicationHeapApi(void* const api[10]) {
	Common::LockGuard lock(m_mutex);

	if (api == nullptr || api[0] == nullptr || api[1] == nullptr) {
		m_application_heap_malloc         = nullptr;
		m_application_heap_free           = nullptr;
		m_application_heap_posix_memalign = nullptr;
		return;
	}

	m_application_heap_malloc = reinterpret_cast<application_heap_malloc_func_t>(api[0]);
	m_application_heap_free   = reinterpret_cast<application_heap_free_func_t>(api[1]);
	m_application_heap_posix_memalign =
	    reinterpret_cast<application_heap_posix_memalign_func_t>(api[6]);
}

// The application heap API is guest x86 code: under the JIT it must run through the CPU
// backend (Rogue Prince of Persia hit SIGILL calling its posix_memalign natively).
static bool GuestCallsNeedJit() {
	return Cpu::CpuBackend::Instance()->GetType() != Cpu::BackendType::Native;
}

void* RuntimeLinker::ApplicationHeapMemalign(uint64_t alignment, uint64_t size) {
	Common::LockGuard lock(m_mutex);

	if (m_application_heap_posix_memalign != nullptr) {
		void* ptr = nullptr;
		int   result = 0;
		if (GuestCallsNeedJit()) {
			result = static_cast<int>(Cpu::CpuBackend::Instance()->CallGuestCallback(
			    reinterpret_cast<uint64_t>(m_application_heap_posix_memalign),
			    reinterpret_cast<uint64_t>(&ptr), alignment, size));
		} else {
			result = m_application_heap_posix_memalign(&ptr, alignment, size);
		}
		return result == 0 ? ptr : nullptr;
	}

	return nullptr;
}

void* RuntimeLinker::ApplicationHeapMalloc(uint64_t size) {
	Common::LockGuard lock(m_mutex);

	if (m_application_heap_malloc == nullptr) {
		return nullptr;
	}
	if (GuestCallsNeedJit()) {
		return reinterpret_cast<void*>(Cpu::CpuBackend::Instance()->CallGuestCallback(
		    reinterpret_cast<uint64_t>(m_application_heap_malloc), size));
	}
	return m_application_heap_malloc(size);
}

std::string DescribeGuestCallers(uint64_t rbp, uint64_t rsp) {
	auto*       linker   = Common::Singleton<RuntimeLinker>::Instance();
	const auto  describe = [linker](uint64_t address) {
		const auto* program = address > 0x100000 ? linker->FindProgramByAddr(address) : nullptr;
		return program == nullptr ? std::string()
		                          : program->file_name.filename().string() +
		                                fmt::format("+0x{:x}", address - program->base_vaddr);
	};
	std::string text = "frames:";
	void*       frames[24];
	const int   depth = WalkGuestStack(rbp, rsp, frames, 24);
	for (int i = 0; i < depth; i++) {
		text += " " + describe(reinterpret_cast<uint64_t>(frames[i]));
	}
	text += " | stack:";
	int found = 0;
	for (uint64_t offset = 0; offset < 2048 * sizeof(uint64_t) && found < 24; offset += sizeof(uint64_t)) {
		if (!IsReadableRange(rsp + offset, sizeof(uint64_t))) {
			break;
		}
		const auto entry = describe(*reinterpret_cast<const uint64_t*>(rsp + offset));
		if (!entry.empty()) {
			text += " " + entry;
			found++;
		}
	}
	return text;
}

} // namespace Loader
