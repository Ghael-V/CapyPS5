// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "emulator.h"

#include "common/abi.h"
#include "common/debugFlags.h"
#include "common/assert.h"
#include "cpu/cpuBackend.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/singleton.h"
#include "common/stringUtils.h"
#include "common/subsystems.h"
#include "common/systemInfo.h"
#include "common/threads.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/presentation/window.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "kytyGitVersion.h"
#include "libs/agc.h"
#include "libs/audio.h"
#include "libs/controller.h"
#include "libs/libs.h"
#include "libs/network.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"
#include "loader/timer.h"

#include <cstdlib>
#include <filesystem>

#if defined(__ANDROID__) || defined(ANDROID) || defined(KYTY_PLATFORM_ANDROID)
#include "android/capyps5_jni.h"

__attribute__((weak)) const std::string& AndroidGetFilesDir() {
	static const std::string fallback = "/sdcard/CapyPS5";
	return fallback;
}
#endif
#include <thread>

namespace Emulator {

static void PrintSystemInfo() {
	const Common::SystemInfo info = Common::GetSystemInfo();

#if defined(__APPLE__)
	static constexpr auto platform_name = "macOS";
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static constexpr auto platform_name = "Windows";
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	static constexpr auto platform_name = "Linux";
#else
	static constexpr auto platform_name = "Unknown";
#endif

	LOGF("Build\n"
	     "  version: %s\n\n"
	     "Host\n"
	     "  os:      %s\n"
	     "  cpu:     %s\n"
	     "  threads: %u\n\n",
	     KYTY_BUILD_LABEL, platform_name, info.ProcessorName.c_str(),
	     std::thread::hardware_concurrency());
}

static void KytyClose() {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	rt->Clear();

	LOGF("done!\n");

	Common::Subsystems::EmergencyShutdownActive();
}

static void MountOrCreateDir(const std::filesystem::path& dir, const std::string& point) {
	if (!Common::File::IsDirectoryExisting(dir)) {
		Common::File::CreateDirectories(dir);
	}

	EXIT_NOT_IMPLEMENTED(!Common::File::IsDirectoryExisting(dir));

	Libs::LibKernel::FileSystem::Mount(dir, point);
	auto dir_text = Common::PathToString(dir);
	LOGF("Mounted %s -> %s\n", point.c_str(), dir_text.c_str());
}

static void MountSandboxDirs() {
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) {
		title_id = "UNKNOWN";
	}

#if defined(__ANDROID__) || defined(ANDROID) || defined(KYTY_PLATFORM_ANDROID)
	auto base = std::filesystem::path(AndroidGetFilesDir());
	MountOrCreateDir(base / "_DownloadData" / title_id, "/download0");
	MountOrCreateDir(base / "_TempData" / title_id, "/temp0");
	MountOrCreateDir(base / "_TempData" / title_id, "/temp");
#else
	MountOrCreateDir("_DownloadData/" + title_id, "/download0");
	MountOrCreateDir("_TempData/" + title_id, "/temp0");
	MountOrCreateDir("_TempData/" + title_id, "/temp");
#endif
}

static bool ClearDirectoryContents(const std::filesystem::path& dir) {
	bool ok = true;

	for (const auto& entry: Common::File::GetDirEntries(dir)) {
		if (entry.name == "." || entry.name == "..") {
			continue;
		}

		auto path = dir / entry.name;

		if (entry.is_file) {
			Common::File::RemoveReadonly(path);
			ok = Common::File::DeleteFile(path) && ok;
		} else {
			ok = ClearDirectoryContents(path) && ok;
			ok = Common::File::DeleteDirectory(path) && ok;
		}
	}

	return ok;
}

static void ClearDebugTextureFolder() {
#if !defined(__ANDROID__) && !defined(ANDROID) && !defined(KYTY_PLATFORM_ANDROID)
	const std::string debug_texture_folder = "_Textures";

	if (!Common::File::IsDirectoryExisting(debug_texture_folder)) {
		Common::File::CreateDirectories(debug_texture_folder);
		return;
	}

	if (!ClearDirectoryContents(debug_texture_folder)) {
		LOGF_COLOR(Log::Color::BrightYellow, "TextureDump: failed to completely clear %s\n",
		           debug_texture_folder.c_str());
	}
#endif
}

static void Init(const Config::ConfigOptions& cfg, const std::filesystem::path& param_json,
                 Common::Subsystems& subsystems) {
#if !defined(__ANDROID__) && !defined(ANDROID) && !defined(KYTY_PLATFORM_ANDROID)
	EXIT_IF(!Common::Thread::IsMainThread());
#endif

	subsystems.Initialize<Config::Lifecycle>();
	Config::Load(cfg);
	subsystems.Initialize<Log::Lifecycle>();

	if (Common::File::IsFileExisting(param_json)) {
		Loader::SystemContentLoadParamSfo(param_json);
		if (const auto flexible_memory_size = Loader::SystemContentGetFlexibleMemorySize();
		    flexible_memory_size != 0) {
			Libs::LibKernel::Memory::SetFlexibleMemorySize(flexible_memory_size);
		}
		// A PS4 game's direct memory is sized from its process parameters once it is loaded
		// (RuntimeLinker::Execute).
	}
	if (cfg.splash_enabled) {
		Libs::Graphics::InitializeSplashScreen(param_json.parent_path());
	}

	// Initialization order is explicit; destruction is automatic and reversed.
	subsystems.Initialize<Loader::Timer::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::PthreadLifecycle>();
	subsystems.Initialize<Profiler::Lifecycle>();
	subsystems.Initialize<Libs::Network::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::Memory::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::FileSystem::Lifecycle>();
	subsystems.Initialize<Libs::Controller::Lifecycle>();
	subsystems.Initialize<Libs::Audio::Lifecycle>();
	subsystems.Initialize<Libs::Graphics::Lifecycle>();
}

static void LoadElf(const std::filesystem::path& elf, bool dbg_print_reloc = false,
                    const std::filesystem::path& save_name = {}) {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	auto real_elf = Libs::LibKernel::FileSystem::GetRealFilename(Common::PathToGenericString(elf));
	if (real_elf.empty() && std::filesystem::exists(elf)) {
		real_elf = elf;
	}

	auto* program = rt->LoadProgram(real_elf);
	if (rt->MainProgramIsPs4()) {
		Libs::Graphics::ShaderRecompiler::Decoder::SetGuestIsa(
		    Libs::Graphics::ShaderRecompiler::Decoder::GuestIsa::Gfx7);
		// The PS4 graphics driver takes none of the game's direct memory.
		Libs::Graphics::ReleaseGen5DriverMemory();
		// PS4 user space reaches 0xfbffffffff: windows the host cannot back get emulator blocks
		// (no guest code has been translated yet).
		(void)Libs::LibKernel::Memory::EnableGuestRemap();
	} else {
		// PS5 games get the same remap: with the plain 39-bit mask a fixed map above the host
		// limit (0xfa00000000) can only live at one host address (0x7a00000000), which Android's
		// own allocator sometimes holds, and the game then fails at start depending on the boot.
		// No cost showed in frame rates. `debug.capy.guest_remap 0` goes back to the mask.
		static Common::DebugFlags::CachedValue guest_remap("debug.capy.guest_remap", 1);
		if (guest_remap.Get() != 0) {
			(void)Libs::LibKernel::Memory::EnableGuestRemap();
		}
	}

	if (dbg_print_reloc) {
		program->dbg_print_reloc = true;
	}

	if (!save_name.empty()) {
		auto real_save = Libs::LibKernel::FileSystem::GetRealFilename(
		    Common::PathToGenericString(save_name));
		if (real_save.empty() && std::filesystem::exists(save_name)) {
			real_save = save_name;
		}
		rt->SaveProgram(program, real_save);
	}
}

static void Execute(const std::filesystem::path& game_patch) {
	auto           patch_path = game_patch;
	Common::Thread guest_thread(
	    [](void* param) {
		    auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();
		    rt->Execute(*static_cast<const std::filesystem::path*>(param));
	    },
	    &patch_path);
	Libs::Graphics::WindowRun();
#if !defined(__ANDROID__) && !defined(ANDROID) && !defined(KYTY_PLATFORM_ANDROID)
	std::quick_exit(0);
#endif
}

void Run(const RunOptions& options) {
	if (options.app0_dir.empty()) {
		EXIT("app0 directory is required\n");
	}

	if (options.elf.empty()) {
		EXIT("ELF is required\n");
	}

	// PS5 games carry param.json; PS4 games carry the binary param.sfo.
	auto param_json = options.app0_dir / "sce_sys" / "param.json";
	if (!Common::File::IsFileExisting(param_json) &&
	    Common::File::IsFileExisting(options.app0_dir / "sce_sys" / "param.sfo")) {
		param_json = options.app0_dir / "sce_sys" / "param.sfo";
	}
	Common::Subsystems subsystems(true);
	Init(options.config, param_json, subsystems);

	Cpu::CpuBackend::Instance()->Initialize(0, 0x0000800000000000ULL);

	ClearDebugTextureFolder();

	PrintSystemInfo();
	std::string title_id;
	if (Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) && !title_id.empty()) {
		Log::WriteToConsoleAndLog(fmt::format("Title ID: {}\n", title_id));
	}

#if !defined(__ANDROID__) && !defined(ANDROID) && !defined(KYTY_PLATFORM_ANDROID)
	int ok = atexit(KytyClose);
	EXIT_NOT_IMPLEMENTED(ok != 0);

	// Guest threads are still running, so skip KytyClose() and only flush emergency state.
	ok = at_quick_exit(Common::Subsystems::EmergencyShutdownActive);
	EXIT_NOT_IMPLEMENTED(ok != 0);
#endif

	// The game package is read-only, as on the console; /hostapp mounts the same folder writable.
	Libs::LibKernel::FileSystem::Mount(options.app0_dir, "/app0", true);
	Libs::LibKernel::FileSystem::Mount(options.app0_dir, "/hostapp");

	MountSandboxDirs();

	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();
	Libs::InitAll(rt->Symbols());

	LoadElf(options.elf);

	Execute(options.game_patch);
}

} // namespace Emulator
