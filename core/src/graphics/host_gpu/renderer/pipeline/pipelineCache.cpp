// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#if defined(__ANDROID__)
#include <android/log.h>
#endif
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/assert.h"
#include "common/debugFlags.h"
#include "graphics/shader/recompiler/HostFeatures.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "kytyGitVersion.h"
#if defined(__ANDROID__)
#include "android/capyps5_jni.h"
#endif
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <deque>
#include <shared_mutex>
#include <unordered_set>
#include <atomic>
#if defined(__ANDROID__) || defined(__linux__)
#include <pthread.h>
#endif
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <optional>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <string_view>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

// Shaders linked by the multi-call linker (debug.capy.function_table_calls) produce very deep IR
// value graphs; translate, plan and compile them on a large stack.
constexpr size_t LinkedShaderStackBytes = size_t {256} << 20u;

// Whether a call source is translated, planned and compiled on the large stack. CapyPS5: only
// sources linked with debug.capy.function_table_calls; the single-call linker keeps its thread.
bool UsesLinkedShaderStack(const ShaderRecompiler::ShaderSource* source) {
	return source != nullptr && source->function_table_calls && !source->calls.empty();
}

// Plan extraction clones the descriptor and SRT value graphs recursively, so it runs on the
// same large stack as linked-shader translation. A call source's plan also carries the
// function-table ranges its link was resolved from.
ShaderRecompiler::IR::ResourcePlan ExtractCallerPlan(const ShaderRecompiler::TranslateResult&  translated,
                                                     const ShaderRecompiler::ShaderSource* call_source) {
	ShaderRecompiler::IR::ResourcePlan plan;
	if (UsesLinkedShaderStack(call_source)) {
		struct Job {
			const ShaderRecompiler::TranslateResult* translated;
			ShaderRecompiler::IR::ResourcePlan*      plan;
		} job {&translated, &plan};
		Common::RunWithStack(LinkedShaderStackBytes, [](void* arg) {
			auto& job  = *static_cast<Job*>(arg);
			*job.plan = ShaderRecompiler::IR::ExtractResourcePlan(job.translated->program);
		}, &job);
	} else {
		plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
	}
	if (call_source != nullptr) plan.call_table_reads = call_source->table_reads;
	return plan;
}

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// CxPrimitiveSetup::PolygonMode disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
#if defined(__ANDROID__)
	// No emulator revision on Android: the driver keys entries by shader contents and pipeline
	// state, so a new build reuses every pipeline whose SPIR-V did not change (the stock Adreno
	// compiler takes minutes for a big game, and the cache used to be dropped on every update).
	constexpr std::string_view revision = "android";
#else
	constexpr std::string_view revision = KYTY_GIT_REVISION;
#endif
	return fmt::format("KytyPC1:{}:{:08x}:{:08x}:{:08x}:{}\n", revision, properties.vendorID,
	                   properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
#if defined(__ANDROID__)
	__android_log_print(ANDROID_LOG_INFO, "CapyPS5-PipelineCache", "%s", message.c_str());
#endif
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
}

// Ordinary (non-specializing) SRT reads. Upstream Kyty reads these straight from guest memory;
// the backing store only covers shared mappings, so fall back to the live pages for the rest.
bool ReadShaderLiveMemory(void* userdata, uint64_t address, std::span<uint32_t> values) {
	if (ReadShaderGuestMemory(userdata, address, values)) {
		return true;
	}
	if (values.empty() ||
	    !Libs::LibKernel::Memory::ReadGuestMemory(address, values.data(), values.size_bytes())) {
		return false;
	}
	Common::DebugFlags::NoteOnce("CapyPS5-Srt", address & ~uint64_t {0xfff},
	                             "SRT read 0x%llx (%zu bytes) is outside the backing store",
	                             static_cast<unsigned long long>(address), values.size_bytes());
	return true;
}

void DumpShaderSpirv(const char* stage_name, uint64_t shader_hash,
                     const std::vector<uint32_t>& spirv) {
#if defined(__ANDROID__)
	// `setprop debug.capy.dump_spirv 1` before launching: write every generated module to
	// <files>/spirv/<stage>_<hash>.spv (read them with spirv-dis from the NDK shader-tools).
	static Common::DebugFlags::CachedValue dump_spirv("debug.capy.dump_spirv", 0);
	if (dump_spirv.Get() != 0) {
		const auto dir = AndroidGetFilesDir() + "/spirv";
		Common::File::CreateDirectories(dir);
		const auto path = fmt::format("{}/{}_{:016x}.spv", dir, stage_name, shader_hash);
		if (auto* out = std::fopen(path.c_str(), "wb"); out != nullptr) {
			std::fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), out);
			std::fclose(out);
		}
	}
#endif
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	static std::atomic_int id = 0;
	const auto path = Config::GetShaderLogFolder() / fmt::format("{:04d}_new_shader_{}_{:016x}.spv",
	                                                             id++, stage_name, shader_hash);
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(spirv.data(), spirv.size() * sizeof(uint32_t));
}

void DumpShaderOriginal(const char* stage_name, uint64_t shader_hash,
                        std::span<const uint32_t> code) {
#if defined(__ANDROID__)
	// `setprop debug.capy.dump_shaders 1` before a shader is first compiled writes its
	// disassembly to <files>/shaders/<stage>_<guest address>.txt.
	static Common::DebugFlags::CachedValue dump_text("debug.capy.dump_shaders", 0);
	// With `debug.capy.dump_spirv 1`, log which guest address (as shown by gpu_profile) each
	// dumped <stage>_<hash>.spv belongs to.
	static Common::DebugFlags::CachedValue dump_spirv("debug.capy.dump_spirv", 0);
	if (dump_spirv.Get() != 0 && !code.empty()) {
		__android_log_print(ANDROID_LOG_INFO, "CapyPS5-Shader", "%s 0x%llx -> %016llx", stage_name,
		                    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(code.data())),
		                    static_cast<unsigned long long>(shader_hash));
	}
	if (dump_text.Get() != 0 && !code.empty()) {
		// Stages that hand over to another one end in S_SETPC_B64 with the footer right after it
		// ("sl00" in Little Nightmares), which a full decode would run into.
		const auto end = std::ranges::find_if(code, [](uint32_t word) {
			return word == 0xbf810000u || (word & 0xffffff00u) == 0xbe802000u;
		});
		ShaderRecompiler::Decoder::Program program;
		if (end != code.end() && *end != 0xbf810000u) {
			program = ShaderRecompiler::Decoder::DecodeFrontProgram(code);
		} else {
			ShaderRecompiler::Decoder::DecodeProgram(code, program);
		}
		const auto text = ShaderRecompiler::Decoder::ProgramToString(program);
		const auto dir  = AndroidGetFilesDir() + "/shaders";
		Common::File::CreateDirectories(dir);
		const auto path = fmt::format("{}/{}_{:x}_{:016x}.txt", dir, stage_name,
		                              reinterpret_cast<uintptr_t>(code.data()), shader_hash);
		if (auto* out = std::fopen(path.c_str(), "wb"); out != nullptr) {
			std::fwrite(text.data(), 1, text.size(), out);
			std::fclose(out);
		}
	}
#endif
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	EXIT_IF(code.empty());
	static std::atomic_int id = 0;
	const auto path = Config::GetShaderLogFolder() / "original" /
	                  fmt::format("{:04d}_new_shader_{}_{:016x}.bin", id++, stage_name, shader_hash);
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(code.data(), code.size_bytes());
}

bool ValidateShaderSpirv(const char* label, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv) {
	if (!Config::ShaderValidationEnabled()) {
		return true;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	if (tools.Validate(spirv)) {
		return true;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF_COLOR(Log::Color::BrightRed, "%s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s",
	           label, shader_hash, messages.c_str());
	LOGF("%s\n", text.c_str());
	return false;
}

} // namespace

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	std::size_t hash = 0;
	PipelineKeyHash::Mix(hash, key.rendering.color_count);
	for (uint32_t i = 0; i < key.rendering.color_count; i++) {
		PipelineKeyHash::Mix(hash, static_cast<uint32_t>(key.rendering.color_formats[i]));
	}
	PipelineKeyHash::Mix(hash, static_cast<uint32_t>(key.rendering.depth_format));
	PipelineKeyHash::Mix(hash, static_cast<uint32_t>(key.rendering.stencil_format));
	for (const auto id: key.vertex_shader_ids) {
		PipelineKeyHash::Mix(hash, id);
	}
	PipelineKeyHash::Mix(hash, key.ps_shader_id);
	PipelineKeyHash::Mix(hash, key.vertex_input.binding_count);
	for (uint32_t i = 0; i < key.vertex_input.binding_count; i++) {
		PipelineKeyHash::Mix(hash, key.vertex_input.bindings[i].stride);
		PipelineKeyHash::Mix(hash, key.vertex_input.bindings[i].instance);
	}
	PipelineKeyHash::Mix(hash, key.vertex_input.attribute_count);
	for (uint32_t i = 0; i < key.vertex_input.attribute_count; i++) {
		PipelineKeyHash::Mix(hash, key.vertex_input.attributes[i].offset);
		PipelineKeyHash::Mix(hash, key.vertex_input.attributes[i].binding);
	}
	PipelineKeyHash::Mix(hash, XXH3_64bits(&key.static_params, sizeof(key.static_params)));
	return hash;
}

struct PipelineCache::ProgramCache {
	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		uint32_t              code_size       = 0;
		std::vector<uint32_t> static_state;

		bool operator==(const ProgramKey&) const = default;
	};

	struct Permutation {
		std::vector<uint32_t>                       function_code;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		ShaderRecompiler::IR::CompiledShaderInfo     program;
		ShaderProgram                                handle;
	};

	struct SourceEntry {
		SourceEntry(ShaderRecompiler::IR::ResourcePlan plan,
		            std::unique_ptr<ShaderRecompiler::ShaderSource> call_source)
		    : call_source(std::move(call_source)),
		      resource_plan(std::make_shared<ShaderRecompiler::IR::ResourcePlan>(std::move(plan))) {
			permutations.reserve(8);
		}

		std::span<const uint32_t> FunctionCode() const {
			return call_source
			    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
			    : std::span<const uint32_t>{};
		}

		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
			const auto revision = call_source->revision;
			ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
			// A call that cannot be linked from this refresh's values (an empty function table,
			// callee candidates that disagree) skips the dispatch; a later refresh may link it.
			skip_dispatch = call_source->unlinkable_call_pc != UINT32_MAX;
			if (skip_dispatch) return true;
			// Call-source entries are never prefetched, so their plan may change in place.
			resource_plan->source_reads     = call_source->reads;
			resource_plan->call_table_reads = call_source->table_reads;
			return revision != call_source->revision;
		}

		// `materialize` false: `resources` and `specialization` already hold this draw's values
		// (a prefetched result).
		template <bool HasCalls>
		Permutation* FindPermutation(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                             uint32_t push_data_cursor, bool materialize = true) {
#if defined(__ANDROID__)
			// `debug.capy.materialize_stats 1`: how often a materialization repeats the inputs
			// (entry, user SGPRs, shader base) of one seen in the previous two seconds.
			static Common::DebugFlags::CachedValue materialize_stats("debug.capy.materialize_stats", 0);
			if (materialize_stats.Get() != 0) {
				static std::unordered_set<uint64_t> previous, current;
				static uint64_t total = 0, repeats = 0, same_entry_last = 0;
				static auto     next  = std::chrono::steady_clock::now() + std::chrono::seconds(2);
				const uint64_t parts[] = {reinterpret_cast<uint64_t>(this), runtime.shader_base,
				                          XXH3_64bits(runtime.user_data.data(), runtime.user_data.size_bytes())};
				const auto key = XXH3_64bits(parts, sizeof(parts));
				total++;
				repeats += previous.contains(key) || current.contains(key) ? 1 : 0;
				same_entry_last += key == last_stats_key ? 1 : 0;
				last_stats_key = key;
				current.insert(key);
				if (const auto now = std::chrono::steady_clock::now(); now >= next) {
					next = now + std::chrono::seconds(2);
					__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Materialize",
					                    "materializations %llu, repeated inputs %llu, same as the entry's last %llu, distinct %zu",
					                    static_cast<unsigned long long>(total), static_cast<unsigned long long>(repeats),
					                    static_cast<unsigned long long>(same_entry_last), current.size());
					previous.swap(current);
					current.clear();
					total = repeats = same_entry_last = 0;
				}
			}
#endif
			if (materialize) {
				bool retry = false;
				if (!ShaderRecompiler::IR::MaterializeResources(*resource_plan, runtime, resources,
				                                                specialization, &retry)) {
					if (!retry) {
						EXIT("shader resources could not be materialized again: %s\n",
						     ShaderRecompiler::IR::LastMaterializeFailure());
					}
					// The write overlaps the function table this link was resolved from. Skip this
					// dispatch; the next refresh re-reads the table and re-links.
					skip_dispatch = true;
					return nullptr;
				}
			}
			for (auto& candidate: permutations) {
				const auto& layout = candidate.program.bindings;
				if (layout.push_data_start_dword != ShaderRecompiler::IR::PushData::StartFor(
				        push_data_cursor, layout.ShaderDataDwords()) ||
				    candidate.specialization != specialization) {
					continue;
				}
				if constexpr (HasCalls) {
					if (!std::ranges::equal(candidate.function_code, FunctionCode())) continue;
				}
				return &candidate;
			}
			return nullptr;
		}

		uint64_t                                        last_stats_key = 0;
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		// Replaced whole (under ProgramCache::programs_mutex), never changed in place, except for
		// call-source entries: a prefetch holds the plan it materialized with.
		std::shared_ptr<ShaderRecompiler::IR::ResourcePlan> resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot       resources;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::vector<Permutation>                    permutations;
		bool                                       skip_dispatch = false;
	};

	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const {
			std::size_t hash = static_cast<std::size_t>(key.stage);
			PipelineKeyHash::Mix(hash, static_cast<std::size_t>(key.hash));
			if constexpr (sizeof(std::size_t) < sizeof(uint64_t)) {
				PipelineKeyHash::Mix(hash, static_cast<std::size_t>(key.hash >> 32u));
			}
			PipelineKeyHash::Mix(hash, key.user_data_count);
			PipelineKeyHash::Mix(hash, key.code_size);
			PipelineKeyHash::Mix(hash, key.static_state.size());
			// Bucket same-shape static variants by source. ProgramKey equality performs the one
			// exact state comparison needed on a stable hit without hashing the full state first.
			return hash;
		}
	};

	static constexpr std::size_t MaxStaticKeyWords = 32 + ShaderVertexInputInfo::RES_MAX * 6;

	Permutation CompilePermutation(const char*                                  stage_name,
	                               const ShaderRecompiler::CompileOptions&      options,
	                               ShaderRecompiler::TranslateResult            translated,
	                               ShaderRecompiler::IR::ResourceSpecialization specialization,
	                               uint32_t push_data_start_dword,
	                               std::span<const uint32_t> function_code) {
		auto result = ShaderRecompiler::CompileProgram(std::move(translated), options,
		                                               specialization, push_data_start_dword);
		if (!ValidateShaderSpirv(options.dump_label, options.shader_hash, result.spirv)) {
			DumpShaderSpirv(stage_name, options.shader_hash, result.spirv);
			EXIT("%s failed hash=0x%016" PRIx64 ": SPIR-V validation failed\n", options.dump_label,
			     options.shader_hash);
		}
		DumpShaderSpirv(stage_name, options.shader_hash, result.spirv);

		const auto module = CompileSPV(result.spirv, device);
		EXIT_IF(module == nullptr);
		if (options.dump_ir) {
			LOGF("%s SPIR-V words=%" PRIu64 " wave_size=%u\n", options.dump_label,
			     static_cast<uint64_t>(result.spirv.size()), options.wave_size);
		}
		return {
		    .function_code  = {function_code.begin(), function_code.end()},
		    .specialization = std::move(specialization),
		    .program        = std::move(result.program).TakeCompiledInfo(),
		    .handle         = {.id = ++next_shader_id, .module = module},
		};
	}

	template <typename InputInfo>
	ShaderProgram Get(const ShaderParams& params, InputInfo& input_info,
	                  uint32_t& push_data_cursor) {
		ShaderType stage;
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			stage = input_info.logical_stage;
		} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			stage = ShaderType::Pixel;
		} else {
			static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
			stage = ShaderType::Compute;
		}

		const auto user_data = std::span(params.user_data).first(params.user_data_count);
		lookup_key.stage           = stage;
		lookup_key.hash            = params.hash;
		lookup_key.user_data_count = params.user_data_count;
		lookup_key.code_size       = static_cast<uint32_t>(params.code.size());
		BuildStageStaticKey(input_info, lookup_key.static_state);
		auto                                         entry = programs.find(lookup_key);
		ShaderRecompiler::IR::SrtRuntime             runtime {
		    .user_data                  = user_data,
		    .shader_base                = params.Base(),
		    .read_memory                = ReadShaderLiveMemory,
		    .read_specialization_memory = ReadShaderGuestMemory,
		};
		if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			runtime.workgroup_counts = input_info.workgroup_counts;
			runtime.indirect_args_address = input_info.indirect_args_address;
		}
		bool source_changed = false;
		if (entry != programs.end()) {
			auto& cached = entry->second;
			Permutation* permutation = nullptr;
			if (cached.call_source) {
				// The table is re-read on every dispatch: a table that was empty (GPU-written or
				// uploaded after the pipeline was built) can become linkable later.
				source_changed = cached.RefreshCallSource(runtime);
				if (cached.skip_dispatch) return {};
				if (!source_changed) permutation = cached.FindPermutation<true>(runtime, push_data_cursor);
			} else {
				// A shader whose call target could not be planned at all is permanently unsupported.
				if (cached.skip_dispatch) return {};
				const bool prefetched = TakePrefetched(cached, runtime);
				permutation = cached.FindPermutation<false>(runtime, push_data_cursor, !prefetched);
			}
			// Materialization rejected this dispatch (a write overlaps the linked table).
			if (cached.skip_dispatch) return {};
			if (permutation != nullptr) {
				input_info.stage = {.program = &permutation->program, .resources = &entry->second.resources};
				permutation->program.bindings.AdvancePushData(push_data_cursor);
				return permutation->handle;
			}
		}

		ShaderStageInputInfo stage_input {};
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			stage_input.vertex = &input_info;
		} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			stage_input.pixel = &input_info;
		} else {
			stage_input.compute = &input_info;
		}
		const char* label = nullptr;
		const char* stage_name = nullptr;
		switch (stage) {
			case ShaderType::Vertex: label = "ShaderRecompiler VS"; stage_name = "vs"; break;
			case ShaderType::Mesh: label = "ShaderRecompiler MS"; stage_name = "ms"; break;
			case ShaderType::Local: label = "ShaderRecompiler LS"; stage_name = "ls"; break;
			case ShaderType::TessellationControl: label = "ShaderRecompiler HS"; stage_name = "hs"; break;
			case ShaderType::TessellationEvaluation: label = "ShaderRecompiler DS"; stage_name = "ds"; break;
			case ShaderType::Pixel: label = "ShaderRecompiler PS"; stage_name = "ps"; break;
			case ShaderType::Compute: label = "ShaderRecompiler CS"; stage_name = "cs"; break;
			default: EXIT("invalid pipeline shader stage\n");
		}
		ShaderRecompiler::CompileOptions options;
		options.stage       = stage;
		options.shader_hash = params.hash;
		options.user_data   = user_data;
		options.back_code      = params.back_code;
		options.dump_ir     = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
		options.early_dump  = options.dump_ir;
		options.dump_label  = label;
		options.input_info  = stage_input;
		// `setprop debug.capy.function_table_calls 1`: link compute shaders that make several
		// S_SWAPPC_B64 calls (helpers, function tables). Off: the single-call linker as before.
		static Common::DebugFlags::CachedValue function_table_calls("debug.capy.function_table_calls", 0);
		options.function_table_calls = function_table_calls.Get() != 0;

		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			options.user_data_base = 8;
			options.wave_size = input_info.wave_size;
			if (input_info.gfx7_vs) {
				options.user_data_base = 0; // a PS4 hardware VS has its user SGPRs from s0
			}
			if (stage == ShaderType::Mesh || stage == ShaderType::TessellationControl) {
				options.user_data_base = 0;
			}
			if (stage == ShaderType::Mesh) {
				options.wave_size = input_info.mesh.wave_size;
			}
		} else {
			options.wave_size = input_info.wave_size;
		}
		DumpShaderOriginal(stage_name, options.shader_hash, params.code);
		ShaderRecompiler::ShaderSource source;
		if (entry == programs.end()) source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			std::unique_lock lock(programs_mutex);
			programs.try_emplace(lookup_key, ShaderRecompiler::IR::ResourcePlan{}, nullptr)
			    .first->second.skip_dispatch = true;
			return {};
		}
		auto* current = entry == programs.end() ? &source : entry->second.call_source.get();
		ShaderRecompiler::TranslateResult translated;
		if (current != nullptr) {
			if (!current->calls.empty()) {
				if (entry == programs.end()) ShaderRecompiler::RefreshShaderSource(*current, runtime);
				if (current->unlinkable_call_pc != UINT32_MAX) {
					PipelineCacheLog("!!! COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
					                 "reason=GPU-selected callable cannot be linked yet; rendering is incomplete",
					                 params.hash, current->unlinkable_call_pc);
					// Keep the source: a later refresh re-reads the table and may be able to link.
					if (entry == programs.end()) {
						auto retained = std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source));
						std::unique_lock lock(programs_mutex);
						entry = programs.try_emplace(lookup_key, ShaderRecompiler::IR::ResourcePlan{},
						                             std::move(retained)).first;
					}
					entry->second.skip_dispatch = true;
					return {};
				}
				if (UsesLinkedShaderStack(current)) {
					// The callback is a plain function pointer, so everything it needs goes through `job`.
					struct Job {
						const ShaderRecompiler::ShaderSource*   source;
						const ShaderRecompiler::CompileOptions* options;
						ShaderRecompiler::TranslateResult*      result;
					} job {current, &options, &translated};
					Common::RunWithStack(LinkedShaderStackBytes, [](void* arg) {
						auto& job   = *static_cast<Job*>(arg);
						*job.result = ShaderRecompiler::TranslateProgram(job.source->linked->decoded, *job.options);
					}, &job);
				} else {
					translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
				}
				translated.program.source_reads = current->reads;
			} else {
				translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
			}
		} else {
			translated = ShaderRecompiler::TranslateProgram(params.code, options);
		}
		const bool created = entry == programs.end();
		if (created) {
			auto retained = !source.calls.empty() ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source)) : nullptr;
			auto plan     = ExtractCallerPlan(translated, retained.get());
			{
				std::unique_lock lock(programs_mutex);
				entry = programs.try_emplace(lookup_key, std::move(plan), std::move(retained)).first;
			}
			bool retry = false;
			if (!ShaderRecompiler::IR::MaterializeResources(
			        *entry->second.resource_plan, runtime, entry->second.resources,
			        entry->second.specialization, &retry)) {
				if (!retry) {
					EXIT("shader resources could not be materialized (shader 0x%016" PRIx64 "): %s\n",
					     params.hash, ShaderRecompiler::IR::LastMaterializeFailure());
				}
				entry->second.skip_dispatch = true;
				return {};
			}
		} else if (source_changed) {
			ReplacePlan(entry->second, translated);
			if (const auto* permutation = entry->second.FindPermutation<true>(runtime, push_data_cursor)) {
				input_info.stage = {.program = &permutation->program, .resources = &entry->second.resources};
				permutation->program.bindings.AdvancePushData(push_data_cursor);
				return permutation->handle;
			}
			if (entry->second.skip_dispatch) return {};
		}
		if (!created) {
			// The plan cached with the entry came from its first translation; a later one can reach
			// other resources (more buffers, or fewer than an indirect root the cached
			// specialization names), and specializing it with the old plan closed the emulator in
			// ApplyResourceSpecialization. Plan and specialize the translation being compiled.
			ReplacePlan(entry->second, translated);
			bool retry = false;
			if (!ShaderRecompiler::IR::MaterializeResources(*entry->second.resource_plan, runtime,
			                                                 entry->second.resources, entry->second.specialization,
			                                                 &retry)) {
				if (!retry) {
					EXIT("shader resources could not be materialized (shader 0x%016" PRIx64 "): %s\n", params.hash,
					     ShaderRecompiler::IR::LastMaterializeFailure());
				}
				entry->second.skip_dispatch = true;
				return {};
			}
		}
		if (UsesLinkedShaderStack(entry->second.call_source.get())) {
			// Later passes and SPIR-V emission walk the same deep graphs, so compile on the large
			// stack too.
			struct Job {
				ProgramCache*                                 self;
				const char*                                   stage_name;
				const ShaderRecompiler::CompileOptions*       options;
				ShaderRecompiler::TranslateResult*            translated;
				const ShaderRecompiler::IR::ResourceSpecialization* specialization;
				uint32_t                                      push_data_cursor;
				std::span<const uint32_t>                     function_code;
				std::optional<Permutation>*                   result;
			} job {this, stage_name, &options, &translated, &entry->second.specialization, push_data_cursor,
			       entry->second.FunctionCode(), nullptr};
			std::optional<Permutation> compiled;
			job.result = &compiled;
			Common::RunWithStack(LinkedShaderStackBytes, [](void* arg) {
				auto& job = *static_cast<Job*>(arg);
				job.result->emplace(job.self->CompilePermutation(job.stage_name, *job.options,
				                                                 std::move(*job.translated), *job.specialization,
				                                                 job.push_data_cursor, job.function_code));
			}, &job);
			entry->second.permutations.push_back(std::move(*compiled));
		} else {
			entry->second.permutations.push_back(CompilePermutation(
			    stage_name, options, std::move(translated), entry->second.specialization, push_data_cursor,
			    entry->second.FunctionCode()));
		}
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			entry->second.permutations.back().program.mesh_compute =
			    stage == ShaderType::Mesh && input_info.mesh.emulate;
		}
		const auto& permutation = entry->second.permutations.back();
#if defined(__ANDROID__)
		{
			static std::atomic<uint32_t> compiles {0};
			const auto n = compiles.fetch_add(1) + 1;
			if (n > 200 || entry->second.permutations.size() > 1) {
				__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Compile",
				    "compile #%u %s hash=0x%016llx permutations=%zu", n, stage_name,
				    static_cast<unsigned long long>(options.shader_hash), entry->second.permutations.size());
			}
		}
#endif
		input_info.stage = {.program = &permutation.program, .resources = &entry->second.resources};
		permutation.program.bindings.AdvancePushData(push_data_cursor);

		std::array<size_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> counts {};
		for (const auto& [key, source]: programs) {
			counts[static_cast<size_t>(key.stage)] += source.permutations.size();
		}
		// Guest geometry shaders are compiled through the host mesh stage.
		std::printf("Shaders: VS %zu | PS %zu | CS %zu | GS %zu | LS %zu | HS %zu | TES %zu\n",
		            counts[static_cast<size_t>(ShaderType::Vertex)],
		            counts[static_cast<size_t>(ShaderType::Pixel)],
		            counts[static_cast<size_t>(ShaderType::Compute)],
		            counts[static_cast<size_t>(ShaderType::Mesh)],
		            counts[static_cast<size_t>(ShaderType::Local)],
		            counts[static_cast<size_t>(ShaderType::TessellationControl)],
		            counts[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
		return permutation.handle;
	}

	explicit ProgramCache(vk::Device device): device(device) {
		lookup_key.static_state.reserve(MaxStaticKeyWords);
	}
	~ProgramCache() {
		for (const auto& [key, entry]: programs) {
			(void)key;
			for (const auto& permutation: entry.permutations) {
				device.destroyShaderModule(permutation.handle.module, nullptr);
			}
		}
	}

	void ReplacePlan(SourceEntry& entry, const ShaderRecompiler::TranslateResult& translated) {
		auto plan = std::make_shared<ShaderRecompiler::IR::ResourcePlan>(
		    ExtractCallerPlan(translated, entry.call_source.get()));
		std::unique_lock lock(programs_mutex);
		entry.resource_plan = std::move(plan);
	}

	// A materialization done ahead of the GPU thread, for one draw stage of one submission.
	struct PrefetchResult {
		const SourceEntry*                                  entry = nullptr;
		std::shared_ptr<ShaderRecompiler::IR::ResourcePlan> plan;
		uint64_t                                            submission = 0;
		uint64_t                                            shader_base = 0;
		uint64_t                                            epoch       = 0;
		std::vector<uint32_t>                               user_data;
		ShaderRecompiler::IR::ResourceSnapshot              snapshot;
		ShaderRecompiler::IR::ResourceSpecialization        specialization;
		std::vector<std::pair<uint64_t, uint64_t>>          reads;
	};

	static uint64_t PrefetchKey(const SourceEntry* entry, uint64_t shader_base,
	                            std::span<const uint32_t> user_data) {
		const uint64_t parts[] = {reinterpret_cast<uint64_t>(entry), shader_base,
		                          XXH3_64bits(user_data.data(), user_data.size_bytes())};
		return XXH3_64bits(parts, sizeof(parts));
	}

	// Readers of the prefetch thread: what guest memory holds now, recording each range so the GPU
	// thread can check that nothing wrote it before the draw (GPU-written bytes the buffer cache
	// still holds, emulator writes to guest memory).
	struct PrefetchReads {
		std::vector<std::pair<uint64_t, uint64_t>> ranges;
		void Add(uint64_t address, uint64_t size) {
			// Walks mostly read on from the last read: extend it then.
			if (!ranges.empty() && address <= ranges.back().first + ranges.back().second &&
			    address >= ranges.back().first) {
				auto& last  = ranges.back();
				last.second = std::max(last.second, address + size - last.first);
				return;
			}
			ranges.emplace_back(address, size);
		}
		// Sorted, overlapping and adjacent ranges merged.
		void Finish() {
			std::ranges::sort(ranges);
			size_t out = 0;
			for (size_t i = 0; i < ranges.size(); i++) {
				if (out != 0 && ranges[i].first <= ranges[out - 1].first + ranges[out - 1].second) {
					auto& last  = ranges[out - 1];
					last.second = std::max(last.second, ranges[i].first + ranges[i].second - last.first);
				} else {
					ranges[out++] = ranges[i];
				}
			}
			ranges.resize(out);
		}
	};
	static bool ReadPrefetchBacking(void* userdata, uint64_t address, std::span<uint32_t> values) {
		if (values.empty() ||
		    !Libs::LibKernel::Memory::TryReadBacking(address, values.data(), values.size_bytes())) {
			return false;
		}
		static_cast<PrefetchReads*>(userdata)->Add(address, values.size_bytes());
		return true;
	}
	static bool ReadPrefetchLive(void* userdata, uint64_t address, std::span<uint32_t> values) {
		if (values.empty()) {
			return false;
		}
		if (!Libs::LibKernel::Memory::TryReadBacking(address, values.data(), values.size_bytes()) &&
		    !Libs::LibKernel::Memory::ReadGuestMemory(address, values.data(), values.size_bytes())) {
			return false;
		}
		static_cast<PrefetchReads*>(userdata)->Add(address, values.size_bytes());
		return true;
	}

	template <typename InputInfo>
	void Prefetch(const ShaderParams& params, InputInfo& input_info, uint64_t submission) {
		ShaderType stage;
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			stage = input_info.logical_stage;
		} else {
			static_assert(std::is_same_v<InputInfo, ShaderPixelInputInfo>);
			stage = ShaderType::Pixel;
		}
		const auto user_data = std::span(params.user_data).first(params.user_data_count);
		ProgramKey key;
		key.stage           = stage;
		key.hash            = params.hash;
		key.user_data_count = params.user_data_count;
		key.code_size       = static_cast<uint32_t>(params.code.size());
		BuildStageStaticKey(input_info, key.static_state);
		PrefetchResult result;
		{
			// Results come back from the GPU thread to be refilled here: it never frees what this
			// thread allocated (freeing across threads costs the allocator page releases).
			std::lock_guard lock(prefetch_mutex);
			if (!recycled.empty()) {
				result = std::move(recycled.back());
				recycled.pop_back();
			}
		}
		result.plan.reset();
		{
			std::shared_lock lock(programs_mutex);
			const auto entry = programs.find(key);
			if (entry == programs.end() || entry->second.call_source) {
				prefetch_unknown.fetch_add(1, std::memory_order_relaxed);
				return;
			}
			result.entry = &entry->second;
			result.plan  = entry->second.resource_plan;
		}
		result.submission  = submission;
		result.shader_base = params.Base();
		result.epoch       = Libs::LibKernel::Memory::EmulatorGuestWriteEpoch();
		result.user_data.assign(user_data.begin(), user_data.end());
		PrefetchReads reads;
		reads.ranges = std::move(result.reads);
		reads.ranges.clear();
		const ShaderRecompiler::IR::SrtRuntime runtime {
		    .user_data                  = user_data,
		    .shader_base                = params.Base(),
		    .read_memory                = ReadPrefetchLive,
		    .userdata                   = &reads,
		    .read_specialization_memory = ReadPrefetchBacking,
		};
		if (!ShaderRecompiler::IR::MaterializeResources(*result.plan, runtime, result.snapshot,
		                                                 result.specialization)) {
			prefetch_failed.fetch_add(1, std::memory_order_relaxed);
			result.reads = std::move(reads.ranges);
			Recycle(std::move(result));
			return;
		}
		reads.Finish();
		result.reads = std::move(reads.ranges);
		const auto hash = PrefetchKey(result.entry, result.shader_base, result.user_data);
		std::lock_guard lock(prefetch_mutex);
		if (prefetch_count >= MaxPrefetched || prefetched.size() >= 2 * MaxPrefetched) {
			prefetched.clear();
			prefetch_count = 0;
		}
		prefetched[hash].push_back(std::move(result));
		prefetch_count++;
	}

	void Recycle(PrefetchResult&& result) {
		std::lock_guard lock(prefetch_mutex);
		RecycleLocked(std::move(result));
	}
	void RecycleLocked(PrefetchResult&& result) {
		if (recycled.size() < MaxRecycled) {
			recycled.push_back(std::move(result));
		}
	}

	// GPU thread: adopt a prefetched materialization of this draw, if one still holds.
	bool TakePrefetched(SourceEntry& entry, const ShaderRecompiler::IR::SrtRuntime& runtime) {
		if (!prefetch_active.load(std::memory_order_relaxed)) {
			return false;
		}
		const auto current = prefetch_submission.load(std::memory_order_relaxed);
		const auto hash    = PrefetchKey(&entry, runtime.shader_base, runtime.user_data);
		PrefetchResult result;
		{
			std::lock_guard lock(prefetch_mutex);
			const auto bucket = prefetched.find(hash);
			if (bucket == prefetched.end()) {
				prefetch_missing++;
				LogPrefetchStats();
				return false;
			}
			auto& list  = bucket->second;
			bool  found = false;
			// Empty buckets stay (the prefetch thread clears the map): erasing frees its nodes here.
			for (auto it = list.begin(); it != list.end();) {
				if (it->submission < current) {
					RecycleLocked(std::move(*it));
					it = list.erase(it);
					prefetch_count--;
					continue;
				}
				if (it->submission == current && it->entry == &entry && it->plan == entry.resource_plan &&
				    it->shader_base == runtime.shader_base &&
				    std::ranges::equal(it->user_data, runtime.user_data)) {
					result = std::move(*it);
					list.erase(it);
					prefetch_count--;
					found = true;
					break;
				}
				++it;
			}
			if (!found) {
				prefetch_missing++;
				LogPrefetchStats();
				return false;
			}
		}
		bool stale = Libs::LibKernel::Memory::EmulatorGuestWrittenSince(result.epoch, result.reads);
		for (const auto& [address, size]: result.reads) {
			if (stale) {
				break;
			}
			stale = Libs::LibKernel::Memory::HasGpuDirtyBytes(address, size);
		}
		if (stale) {
			prefetch_stale++;
			LogPrefetchStats();
			Recycle(std::move(result));
			return false;
		}
		// Swapped, so the entry's previous materialization goes back with the result's storage.
		std::swap(entry.resources, result.snapshot);
		std::swap(entry.specialization, result.specialization);
		prefetch_hits++;
		LogPrefetchStats();
		Recycle(std::move(result));
		return true;
	}

	void LogPrefetchStats() {
#if defined(__ANDROID__)
		const auto now = std::chrono::steady_clock::now();
		if (now < prefetch_next_log) {
			return;
		}
		prefetch_next_log = now + std::chrono::seconds(2);
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Prefetch",
		                    "hits %llu, missing %llu, stale %llu; prefetch unknown programs %llu, failed %llu",
		                    static_cast<unsigned long long>(prefetch_hits),
		                    static_cast<unsigned long long>(prefetch_missing),
		                    static_cast<unsigned long long>(prefetch_stale),
		                    static_cast<unsigned long long>(prefetch_unknown.exchange(0)),
		                    static_cast<unsigned long long>(prefetch_failed.exchange(0)));
		prefetch_hits = prefetch_missing = prefetch_stale = 0;
#endif
	}

	static constexpr size_t MaxPrefetched = 4096;
	static constexpr size_t MaxRecycled   = 1024;
	std::vector<PrefetchResult> recycled;
	std::shared_mutex       programs_mutex;
	std::mutex              prefetch_mutex;
	std::unordered_map<uint64_t, std::deque<PrefetchResult>> prefetched;
	size_t                  prefetch_count = 0;
	uint64_t                prefetch_hits = 0, prefetch_missing = 0, prefetch_stale = 0;
	std::atomic<uint64_t>   prefetch_unknown {0}, prefetch_failed {0};
	std::chrono::steady_clock::time_point prefetch_next_log {};
	static inline std::atomic<bool>     prefetch_active {false};
	static inline std::atomic<uint64_t> prefetch_submission {0};

	std::unordered_map<ProgramKey, SourceEntry, ProgramKeyHash> programs;
	ProgramKey                                                  lookup_key;
	vk::Device                                                  device;
	uint64_t                                                    next_shader_id = 0;
};

PipelineCache::PipelineCache(GraphicContext& graphics)
    : m_graphics(graphics), m_program_cache(std::make_unique<ProgramCache>(graphics.device)) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	InitializeDriverCache();
	for (uint32_t i = 0; i < 2; i++) {
		m_async_workers.emplace_back([this] { AsyncWorker(); });
	}
}

void PipelineCache::StopAsyncWorkers() {
	{
		std::lock_guard lock(m_async_mutex);
		m_async_stop = true;
	}
	m_async_available.notify_all();
	for (auto& worker: m_async_workers) {
		worker.join();
	}
	m_async_workers.clear();
}

PipelineCache::~PipelineCache() {
	StopAsyncWorkers();
	Save();
	auto destroy = [this](const auto& pipelines) {
		for (const auto& [key, pipeline]: pipelines) {
			(void)key;
			m_graphics.device.destroyPipeline(pipeline->pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline->pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline->descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	if (m_driver_cache != nullptr) {
		m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
	}
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
#if defined(__ANDROID__)
	// `setprop debug.capy.pipeline_cache 0` (read at start) creates pipelines without a driver
	// cache, as before the cache was enabled on Android.
	if (Common::DebugFlags::CachedValue("debug.capy.pipeline_cache", 1).Get() == 0) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (debug.capy.pipeline_cache 0)");
		return;
	}
#endif
#if !defined(__ANDROID__)
	// On Android the cache is always on: the driver keys entries by shader contents and pipeline
	// state, so entries from another emulator build simply miss.
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	const std::string_view git_hash     = KYTY_GIT_HASH;
	const std::string_view git_revision = KYTY_GIT_REVISION;
	if (git_hash == "unknown" || git_revision == "unknown") {
		PipelineCacheLog("Vulkan pipeline cache: disabled (unknown git revision)");
		return;
	}
	if (git_hash.ends_with("-dirty")) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (dirty build)");
		return;
	}
#endif

#if defined(__ANDROID__)
	// The working directory is not writable on Android; keep the cache in the app's files.
	m_driver_cache_path = std::filesystem::path(AndroidGetFilesDir()) / "_PipelineCache" / (title_id + ".bin");
#else
	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
#endif
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		Common::File file(m_driver_cache_path, Common::File::Mode::Read);
		const auto   file_size = file.IsInvalid() ? 0 : file.Size();
		const auto   signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		// Entries of shaders an older build emitted are never dropped by the driver: past this
		// size the cache starts over.
		constexpr uint64_t max_cache_size = uint64_t {512} << 20;
		if (file_size >= signature.size() + sizeof(uint64_t) && file_size <= max_cache_size &&
		    file_size <= std::numeric_limits<uint32_t>::max()) {
			std::string cached_signature(signature.size(), '\0');
			uint64_t    payload_hash = 0;
			initial_data.resize(file_size - signature.size() - sizeof(payload_hash));
			uint32_t signature_read = 0;
			uint32_t hash_read      = 0;
			uint32_t payload_read   = 0;
			file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
			          &signature_read);
			file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
			file.Read(initial_data.data(), static_cast<uint32_t>(initial_data.size()),
			          &payload_read);
			file.Close();
			if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
			    payload_read != initial_data.size() || cached_signature != signature ||
			    XXH3_64bits(initial_data.data(), initial_data.size()) != payload_hash) {
				initial_data.clear();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver, emulator, or data mismatch)",
				    path);
			}
		} else {
			file.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {} bytes from {}", initial_data.size(),
		                 path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::Save() {
	StopAsyncWorkers();
	if (m_driver_cache == nullptr) {
		return;
	}
	(void)WriteDriverCache();
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
	m_driver_cache = nullptr;
}

void PipelineCache::SavePeriodically() {
	if (m_driver_cache == nullptr || m_pipelines_since_save == 0) {
		return;
	}
	const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch())
	                        .count();
	if (m_last_save_ms == 0) {
		m_last_save_ms = now_ms;
		return;
	}
	if (now_ms - m_last_save_ms < 20000) {
		return;
	}
	m_last_save_ms = now_ms;
	if (WriteDriverCache()) {
		m_pipelines_since_save = 0;
	}
}

bool PipelineCache::WriteDriverCache() {
	if (m_driver_cache == nullptr) {
		return false;
	}

	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {} bytes)",
		                 vk::to_string(result), size);
		return false;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return false;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	if (prefix_written != prefix.size() || payload_written != payload.size() || !flushed ||
	    !Common::File::RenameFile(temp_path, m_driver_cache_path)) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return false;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {} bytes to {}", payload.size(),
	                 Common::PathToString(m_driver_cache_path));
	return true;
}

PipelineCache::GraphicsPrograms PipelineCache::GetGraphicsPrograms(
    const HW::VertexShaderInfo& vertex_regs, const HW::PixelShaderInfo& pixel_regs,
    const HW::ShaderRegisters& sh, const HW::Context& context, const HW::UserConfig& user_config,
    std::span<const Prospero::ColorComponentMapping, 8> target_export_mapping, bool pixel_active,
    std::array<ShaderVertexInputInfo, 3>& vertex_info, ShaderPixelInputInfo& pixel_info,
    uint32_t indirect_vertex_sgpr, uint32_t indirect_instance_sgpr, uint64_t prefetch_submission) {
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders (or their compute emulation), which
		// cannot follow tessellation: drop the draw instead of stopping the emulator.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog("Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return {};
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
	} else {
		vertex_params[0] =
		    PrepareProgram(vertex_regs, context, user_config, vertex_info[0], m_graphics.mesh_shader_enabled,
		                   true);
	}
	if (prefetch_submission != 0 && ShaderPrefetchLookupFailed()) {
		return {};
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (indirect_vertex_sgpr != UINT32_MAX) {
		// The command processor only sends plain vertex stages down the GPU indirect path.
		EXIT_IF(mesh_active || tess_active);
		vertex_info[0].indirect_vertex_sgpr   = indirect_vertex_sgpr;
		vertex_info[0].indirect_instance_sgpr = indirect_instance_sgpr;
	}
	if (mesh_active && vertex_info[0].mesh.emulate) {
		// Same subgroup choice as guest compute shaders, which the dispatch also mirrors.
		auto& mesh              = vertex_info[0].mesh;
		mesh.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
		const auto& limits      = m_graphics.GetPhysicalDeviceProperties().limits;
		const auto  host_threads = ((mesh.threads_num[0] + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxComputeWorkGroupInvocations ||
		    host_threads > limits.maxComputeWorkGroupSize[0] ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxComputeSharedMemorySize) {
			Common::DebugFlags::NoteOnce(
			    "CapyPS5-Mesh", vertex_params[0].hash ^ 1u,
			    "dropping emulated mesh draws beyond compute limits: shader 0x%016llx threads=%u "
			    "LDS=%u",
			    static_cast<unsigned long long>(vertex_params[0].hash), host_threads,
			    mesh.lds_size_dwords);
			return {};
		}
	} else if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			// Draws the host cannot run are dropped instead of closing the emulator.
			Common::DebugFlags::NoteOnce(
			    "CapyPS5-Mesh", vertex_params[0].hash,
			    "dropping mesh draws beyond host limits: shader 0x%016llx threads=%u vertices=%u "
			    "primitives=%u LDS=%u",
			    static_cast<unsigned long long>(vertex_params[0].hash), host_threads,
			    mesh.max_vertices, mesh.max_primitives, mesh.lds_size_dwords);
			return {};
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		// UINT and SINT targets take integer outputs of the same signedness.
		for (uint32_t i = 0; i < 8u; i++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, i);
			if (pixel_info.target_output_mode[i] == 0 || slot >= 8u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			if (rt.base.addr == 0) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << i;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << i;
			}
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	// Rect lists draw through generated TCS/TES stages: a vertex shader that writes gl_Layer or
	// gl_ViewportIndex (VS_OUT_MISC_VEC_ENA with USE_VTX_RENDER_TARGET_INDX/VIEWPORT_INDX) hands
	// them to those stages at a location instead (rectListShader.cpp).
	if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType()) &&
	    (last_stage.pa_cl_vs_out_cntl & (1u << 21u)) != 0 &&
	    (last_stage.pa_cl_vs_out_cntl & ((1u << 18u) | (1u << 19u))) != 0) {
		last_stage.rect_list_builtins = true;
	}
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. They become clip distances of a plain vertex
		// shader; with shader clip/cull distances, tessellation, mesh or rect lists (whose
		// generated stages do not forward distances), or without host clip distances, the planes
		// are ignored as before.
		const bool supported = (last_stage.pa_cl_vs_out_cntl & 0xffffu) == 0 && !tess_active &&
		                       !mesh_active && !Prospero::IsRectList(user_config.GetPrimType()) &&
		                       ShaderRecompiler::g_host_features.clip_distance;
		if (supported) {
			last_stage.user_clip_planes = clip_control.user_clip_planes;
		} else {
			Common::DebugFlags::NoteOnce("CapyPS5-Clip", 0x55435000ull | clip_control.user_clip_planes,
			                             "user clip planes 0x%x ignored", clip_control.user_clip_planes);
		}
	}
	uint32_t push_data_cursor =
	    last_stage.user_clip_planes != 0
	        ? ShaderRecompiler::IR::PushData::UserClipPlaneDword +
	              4u * static_cast<uint32_t>(std::bit_width(last_stage.user_clip_planes))
	        : mesh_active ? ShaderRecompiler::IR::PushData::MeshDrawDwordCount : 0;
	if (prefetch_submission != 0) {
		if (ShaderPrefetchLookupFailed()) {
			return {};
		}
		if (pixel_active) {
			m_program_cache->Prefetch(pixel_params, pixel_info, prefetch_submission);
		}
		for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
			m_program_cache->Prefetch(vertex_params[i], vertex_info[i], prefetch_submission);
		}
		return {};
	}
	GraphicsPrograms  result;
	if (pixel_active) {
		result.pixel = m_program_cache->Get(pixel_params, pixel_info, push_data_cursor);
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		result.vertex[i] = m_program_cache->Get(vertex_params[i], vertex_info[i], push_data_cursor);
	}
	return result;
}

void PipelineCache::SetPrefetchSubmission(uint64_t submission) {
	ProgramCache::prefetch_submission.store(submission, std::memory_order_relaxed);
	ProgramCache::prefetch_active.store(submission != 0, std::memory_order_relaxed);
}

bool PipelineCache::PrefetchEnabled() {
	static Common::DebugFlags::CachedValue prefetch("debug.capy.prefetch", 0);
	return prefetch.Get() != 0;
}

ShaderProgram PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                               const HW::ShaderRegisters&   sh,
                                               ShaderComputeInputInfo&      input_info) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto        params      = PrepareProgram(regs, sh, input_info);
	input_info.lds_storage = input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	uint32_t          push_data_cursor = 0;
	return m_program_cache->Get(params, input_info, push_data_cursor);
}

bool PipelineStaticParameters::operator==(const PipelineStaticParameters& other) const noexcept {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

struct PipelineCache::AsyncCompile {
	PipelineRenderingState             rendering;
	PipelineVertexInputState           vertex_input;
	std::vector<ShaderVertexInputInfo> vertex_info;
	ShaderPixelInputInfo               pixel_info {};
	bool                               has_pixel = false;
	GraphicsPrograms                   programs;
	PipelineStaticParameters           static_params;
	std::unique_ptr<Pipeline>          pipeline;
	std::atomic<bool>                  done {false};
};

PipelineCache::Pipeline* PipelineCache::GetGraphicsPipeline(
    std::span<const RenderColorInfo> colors, const RenderDepthInfo& depth,
    std::span<const ShaderVertexInputInfo> vertex_info, CommandBuffer& command,
    const ShaderPixelInputInfo* ps_input_info, vk::PrimitiveTopology topology,
    bool primitive_restart_enable, const GraphicsPrograms& programs, uint32_t vs_scaled_images,
    uint32_t ps_scaled_images, bool allow_async) {
	SavePeriodically();
	const auto& vs_input_info  = vertex_info.front();
	const auto& vertex_program = programs.vertex[0];
	const auto& pixel_program  = programs.pixel;
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	EXIT_IF(colors.size() > RENDER_COLOR_ATTACHMENTS_MAX);
	EXIT_IF(!vertex_program);
	const bool ps_active = ps_input_info != nullptr;
	EXIT_IF(ps_active && !pixel_program);
	const auto color_count = static_cast<uint32_t>(colors.size());

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	const auto vs_id = vertex_program.id;
	const auto ps_id = ps_active ? pixel_program.id : 0;

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < programs.vertex.size(); i++) {
		key.vertex_shader_ids[i] = programs.vertex[i].id;
	}
	key.ps_shader_id            = ps_id;
	auto& static_params         = key.static_params;
	auto& rendering             = key.rendering;
	rendering.color_count       = 0;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_input_info != nullptr) {
			alpha_source = ps_input_info->alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		Common::DebugFlags::FrameTrace(
		    "    rt[%u] slot=%u mask=0x%x blend=%d->%d src=%u dst=%u fn=%u sep=%d asrc=%u adst=%u map=0x%02x alpha_src=%u",
		    i, slot, static_params.color_mask[slot], bc.enable && !rt.info.blend_bypass ? 1 : 0,
		    static_params.blend_enable[slot] ? 1 : 0, bc.color_srcblend, bc.color_destblend,
		    bc.color_comb_fcn, bc.separate_alpha_blend ? 1 : 0, bc.alpha_srcblend, bc.alpha_destblend,
		    colors[i].export_mapping.packed, static_cast<uint32_t>(alpha_source));
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = ImageViewOps::DepthAspectMask(depth.desc.view_info.format);
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	if (ps_active && depth.depth_test_enable && ps_input_info->ps_execute_on_noop) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 16) {
			LOGF("Pipeline: temporary: accepting EXEC_ON_NOOP with depth test enabled\n");
		}
	}

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = topology;
	static_params.primitive_restart_enable = primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info->ps_sample_shading;
	if (static_params.sample_shading_enable && !m_graphics.sample_rate_shading_enabled) {
		EXIT("Pipeline: sample-rate shading is required but unsupported by the host\n");
	}
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	// Cull mode and front face are dynamic state (UpdateGraphicsDynamicState); the polygon mode
	// still depends on which faces are culled.
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static Common::DebugFlags::CachedValue no_cull("debug.capy.no_cull", 0);
	const bool cull_back  = !rect_list && mc.cull_back && no_cull.Get() == 0;
	const bool cull_front = !rect_list && mc.cull_front && no_cull.Get() == 0;
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	std::memcpy(static_params.vs_scaled_images, &vs_scaled_images, sizeof(vs_scaled_images));
	std::memcpy(static_params.ps_scaled_images, &ps_scaled_images, sizeof(ps_scaled_images));
	static_params.polygon_mode = ResolvePolygonMode(mc, cull_front, cull_back);
	if (!m_graphics.fill_mode_non_solid_enabled) {
		// Wireframe and point fill need fillModeNonSolid (missing on Mali); draw solid instead.
		static_params.polygon_mode = vk::PolygonMode::eFill;
	}

	if (vs_input_info.stage.program->stage != ShaderType::Mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			};
		}
	}

	if (auto iter = m_graphics_pipelines.find(key); iter != m_graphics_pipelines.end()) {
		return iter->second.get();
	}
	if (auto pending = m_pending_pipelines.find(key); pending != m_pending_pipelines.end()) {
		auto job = pending->second;
		if (!job->done.load(std::memory_order_acquire)) {
			if (!allow_async) {
				// A draw that cannot be skipped needs it now: wait for the worker.
				std::unique_lock lock(m_async_mutex);
				m_async_available.wait(lock, [&] { return job->done.load(std::memory_order_acquire); });
			} else {
				return nullptr;
			}
		}
		EXIT_NOT_IMPLEMENTED(job->pipeline->pipeline == nullptr || job->pipeline->pipeline_layout == nullptr);
		auto [iter, inserted] = m_graphics_pipelines.emplace(pending->first, std::move(job->pipeline));
		EXIT_IF(!inserted);
		m_pending_pipelines.erase(pending);
		return iter->second.get();
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(*ps_input_info);
		}
		LOGF("PipelineTrace: shader modules VS=%" PRIu64 " module=%p PS=%" PRIu64 " module=%p\n",
		     vs_id, static_cast<void*>(vertex_program.module), ps_id,
		     static_cast<void*>(pixel_program.module));
	}

#if defined(__ANDROID__)
	// `setprop debug.capy.pipeline_log 1`: every 2 s log how many graphics pipelines were
	// created and the shaders and vertex layout of the last one (tag CapyPS5-Pipeline).
	static Common::DebugFlags::CachedValue pipeline_log("debug.capy.pipeline_log", 0);
	if (pipeline_log.Get() != 0) {
		static uint32_t created     = 0;
		static auto     next_report = std::chrono::steady_clock::now();
		created++;
		std::string layout;
		for (uint32_t a = 0; a < key.vertex_input.attribute_count; a++) {
			layout += fmt::format(" a{}=b{}+{}", a, key.vertex_input.attributes[a].binding,
			                      key.vertex_input.attributes[a].offset);
		}
		for (uint32_t b = 0; b < key.vertex_input.binding_count; b++) {
			layout += fmt::format(" b{}s{}", b, key.vertex_input.bindings[b].stride);
		}
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Pipeline", "new vs=%llu ps=%llu topo=%u colors=%u%s",
		                    static_cast<unsigned long long>(vs_id), static_cast<unsigned long long>(ps_id),
		                    static_cast<uint32_t>(topology), rendering.color_count, layout.c_str());
		if (const auto now = std::chrono::steady_clock::now(); now >= next_report) {
			next_report = now + std::chrono::seconds(2);
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Pipeline", "---- %u graphics pipelines created, %zu cached",
			                    created, m_graphics_pipelines.size());
			created = 0;
		}
	}
#endif
	// `setprop debug.capy.async_pipelines 0` compiles every pipeline on the GPU thread.
	static Common::DebugFlags::CachedValue async_pipelines("debug.capy.async_pipelines", 1);
	if (allow_async && async_pipelines.Get() != 0 && !m_async_workers.empty()) {
		auto job          = std::make_shared<AsyncCompile>();
		job->rendering    = rendering;
		job->vertex_input = key.vertex_input;
		job->vertex_info.assign(vertex_info.begin(), vertex_info.end());
		job->has_pixel = ps_input_info != nullptr;
		if (job->has_pixel) {
			job->pixel_info = *ps_input_info;
		}
		job->programs      = programs;
		job->static_params = static_params;
		m_pipelines_since_save++;
		m_pending_pipelines.emplace(std::move(key), job);
		{
			std::lock_guard lock(m_async_mutex);
			m_async_queue.push_back(std::move(job));
		}
		m_async_available.notify_all();
		return nullptr;
	}

	auto cached = std::make_unique<Pipeline>();
	LogPipelineTrace("CreatePipelineInternal begin", vs_id, ps_id);
	m_pipelines_since_save++;
	CreatePipelineInternal(m_graphics, *cached, rendering, key.vertex_input, vertex_info,
	                       ps_input_info, programs, static_params, m_driver_cache);
	LogPipelineTrace("CreatePipelineInternal done", vs_id, ps_id);

	EXIT_NOT_IMPLEMENTED(cached->pipeline == nullptr);
	EXIT_NOT_IMPLEMENTED(cached->pipeline_layout == nullptr);

	auto [iter, inserted] = m_graphics_pipelines.emplace(std::move(key), std::move(cached));
	EXIT_IF(!inserted);

	return iter->second.get();
}

void PipelineCache::AsyncWorker() {
#if defined(__ANDROID__) || defined(__linux__)
	pthread_setname_np(pthread_self(), "CapyPipeline");
#endif
	for (;;) {
		std::shared_ptr<AsyncCompile> job;
		{
			std::unique_lock lock(m_async_mutex);
			m_async_available.wait(lock, [this] { return m_async_stop || !m_async_queue.empty(); });
			if (m_async_stop) {
				return;
			}
			job = std::move(m_async_queue.front());
			m_async_queue.pop_front();
		}
		auto pipeline = std::make_unique<Pipeline>();
		CreatePipelineInternal(m_graphics, *pipeline, job->rendering, job->vertex_input, job->vertex_info,
		                       job->has_pixel ? &job->pixel_info : nullptr, job->programs, job->static_params,
		                       m_driver_cache);
		job->pipeline = std::move(pipeline);
		{
			std::lock_guard lock(m_async_mutex);
			job->done.store(true, std::memory_order_release);
		}
		m_async_available.notify_all();
	}
}

PipelineCache::Pipeline&
PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info,
                                  const ShaderProgram&          compute_program,
                                  uint32_t                      scaled_images) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	EXIT_IF(!compute_program || compute_program.id >= (1ull << 32u));
	const auto key = compute_program.id << 32u | scaled_images;

	if (auto iter = m_compute_pipelines.find(key);
	    iter != m_compute_pipelines.end()) {
		return *iter->second;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

#if defined(__ANDROID__)
	{
		static std::atomic<uint32_t> created {0};
		const auto n = created.fetch_add(1) + 1;
		if (scaled_images != 0 || n % 50 == 0) {
			__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Compile", "compute pipeline #%u program=%llu scaled=0x%x", n,
			                    static_cast<unsigned long long>(compute_program.id), scaled_images);
		}
	}
#endif
	auto cached = std::make_unique<Pipeline>();
	m_pipelines_since_save++;
	const auto compile_begin = std::chrono::steady_clock::now();
	CreatePipelineInternal(m_graphics, *cached, input_info.stage, compute_program.module,
	                       m_driver_cache, scaled_images);
#if defined(__ANDROID__)
	// Driver compiles run on the GPU thread: report the slow ones (the stock Adreno compiler can
	// take seconds per big compute shader).
	if (const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                        std::chrono::steady_clock::now() - compile_begin)
	                        .count();
	    ms >= 500) {
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Compile",
		                    "slow compute pipeline: %lld ms, shader 0x%016llx, program=%llu",
		                    static_cast<long long>(ms),
		                    static_cast<unsigned long long>(
		                        input_info.stage.program != nullptr ? input_info.stage.program->shader_hash
		                                                            : 0),
		                    static_cast<unsigned long long>(compute_program.id));
	}
#endif

	if (cached->pipeline == nullptr) {
		// Kept as a null entry so the dispatch is skipped instead of recompiled every time (Born
		// of Bread: Adreno "Failed to link shaders").
#if defined(__ANDROID__)
		__android_log_print(ANDROID_LOG_ERROR, "CapyPS5-Compile",
		                    "compute pipeline rejected by the driver: program=%llu lds=%u dwords (storage %d) threads=%ux%ux%u",
		                    static_cast<unsigned long long>(compute_program.id),
		                    input_info.lds_size_dwords, input_info.lds_storage ? 1 : 0, input_info.threads_num[0], input_info.threads_num[1],
		                    input_info.threads_num[2]);
#endif
	}
	EXIT_NOT_IMPLEMENTED(cached->pipeline_layout == nullptr);

	auto [iter, inserted] = m_compute_pipelines.emplace(key, std::move(cached));
	EXIT_IF(!inserted);

	return *iter->second;
}

PipelineCache::Pipeline&
PipelineCache::GetMeshComputePipeline(const ShaderVertexInputInfo& input_info,
                                      const ShaderProgram&         mesh_program,
                                      uint32_t                     scaled_images) {
	EXIT_IF(!mesh_program || !input_info.stage || !input_info.stage.program->mesh_compute ||
	        mesh_program.id >= (1ull << 32u));
	// Program ids are unique across stages, so mesh programs share the compute pipeline map.
	const auto key = mesh_program.id << 32u | scaled_images;
	if (auto iter = m_compute_pipelines.find(key); iter != m_compute_pipelines.end()) {
		return *iter->second;
	}
	auto cached = std::make_unique<Pipeline>();
	m_pipelines_since_save++;
	CreatePipelineInternal(m_graphics, *cached, input_info.stage, mesh_program.module,
	                       m_driver_cache, scaled_images);
	auto [iter, inserted] = m_compute_pipelines.emplace(key, std::move(cached));
	EXIT_IF(!inserted);
	return *iter->second;
}
} // namespace Libs::Graphics
