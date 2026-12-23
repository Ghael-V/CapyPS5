// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/shader/shader.h"

#include "common/assert.h"
#include "common/debugFlags.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/shaderCompiler.h"
#include "graphics/shader/shaderVertexMetadata.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#if defined(__ANDROID__)
#include <android/log.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <xxhash.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef min
#undef max
#endif

namespace Libs::Graphics {

struct ShaderMapEntry {
	ShaderMappedData data;
	uint64_t hash;
};

static std::unique_ptr<std::unordered_map<uint64_t, ShaderMapEntry>> g_shader_map;
static std::mutex                                                      g_shader_map_mutex;
static std::unordered_map<uint64_t, ShaderTessellationInputInfo>       g_tess_layouts;
static std::mutex                                                      g_tess_layouts_mutex;

void ShaderInit() {
	EXIT_IF(g_shader_map != nullptr);

	g_shader_map = std::make_unique<std::unordered_map<uint64_t, ShaderMapEntry>>();
}

void ShaderMapUserData(uint64_t addr, const ShaderMappedData& data) {
	EXIT_IF(g_shader_map == nullptr);

	if (addr == 0 || data.code_size_bytes == 0 || data.code_size_bytes % sizeof(uint32_t) != 0) {
		EXIT("ShaderMapUserData shader=0x%016" PRIx64 " has invalid AGC shader_size=0x%08" PRIx32 "\n",
		     addr, data.code_size_bytes);
	}
	const auto hash = XXH3_64bits(reinterpret_cast<const void*>(addr), data.code_size_bytes);
	std::scoped_lock lock(g_shader_map_mutex);
	(*g_shader_map)[addr] = {data, hash};
	LOGF_COLOR(Log::Color::Cyan, "[ShaderMapUserData] registered addr=0x%016" PRIx64 " type=%d size=0x%x hash=0x%016" PRIx64 "\n",
	           addr, static_cast<int>(data.type), data.code_size_bytes, hash);
}

uint32_t ShaderCodeWords(uint64_t addr) {
	if (g_shader_map == nullptr) {
		return 0;
	}
	std::scoped_lock lock(g_shader_map_mutex);
	const auto iter = g_shader_map->find(addr);
	return iter != g_shader_map->end() ? iter->second.data.code_size_bytes / sizeof(uint32_t) : 0;
}

uint32_t Gfx7ShaderCodeWords(uint64_t addr) {
	if (addr == 0 || (addr & 3u) != 0) {
		return 0;
	}
	constexpr uint64_t                  Limit = 256u * 1024u;
	std::array<uint32_t, 1024>          block {};
	constexpr uint64_t                  Step  = (block.size() - 1u) * sizeof(uint32_t);
	for (uint64_t offset = 0; offset < Limit; offset += Step) {
		if (!LibKernel::Memory::ReadGuestMemory(addr + offset, block.data(), sizeof(block))) {
			return 0;
		}
		for (size_t i = 0; i + 1u < block.size(); i++) {
			// "OrbShdr": 'O' 'r' 'b' 'S', then 'h' 'd' 'r'.
			if (block[i] == 0x5362724fu && (block[i + 1u] & 0x00ffffffu) == 0x00726468u) {
				return static_cast<uint32_t>(offset / sizeof(uint32_t) + i);
			}
		}
	}
	return 0;
}

static ShaderMapEntry ShaderGetMappedData(uint64_t addr, const char* label);

// The draw prefetch's lookups: they use what the GPU thread found already and fail, instead of
// scanning, decoding or stopping, on anything else.
static thread_local bool t_prefetch_lookup = false;
static thread_local bool t_prefetch_failed = false;

void ShaderBeginPrefetchLookup() {
	t_prefetch_lookup = true;
	t_prefetch_failed = false;
}

bool ShaderEndPrefetchLookup() {
	t_prefetch_lookup = false;
	return !t_prefetch_failed;
}

bool ShaderPrefetchLookupFailed() {
	return t_prefetch_lookup && t_prefetch_failed;
}

static bool PrefetchLookupMiss() {
	if (!t_prefetch_lookup) {
		return false;
	}
	t_prefetch_failed = true;
	return true;
}

// Whether the Gnm "OrbShdr" footer still ends a PS4 shader recorded as `size` bytes at `addr`.
// Games load new shaders over freed ones (Sackboy does between levels): a recorded size is stale
// once another shader sits there, and decoding with it stops before that shader's S_ENDPGM.
static bool Gfx7ShaderSizeCurrent(uint64_t addr, uint32_t size) {
	std::array<uint32_t, 2> footer {};
	return LibKernel::Memory::ReadGuestMemory(addr + size, footer.data(), sizeof(footer)) &&
	       footer[0] == 0x5362724fu && (footer[1] & 0x00ffffffu) == 0x00726468u;
}

void ShaderDebugDisassembleGfx7(uint64_t addr, const char* stage) {
#if defined(__ANDROID__)
	namespace Decoder = ShaderRecompiler::Decoder;
	if (Decoder::GetGuestIsa() != Decoder::GuestIsa::Gfx7 || addr == 0) {
		return;
	}
	static Common::DebugFlags::CachedValue enabled("debug.capy.gfx7_disasm", 0);
	// `setprop debug.capy.gfx7_disasm_hash 0x<hash>`: disassemble only the shader with that hash
	// (the CapyPS5-Compile/CapyPS5-Loops one); addresses change between runs, hashes do not.
	static Common::DebugFlags::CachedValue only_hash("debug.capy.gfx7_disasm_hash", 0);
	// `debug.capy.gfx7_disasm_addr 0x<address>`: disassemble the shader at that guest address.
	static Common::DebugFlags::CachedValue only_addr("debug.capy.gfx7_disasm_addr", 0);
	if (only_addr.Get() != 0 && static_cast<uint64_t>(only_addr.Get()) != addr) {
		return;
	}
	if (enabled.Get() == 0 && only_hash.Get() == 0 && only_addr.Get() == 0) {
		return;
	}
	if (only_hash.Get() != 0) {
		// Hashes past INT64_MAX do not fit the property: a value below 2^32 matches the low half.
		const auto wanted = static_cast<uint64_t>(only_hash.Get());
		const auto hash   = ShaderGetMappedData(addr, "gfx7 disasm:").hash;
		if (hash != wanted && (wanted > 0xffffffffull || (hash & 0xffffffffull) != wanted)) {
			return;
		}
	}
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> seen;
	{
		std::scoped_lock lock(mutex);
		if (seen.size() >= 256 || !seen.insert(addr).second) {
			return;
		}
	}
	const auto words = Gfx7ShaderCodeWords(addr);
	__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gfx7", "%s 0x%llx: %u dwords", stage,
	                    static_cast<unsigned long long>(addr), words);
	if (words == 0) {
		return;
	}
	const std::span<const uint32_t> code {reinterpret_cast<const uint32_t*>(addr), words};
	Decoder::Program                program;
	program.code = code;
	for (uint32_t word = 0; word < words;) {
		auto& inst = program.instructions.emplace_back();
		Decoder::DecodeInstruction(code, word, inst);
		word += std::max<uint32_t>(inst.word_count, 1u);
		if (inst.opcode == Decoder::Opcode::S_ENDPGM) {
			break;
		}
	}
	const auto text = Decoder::ProgramToString(program);
	size_t     start = 0;
	while (start < text.size()) {
		const auto end = text.find('\n', start);
		__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gfx7", "  %s| %s", stage,
		                    text.substr(start, end == std::string::npos ? std::string::npos : end - start).c_str());
		if (end == std::string::npos) {
			break;
		}
		start = end + 1u;
	}
#else
	(void)addr;
	(void)stage;
#endif
}

// ShaderGetMappedData's exact and range matches, without changing the map.
static bool ShaderAddressKnownLocked(uint64_t addr, bool gfx7) {
	if (addr == 0) {
		return false;
	}
	// A registered address is known even when its size may be stale: the lookup refreshes it.
	if (g_shader_map->contains(addr)) {
		return true;
	}
	for (const auto& [k, v] : *g_shader_map) {
		if (addr >= k && addr < k + v.data.code_size_bytes &&
		    (!gfx7 || Gfx7ShaderSizeCurrent(k, v.data.code_size_bytes))) {
			return true;
		}
	}
	return false;
}

bool ShaderDrawProgramsKnown(const HW::VertexShaderInfo& vs, const HW::PixelShaderInfo& ps,
                             const HW::Context& context, bool tess_active, bool ps_active) {
	if (g_shader_map == nullptr) {
		return false;
	}
	const bool gfx7   = ShaderRecompiler::Decoder::GetGuestIsa() == ShaderRecompiler::Decoder::GuestIsa::Gfx7;
	const auto stages = context.GetShaderStages();
	std::scoped_lock lock(g_shader_map_mutex);
	const auto known = [&](uint64_t addr) { return ShaderAddressKnownLocked(addr, gfx7); };
	if (ps_active && !known(ps.ps_regs.data_addr)) {
		return false;
	}
	if (tess_active) {
		return (stages & 0x4u) != 0 && (stages & 0x20u) == 0 && vs.hs_regs.user_data_addr != 0 &&
		       known(vs.ls_regs.data_addr) && known(vs.hs_regs.data_addr) && known(vs.es_regs.data_addr);
	}
	if (gfx7) {
		// A legacy GS pipeline reads ES, GS and the copy VS; the VS alone otherwise.
		return known(vs.vs_regs.data_addr) &&
		       ((stages & 0x20u) == 0 || (known(vs.es_regs.data_addr) && known(vs.gs_regs.data_addr)));
	}
	return known(vs.es_regs.data_addr);
}

static ShaderMapEntry ShaderGetMappedData(uint64_t addr, const char* label) {
	EXIT_IF(g_shader_map == nullptr);

	std::scoped_lock lock(g_shader_map_mutex);

	const bool gfx7 = ShaderRecompiler::Decoder::GetGuestIsa() == ShaderRecompiler::Decoder::GuestIsa::Gfx7;
	if (auto iter = g_shader_map->find(addr); iter != g_shader_map->end() && gfx7 && !t_prefetch_lookup &&
	                                          !Gfx7ShaderSizeCurrent(addr, iter->second.data.code_size_bytes)) {
		// Only a shader that has a footer elsewhere now is stale; one never found with a footer
		// keeps its scanned size.
		const auto words = Gfx7ShaderCodeWords(addr);
		if (words != 0 && uint64_t {words} * sizeof(uint32_t) != iter->second.data.code_size_bytes) {
			g_shader_map->erase(iter);
		}
	}
	if (auto iter = g_shader_map->find(addr); iter != g_shader_map->end()) {
		static Common::DebugFlags::CachedValue loop_log("debug.capy.loop_log", 0);
		if (loop_log.Get() != 0) {
			Common::DebugFlags::NoteOnce("CapyPS5-Loops", addr, "shader 0x%llx hash 0x%016llx",
			                             static_cast<unsigned long long>(addr),
			                             static_cast<unsigned long long>(iter->second.hash));
		}
		return iter->second;
	}

	// 1. Check range match: addr falls inside [k, k + code_size_bytes)
	for (const auto& [k, v] : *g_shader_map) {
		if (addr >= k && addr < k + v.data.code_size_bytes &&
		    (!gfx7 || Gfx7ShaderSizeCurrent(k, v.data.code_size_bytes))) {
			const auto offset = addr - k;
			const auto remaining_size = v.data.code_size_bytes - static_cast<uint32_t>(offset);
			auto sub_data = v.data;
			sub_data.code_size_bytes = remaining_size;
			const auto sub_hash = XXH3_64bits(reinterpret_cast<const void*>(addr), remaining_size);
			LOGF_COLOR(Log::Color::Green, "%s resolved shader=0x%016" PRIx64 " within [0x%016" PRIx64 ", +0x%x], offset=0x%" PRIx64 ", rem_size=0x%x\n",
			           label, addr, k, v.data.code_size_bytes, offset, remaining_size);
			(*g_shader_map)[addr] = {sub_data, sub_hash};
			return {sub_data, sub_hash};
		}
	}

	// Do not match by aligned base or low address bits: both can return a different shader,
	// which renders garbage instead of failing visibly.
	if (PrefetchLookupMiss()) {
		return {};
	}

	LOGF_COLOR(Log::Color::Red, "%s shader=0x%016" PRIx64 " is missing from ShaderMap (entries=%zu):\n",
	           label, addr, g_shader_map->size());
	for (const auto& [k, v] : *g_shader_map) {
		LOGF_COLOR(Log::Color::Yellow, "  entry: base=0x%016" PRIx64 " end=0x%016" PRIx64 " size=0x%x type=%d\n",
		           k, k + v.data.code_size_bytes, v.data.code_size_bytes, static_cast<int>(v.data.type));
	}

	if (addr == 0) {
		EXIT("%s shader addr is 0\n", label);
		return {};
	}

	LOGF_COLOR(Log::Color::Magenta, "%s inspecting addr=0x%016" PRIx64 ":\n", label, addr);
	const auto* ptr = reinterpret_cast<const uint32_t*>(addr);
	LOGF_COLOR(Log::Color::Magenta, "  at addr: 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x\n",
	           ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], ptr[5], ptr[6], ptr[7]);

	constexpr uint32_t max_scan_words = 4096;

	Prospero::ShaderBinaryType type = Prospero::ShaderBinaryType::kGs;
	if (std::strstr(label, "PS") != nullptr) {
		type = Prospero::ShaderBinaryType::kPs;
	} else if (std::strstr(label, "CS") != nullptr) {
		type = Prospero::ShaderBinaryType::kCs;
	} else if (std::strstr(label, "HS") != nullptr) {
		type = Prospero::ShaderBinaryType::kHs;
	} else if (std::strstr(label, "LS") != nullptr) {
		type = Prospero::ShaderBinaryType::kHsFront;
	} else {
		// VS, GS, TES
		type = Prospero::ShaderBinaryType::kGs;
	}

	uint32_t words = 0;
	uint32_t last_endpgm = 0;
	if (ShaderRecompiler::Decoder::GetGuestIsa() == ShaderRecompiler::Decoder::GuestIsa::Gfx7) {
		words = Gfx7ShaderCodeWords(addr);
	}
	for (uint32_t i = 0; words == 0 && i < max_scan_words; ++i) {
		if ((ptr[i] & 0xFFFF0000u) == 0xBF810000u) { // s_endpgm
			last_endpgm = i + 1;
			bool is_padding = true;
			for (uint32_t p = i + 1; p < std::min(i + 16, max_scan_words); ++p) {
				if (ptr[p] != 0 && ptr[p] != 0xbf800000u) {
					is_padding = false;
					break;
				}
			}
			if (is_padding) {
				words = i + 1;
				while (words % 16 != 0 && words < max_scan_words) words++;
				break;
			}
		}
	}
	if (words == 0) {
		if (last_endpgm != 0) {
			words = last_endpgm;
			while (words % 16 != 0 && words < max_scan_words) words++;
		} else {
			words = std::min(max_scan_words, 1024u);
		}
	}

	ShaderMappedData synth_data {};
	synth_data.type                = type;
	synth_data.code_size_bytes     = words * sizeof(uint32_t);
	synth_data.user_data           = nullptr;
	synth_data.input_semantics     = nullptr;
	synth_data.num_input_semantics = 0;
	synth_data.scratch_size_dwords = 0;

	const auto hash = XXH3_64bits(reinterpret_cast<const void*>(addr), synth_data.code_size_bytes);
	ShaderMapEntry entry = {synth_data, hash};
	(*g_shader_map)[addr] = entry;
	LOGF_COLOR(Log::Color::Cyan, "%s [Synthesized] shader mapped at 0x%016" PRIx64 " type=%d size=0x%x hash=0x%016" PRIx64 "\n",
	           label, addr, static_cast<int>(synth_data.type), synth_data.code_size_bytes, hash);
	return entry;
}

static std::function<bool(uint64_t, uint64_t)> g_code_sync;

void ShaderSetCodeSync(std::function<bool(uint64_t, uint64_t)> sync) {
	g_code_sync = std::move(sync);
}

static ShaderParams GetShaderParams(uint64_t shader_addr, uint64_t hash,
	                                std::span<const uint32_t> user_data,
	                                const ShaderMappedData& data, uint32_t user_data_base = 0) {
	const auto code_words = data.code_size_bytes / sizeof(uint32_t);
	if (g_code_sync && g_code_sync(shader_addr, data.code_size_bytes)) {
		hash = XXH3_64bits(reinterpret_cast<const void*>(shader_addr), data.code_size_bytes);
		std::scoped_lock lock(g_shader_map_mutex);
		if (const auto iter = g_shader_map->find(shader_addr); iter != g_shader_map->end()) {
			iter->second.hash = hash;
		}
	}
	const auto code = std::span {reinterpret_cast<const uint32_t*>(shader_addr), code_words};
	ShaderParams params {
	    .code            = code,
	    .user_data_count = static_cast<uint32_t>(user_data.size()) + user_data_base,
	    .hash            = hash,
	};
	EXIT_IF(user_data.size() > HW::UserSgprInfo::SGPRS_MAX ||
	        params.user_data_count > params.user_data.size());
	std::copy(user_data.begin(), user_data.end(), params.user_data.begin() + user_data_base);
	return params;
}

#if 0
// Kept as disabled debugging guards for investigating unusual stage register state.
static void vs_check(const HW::VertexShaderInfo& vs, const HW::ShaderRegisters& sh) {
	const auto is_zero_or_wave64_subgroup = [](uint32_t value) {
		return value == 0 || value <= 0x40;
	};
	const auto is_known_gs_out_prim_type = [](uint32_t value) {
		switch (static_cast<Prospero::GsOutputPrimitiveType>(value)) {
			case Prospero::GsOutputPrimitiveType::kPoints:
			case Prospero::GsOutputPrimitiveType::kLines:
			case Prospero::GsOutputPrimitiveType::kTriangles:
			case Prospero::GsOutputPrimitiveType::k2dRectangle:
			case Prospero::GsOutputPrimitiveType::kRectList: return true;
		}

		return false;
	};
	const bool ps5_ngg_passthrough_triangle_path =
	    vs.es_regs.data_addr != 0 && vs.gs_regs.data_addr == vs.es_regs.data_addr &&
	    sh.m_geNggSubgrpCntl == 0x00000001 && sh.m_vgtGsMaxVertOut == 0x00000003 &&
	    sh.m_vgtGsOutPrimType == 0x00000002 && sh.m_geMaxOutputPerSubgroup <= 0x000000c0;

	if (vs.es_regs.data_addr != 0 || vs.gs_regs.data_addr != 0) {
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.priority != 0);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.float_mode != 192);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.dx10_clamp != true);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.debug_mode != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.ieee_mode != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.cu_group_enable != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.require_forward_progress != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.threadgroup_configuration != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.gs_vgpr_component_count != 3);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc1.fp16_overflow != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc2.scratch_en != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc2.offchip_lds != false);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc2.es_vgpr_component_count != 3);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc2.lds_size != 0);
		EXIT_NOT_IMPLEMENTED(vs.gs_regs.rsrc2.shared_vgprs != 0);
	}

	for (uint32_t value = sh.m_spiShaderPosFormat; value != 0; value >>= 4u) {
		EXIT_NOT_IMPLEMENTED((value & 0xfu) != 0 && (value & 0xfu) != 0x4u);
	}
	if (sh.m_paClVsOutCntl != 0x00000000) {
		static bool logged = false;
		if (!logged) {
			LOGF("\t temporary: accepting PA_CL_VS_OUT_CNTL = 0x%08" PRIx32 "\n",
			     sh.m_paClVsOutCntl);
			logged = true;
		}
	}

	EXIT_NOT_IMPLEMENTED(sh.m_spiShaderIdxFormat != 0x00000000 &&
	                     sh.m_spiShaderIdxFormat != 0x00000001);
	EXIT_NOT_IMPLEMENTED(sh.m_geNggSubgrpCntl != 0x00000000 && sh.m_geNggSubgrpCntl != 0x00000001);
	EXIT_NOT_IMPLEMENTED(sh.m_vgtGsInstanceCnt != 0x00000000);
	EXIT_NOT_IMPLEMENTED(!is_zero_or_wave64_subgroup(sh.GetEsVertsPerSubgrp()));
	EXIT_NOT_IMPLEMENTED(!is_zero_or_wave64_subgroup(sh.GetGsPrimsPerSubgrp()));
	EXIT_NOT_IMPLEMENTED(!is_zero_or_wave64_subgroup(sh.GetGsInstPrimsInSubgrp()));
	EXIT_NOT_IMPLEMENTED(!is_zero_or_wave64_subgroup(sh.m_geMaxOutputPerSubgroup) &&
	                     !ps5_ngg_passthrough_triangle_path);
	EXIT_NOT_IMPLEMENTED(sh.m_vgtEsgsRingItemsize != 0x00000000 &&
	                     sh.m_vgtEsgsRingItemsize != 0x00000004);
	EXIT_NOT_IMPLEMENTED(sh.m_vgtGsMaxVertOut != 0x00000000 && !ps5_ngg_passthrough_triangle_path);
	EXIT_NOT_IMPLEMENTED(!is_known_gs_out_prim_type(sh.m_vgtGsOutPrimType));
}

static void ps_check(const HW::PsStageRegisters& ps, const HW::ShaderRegisters& sh) {
	if (sh.target_output_mode[0] != 0 && sh.target_output_mode[0] != 2 &&
	    sh.target_output_mode[0] != 4 && sh.target_output_mode[0] != 5 &&
	    sh.target_output_mode[0] != 7 && sh.target_output_mode[0] != 9) {
		EXIT("Not implemented (sh.target_output_mode[0] != 0 && sh.target_output_mode[0] != 2 && "
		     "sh.target_output_mode[0] != 4 && sh.target_output_mode[0] != 5 && "
		     "sh.target_output_mode[0] != 7 && sh.target_output_mode[0] != 9)\n");
	}
	EXIT_NOT_IMPLEMENTED(sh.db_shader_control.conservative_z_export_value != 0x00000000);
	EXIT_NOT_IMPLEMENTED(sh.db_shader_control.shader_z_behavior != 0x00000001 &&
	                     sh.db_shader_control.shader_z_behavior != 0x00000000);
	// EXIT_NOT_IMPLEMENTED(ps.shader_kill_enable != false);
	// EXIT_NOT_IMPLEMENTED(ps.shader_execute_on_noop != false);
	// EXIT_NOT_IMPLEMENTED(ps.m_spiShaderPgmRsrc1Ps != 0x002c0000);
	// EXIT_NOT_IMPLEMENTED(ps.m_spiShaderPgmRsrc2Ps != 0x00000000);
	// EXIT_NOT_IMPLEMENTED(ps.vgprs != 0x00 && ps.vgprs != 0x01);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.priority != 0);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.float_mode != 192);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.dx10_clamp != true);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.debug_mode != false);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.ieee_mode != false);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.cu_group_disable != false);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.require_forward_progress != false);
	EXIT_NOT_IMPLEMENTED(ps.rsrc1.fp16_overflow != false);
	EXIT_NOT_IMPLEMENTED(ps.rsrc2.scratch_en != false);
	// EXIT_NOT_IMPLEMENTED(ps.user_sgpr != 0 && ps.user_sgpr != 4 && ps.user_sgpr != 12);
	EXIT_NOT_IMPLEMENTED(ps.rsrc2.wave_cnt_en != false);
	if (ps.rsrc2.extra_lds_size != 0) {
		static std::atomic_uint log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("\t PS extra LDS reservation = 0x%02" PRIx8 ", continuing\n",
			     ps.rsrc2.extra_lds_size);
		}
	}
	EXIT_NOT_IMPLEMENTED(ps.rsrc2.raster_ordered_shading != 0);
	EXIT_NOT_IMPLEMENTED(ps.rsrc2.shared_vgprs != 0);

	if (sh.shader_z_format != 0x00000000 && sh.shader_z_format != 0x00000001 &&
	    !sh.db_shader_control.shader_z_export_enable) {
		static std::atomic_uint log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("\t shader_z_format = 0x%08" PRIx32
			     " with z export disabled, ignoring depth export format\n",
			     sh.shader_z_format);
		}
	}
	EXIT_NOT_IMPLEMENTED(sh.db_shader_control.shader_z_export_enable &&
	                     sh.shader_z_format != 0x00000000 && sh.shader_z_format != 0x00000001);
	constexpr uint32_t ps_input_linear_center = 0x00000020u;
	constexpr uint32_t ps_input_pos_w         = 0x00000800u;
	constexpr uint32_t ps_input_front_face    = 0x00001000u;
	constexpr uint32_t supported_ps_input_bits =
	    0x00000702u | ps_input_linear_center | ps_input_pos_w | ps_input_front_face;
	EXIT_NOT_IMPLEMENTED((sh.ps_input_ena & ~supported_ps_input_bits) != 0);
	EXIT_NOT_IMPLEMENTED((sh.ps_input_addr & ~supported_ps_input_bits) != 0);
	EXIT_NOT_IMPLEMENTED((sh.ps_input_ena & ~sh.ps_input_addr) != 0);
	// EXIT_NOT_IMPLEMENTED(ps.m_spiPsInControl != 0x00000000);
	constexpr uint32_t baryc_persp_mask =
	    0x00000003u | 0x00000030u | 0x00000300u | 0x00003000u;
	constexpr uint32_t baryc_linear_mask = 0x00030000u | 0x00300000u | 0x03000000u;
	constexpr uint32_t baryc_known_mask  = baryc_persp_mask | baryc_linear_mask;
	EXIT_NOT_IMPLEMENTED((sh.baryc_cntl & ~baryc_known_mask) != 0);
	EXIT_NOT_IMPLEMENTED((sh.baryc_cntl & baryc_persp_mask) != 0);
	if ((sh.ps_input_ena & ps_input_linear_center) == 0 && (sh.baryc_cntl & baryc_linear_mask) != 0) {
		static std::atomic_uint log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("\t ignoring inactive linear SPI_BARYC_CNTL bits: 0x%08" PRIx32 "\n",
			     sh.baryc_cntl & baryc_linear_mask);
		}
	} else {
		EXIT_NOT_IMPLEMENTED((sh.baryc_cntl & baryc_linear_mask) != 0x00000000 &&
		                     (sh.baryc_cntl & baryc_linear_mask) != 0x01000000);
	}
	if ((sh.m_cbShaderMask & 0x0000000f) != 0x0000000f) {
		static bool logged = false;
		if (!logged) {
			LOGF("\t temporary: accepting partial CB_SHADER_MASK = 0x%08" PRIx32 "\n",
			     sh.m_cbShaderMask);
			logged = true;
		}
	}
	if ((sh.m_cbShaderMask & ~0x0000000fu) != 0) {
		static bool logged = false;
		if (!logged) {
			LOGF("\t temporary: ignoring extra CB_SHADER_MASK MRT bits: 0x%08" PRIx32 "\n",
			     sh.m_cbShaderMask);
			logged = true;
		}
	}

	if (sh.db_shader_control.other_bits != 0x00000000) {
		static std::atomic_uint log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("\t temporary: ignoring unsupported DB_SHADER_CONTROL bits 0x%08" PRIx32 "\n",
			     sh.db_shader_control.other_bits);
		}
	}
	EXIT_NOT_IMPLEMENTED(sh.m_paScShaderControl != 0x00000000);
}

static void cs_check(const HW::CsStageRegisters& cs, const HW::ShaderRegisters& /*sh*/) {
	// EXIT_NOT_IMPLEMENTED(cs.num_thread_x != 0x00000040);
	// EXIT_NOT_IMPLEMENTED(cs.num_thread_y != 0x00000001);
	// EXIT_NOT_IMPLEMENTED(cs.num_thread_z != 0x00000001);
	// EXIT_NOT_IMPLEMENTED(cs.vgprs != 0x00 && cs.vgprs != 0x01);
	EXIT_NOT_IMPLEMENTED(cs.priority != 0x00);
	EXIT_NOT_IMPLEMENTED(cs.debug_mode != false);
	EXIT_NOT_IMPLEMENTED(cs.require_forward_progress != false);
	EXIT_NOT_IMPLEMENTED(cs.shared_vgprs != 0x00);
	EXIT_NOT_IMPLEMENTED(cs.scratch_en != 0x00);
	// EXIT_NOT_IMPLEMENTED(cs.user_sgpr != 0x0c);
	if (cs.tgid_x_en == 0x00) {
		static bool logged = false;
		if (!logged) {
			LOGF("\t temporary: compute shader has TGID X disabled\n");
			logged = true;
		}
	} else {
		EXIT_NOT_IMPLEMENTED(cs.tgid_x_en != 0x01);
	}
	// EXIT_NOT_IMPLEMENTED(cs.tgid_y_en != 0x00);
	// EXIT_NOT_IMPLEMENTED(cs.tgid_z_en != 0x00);
	EXIT_NOT_IMPLEMENTED(cs.tg_size_en != 0x00);
	EXIT_NOT_IMPLEMENTED(cs.tidig_comp_cnt > 2);

	//	EXIT_NOT_IMPLEMENTED(cs.m_computePgmRsrc1 != 0x002c0040);
	//	EXIT_NOT_IMPLEMENTED(cs.m_computePgmRsrc2 != 0x00000098);
	//	EXIT_NOT_IMPLEMENTED(cs.m_computeNumThreadX != 0x00000040);
	//	EXIT_NOT_IMPLEMENTED(cs.m_computeNumThreadY != 0x00000001);
	//	EXIT_NOT_IMPLEMENTED(cs.m_computeNumThreadZ != 0x00000001);
}
#endif

static void ShaderDetectBuffers(ShaderVertexInputInfo& info) {
	KYTY_PROFILER_FUNCTION();

	info.buffers_num = 0;

	for (int ri = 0; ri < info.resources_num; ri++) {
		const auto& r = info.resources[ri];

		auto& destination = info.resources_dst[ri];
		int bi = 0;
		for (; bi < info.buffers_num; bi++) {
			auto& b = info.buffers[bi];

			uint64_t stride = b.stride;

			if (stride == r.Stride() &&
			    b.fetch_index == destination.fetch_index) {
				uint64_t rbase   = r.Base48();
				uint64_t base    = std::min(rbase, b.addr);
				uint64_t offset1 = rbase - base;
				uint64_t offset2 = b.addr - base;

				if (offset1 < stride && offset2 < stride) {
					EXIT_NOT_IMPLEMENTED(b.num_records != r.NumRecords());
					b.addr = base;
					break;
				}
			}
		}

		if (bi == info.buffers_num) {
			EXIT_NOT_IMPLEMENTED(info.buffers_num >= ShaderVertexInputInfo::RES_MAX);
			info.buffers[bi] = {.addr = r.Base48(),
			                    .stride = r.Stride(),
			                    .num_records = r.NumRecords(),
			                    .fetch_index = destination.fetch_index};
			info.buffers_num++;
		}
		destination.buffer_index = bi;
	}
}

static void ShaderApplyAttribSemantics(ShaderVertexInputInfo&          info,
                                       std::span<const ShaderSemantic> input_semantics,
                                       uint64_t attrib_address, uint64_t buffer_address) {
	KYTY_PROFILER_FUNCTION();

	const bool debug_dump = Config::GraphicsDebugDumpEnabled();

	for (uint32_t i = 0; i < input_semantics.size(); i++) {
		const auto& in = input_semantics[i];

		EXIT_NOT_IMPLEMENTED(in.static_vb_index == 1 || in.static_attribute == 1);

		uint32_t reg  = in.hardware_mapping;
		uint32_t size = in.size_in_elements;

		uint32_t attrib = 0;
		LibKernel::Memory::CopyGuestMemory(attrib_address + in.semantic * sizeof(attrib), &attrib,
		                                   sizeof(attrib));
		if (debug_dump) {
			LOGF("reg = %u, size = %u, va[%u] = 0x%08" PRIx32 "\n", reg, size, i, attrib);
		}

		size_t   index       = attrib & 0x1fu;
		auto     format      = static_cast<Prospero::VertexAttribFormat>((attrib >> 5u) & 0x1ffu);
		uint32_t offset      = (attrib >> 14u) & 0xfffu;
		uint32_t fetch_index = (attrib >> 26u) & 0x1u;

		EXIT_NOT_IMPLEMENTED(index >= ShaderVertexInputInfo::RES_MAX);
		EXIT_NOT_IMPLEMENTED(info.resources_num >= ShaderVertexInputInfo::RES_MAX);

		auto& r           = info.resources[info.resources_num];
		auto& rd          = info.resources_dst[info.resources_num];
		rd.register_start = static_cast<int>(reg);
		rd.registers_num  = static_cast<int>(size);
		rd.attr_id        = static_cast<int>(in.semantic);
		rd.fetch_index    = fetch_index;
		LibKernel::Memory::CopyGuestMemory(buffer_address + index * sizeof(r.fields), r.fields,
		                                   sizeof(r.fields));
		EXIT_NOT_IMPLEMENTED(r.AddTid());
		EXIT_NOT_IMPLEMENTED(r.SwizzleEnabled());
		if (format != Prospero::VertexAttribFormat::kInvalid) {
			const auto                   format_raw    = static_cast<uint32_t>(format);
			const auto                   buffer_format = format_raw >> 2u;
			const auto                   channels      = (format_raw & 3u) + 1u;
			// AGC vertex formats encode the buffer format above the two channel-count bits.
			// The fetch prolog selects X001, XY01, XYZ1, or XYZW from that count.
			r.fields[3] = (r.fields[3] & ~((0x7fu << 12u) | 0xfffu)) |
			              (buffer_format << 12u) |
			              DstSel(4, channels > 1u ? 5u : 0u, channels > 2u ? 6u : 0u,
			                     channels > 3u ? 7u : 1u);
		}
		if (offset != 0) {
			r.UpdateAddress48(r.Base48() + offset);
		}

		info.resources_num++;
	}
}

static uint32_t ShaderCalcPsSystemInputBase(const HW::ShaderRegisters& regs) {
	constexpr uint32_t ps_input_persp_sample    = 0x00000001u;
	constexpr uint32_t ps_input_persp_center    = 0x00000002u;
	constexpr uint32_t ps_input_persp_centroid  = 0x00000004u;
	constexpr uint32_t ps_input_persp_pull      = 0x00000008u;
	constexpr uint32_t ps_input_linear_sample   = 0x00000010u;
	constexpr uint32_t ps_input_linear_center   = 0x00000020u;
	constexpr uint32_t ps_input_linear_centroid = 0x00000040u;
	constexpr uint32_t ps_input_line_stipple    = 0x00000080u;
	constexpr uint32_t ps_input_pos_xy          = 0x00000300u;
	constexpr uint32_t ps_input_pos_z           = 0x00000400u;
	constexpr uint32_t ps_input_pos_w           = 0x00000800u;
	constexpr uint32_t ps_input_front_face      = 0x00001000u;
	constexpr uint32_t ps_input_ancillary       = 0x00002000u;
	constexpr uint32_t ps_input_sample_coverage = 0x00004000u;
	constexpr uint32_t ps_input_pos_fixed_pt    = 0x00008000u;
	constexpr uint32_t supported_ps_input_bits =
	    ps_input_persp_sample | ps_input_persp_center | ps_input_persp_centroid |
	    ps_input_persp_pull | ps_input_linear_sample | ps_input_linear_center |
	    ps_input_linear_centroid | ps_input_line_stipple | ps_input_pos_xy | ps_input_pos_z |
	    ps_input_pos_w | ps_input_front_face | ps_input_ancillary | ps_input_sample_coverage |
	    ps_input_pos_fixed_pt;

	EXIT_NOT_IMPLEMENTED((regs.ps_input_ena & ~supported_ps_input_bits) != 0);
	EXIT_NOT_IMPLEMENTED((regs.ps_input_addr & ~supported_ps_input_bits) != 0);
	EXIT_NOT_IMPLEMENTED((regs.ps_input_ena & ~regs.ps_input_addr) != 0);

	const uint32_t inputs = regs.ps_input_addr;
	uint32_t       reg    = 0;
	if ((inputs & ps_input_persp_sample) != 0) {
		reg += 2;
	}
	if ((inputs & ps_input_persp_center) != 0) {
		reg += 2;
	}
	if ((inputs & ps_input_persp_centroid) != 0) {
		reg += 2;
	}
	if ((inputs & ps_input_persp_pull) != 0) {
		reg += 3;
	}
	if ((inputs & ps_input_linear_sample) != 0) {
		reg += 2;
	}
	if ((inputs & ps_input_linear_center) != 0) {
		reg += 2;
	}
	if ((inputs & ps_input_linear_centroid) != 0) {
		reg += 2;
	}
	if ((inputs & ps_input_line_stipple) != 0) {
		reg += 1;
	}
	return reg;
}

static bool ShaderGetStaticVertexInputInfo(uint64_t shader_addr, const HW::UserSgprInfo& user_sgpr,
                                           uint32_t user_sgpr_num, const HW::ShaderRegisters& sh,
                                           const ShaderMappedData& data,
                                           ShaderVertexInputInfo&  info) {
	KYTY_PROFILER_FUNCTION();

	info = {};

	info.pa_cl_vs_out_cntl = sh.m_paClVsOutCntl;

	EXIT_NOT_IMPLEMENTED(shader_addr == 0);
	info.scratch_size_dwords = data.scratch_size_dwords;

	if (data.user_data == nullptr) {
		LOGF("ShaderGetVertexInputInfo(): no AGC user data for shader=0x%016" PRIx64
		     " user_sgpr_num=%u\n",
		     shader_addr, user_sgpr_num);
	}
	ShaderVertexMetadata metadata;
	std::string          metadata_error;
	if (!ShaderReadVertexMetadata(data, HW::UserSgprInfo::SGPRS_MAX, metadata, &metadata_error)) {
		LOGF("ShaderGetVertexInputInfo(): invalid AGC metadata shader=0x%016" PRIx64 ": %s\n",
		     shader_addr, metadata_error.c_str());
		return false;
	}

	if (metadata.vertex_attrib_reg >= 0) {
		if (metadata.vertex_buffer_reg < 0 || user_sgpr_num > HW::UserSgprInfo::SGPRS_MAX ||
		    static_cast<uint32_t>(metadata.vertex_attrib_reg) + 1u >= user_sgpr_num ||
		    static_cast<uint32_t>(metadata.vertex_buffer_reg) + 1u >= user_sgpr_num) {
			LOGF("ShaderGetVertexInputInfo(): vertex table pointer exceeds user SGPRs "
			     "shader=0x%016" PRIx64 " user_sgpr_num=%u attrib_reg=%d buffer_reg=%d\n",
			     shader_addr, user_sgpr_num, metadata.vertex_attrib_reg,
			     metadata.vertex_buffer_reg);
			return false;
		}
		info.fetch_external   = false;
		info.fetch_embedded   = true;
		info.fetch_attrib_reg = metadata.vertex_attrib_reg;
		info.fetch_buffer_reg = metadata.vertex_buffer_reg;

		const auto attrib =
		    static_cast<uint64_t>(user_sgpr.value[metadata.vertex_attrib_reg]) |
		    (static_cast<uint64_t>(user_sgpr.value[metadata.vertex_attrib_reg + 1]) << 32u);
		const auto buffer =
		    static_cast<uint64_t>(user_sgpr.value[metadata.vertex_buffer_reg]) |
		    (static_cast<uint64_t>(user_sgpr.value[metadata.vertex_buffer_reg + 1]) << 32u);

		if (attrib == 0 || buffer == 0) {
			LOGF("ShaderGetVertexInputInfo(): null vertex table pointer shader=0x%016" PRIx64 "\n",
			     shader_addr);
			return false;
		}
		ShaderApplyAttribSemantics(info, metadata.input_semantics, attrib, buffer);
		ShaderDetectBuffers(info);
	}
	return true;
}

static void ShaderGetStaticInputInfoPS(
    const HW::PixelShaderInfo& regs, const HW::ShaderRegisters& sh,
    std::span<const Prospero::ColorComponentMapping, 8> target_export_mapping,
	const ShaderMappedData& data, ShaderPixelInputInfo& ps_info) {
	KYTY_PROFILER_FUNCTION();

	ps_info = {};
	ps_info.scratch_size_dwords = data.scratch_size_dwords;
	ps_info.lds_size_dwords     = static_cast<uint32_t>(regs.ps_regs.rsrc2.extra_lds_size) * 128u;

	// SPI_PS_IN_CONTROL: NUM_INTERP occupies bits 5:0 and PS_W32_EN is bit 15.
	ps_info.input_num            = sh.ps_in_control & 0x3fu;
	if ((sh.ps_in_control & 0x8000u) != 0) {
		ps_info.wave_size = 32;
	}
	if (ps_info.input_num > std::size(ps_info.interpolator_settings)) {
		ps_info.input_num = static_cast<uint32_t>(std::size(ps_info.interpolator_settings));
	}
	ps_info.ps_system_input_base = ShaderCalcPsSystemInputBase(sh);
	const uint32_t active_inputs = sh.ps_input_ena & sh.ps_input_addr;
	if ((active_inputs & 0x00000001u) != 0) {
		ps_info.ps_perspective_sample_vgpr = 0;
	}
	if ((active_inputs & 0x00000002u) != 0) {
		ps_info.ps_perspective_center_vgpr = 2u * std::popcount(sh.ps_input_addr & 0x1u);
	}
	if ((active_inputs & 0x00000004u) != 0) {
		ps_info.ps_perspective_centroid_vgpr = 2u * std::popcount(sh.ps_input_addr & 0x3u);
	}
	for (uint32_t i = 0; i < data.num_input_semantics && i < ps_info.input_num && i < 32u; i++) {
		const auto& semantic = data.input_semantics[i];
		if (semantic.is_custom != 0 && semantic.is_f16 == 0) {
			ps_info.custom_interpolation_mask |= 1u << i;
		}
	}
	ps_info.ps_unloaded_system_inputs    = (sh.ps_input_addr & ~sh.ps_input_ena) >> 8u;
	ps_info.ps_pos_x                     = (active_inputs & 0x00000100u) != 0;
	ps_info.ps_pos_y                     = (active_inputs & 0x00000200u) != 0;
	ps_info.ps_pos_z                     = (active_inputs & 0x00000400u) != 0;
	ps_info.ps_pos_w                     = (active_inputs & 0x00000800u) != 0;
	ps_info.ps_front_face                = (active_inputs & 0x00001000u) != 0;
	ps_info.ps_ancillary                 = (active_inputs & 0x00002000u) != 0;
	ps_info.ps_sample_shading            = (active_inputs & 0x00000011u) != 0;
	ps_info.ps_no_perspective            = (sh.ps_input_ena & sh.ps_input_addr & 0x00000020u) != 0;
	ps_info.ps_pixel_kill_enable         = sh.db_shader_control.shader_kill_enable;
	ps_info.ps_depth_export_enable       = sh.db_shader_control.shader_z_export_enable;
	ps_info.ps_sample_mask_export_enable = sh.db_shader_control.shader_mask_export_enable;
	// Alpha-to-mask coverage must gate depth writes, so it rules out early fragment tests.
	ps_info.ps_early_z =
	    (sh.db_shader_control.shader_z_behavior == 1 && !sh.db_shader_control.shader_kill_enable &&
	     !sh.db_shader_control.shader_z_export_enable &&
	     !sh.db_shader_control.shader_mask_export_enable && !sh.AlphaToMask());
	ps_info.ps_execute_on_noop = sh.db_shader_control.shader_execute_on_noop;

	for (uint32_t i = 0; i < ps_info.input_num; i++) {
		ps_info.interpolator_settings[i] = sh.ps_interpolator_settings[i];
	}

	ps_info.target_shader_mask = sh.m_cbShaderMask;
	for (int i = 0; i < 8; i++) {
		const auto slot = ShaderPixelExportTarget(ps_info.target_shader_mask, i);
		ps_info.target_output_mode[i]    = sh.target_output_mode[i];
		ps_info.target_export_mapping[i] = sh.target_output_mode[i] != 0 && slot < 8
		                                       ? target_export_mapping[slot]
		                                       : Prospero::ColorComponentMapping {};
	}
}

static void ShaderGetStaticInputInfoCS(const HW::ComputeShaderInfo& regs,
                                       const HW::ShaderRegisters& /*sh*/,
                                       const ShaderMappedData& data, ShaderComputeInputInfo& info) {
	const bool async_compute             = info.async_compute;
	const bool dispatch_thread_dimensions = info.dispatch_thread_dimensions;
	const auto host_subgroup_size         = info.host_subgroup_size;
	const auto workgroup_counts           = std::to_array(info.workgroup_counts);
	const auto indirect_args_address      = info.indirect_args_address;
	info                                  = {};
	info.async_compute                    = async_compute;
	info.dispatch_thread_dimensions       = dispatch_thread_dimensions;
	info.host_subgroup_size               = host_subgroup_size;
	std::ranges::copy(workgroup_counts, info.workgroup_counts);
	info.indirect_args_address            = indirect_args_address;
	info.threads_num[0]                   = regs.cs_regs.num_thread_x;
	info.threads_num[1]                   = regs.cs_regs.num_thread_y;
	info.threads_num[2]                   = regs.cs_regs.num_thread_z;
	info.lds_size_dwords                  = static_cast<uint32_t>(regs.cs_regs.lds_size) * 128u;
	info.scratch_size_dwords              = data.scratch_size_dwords;
	info.float_mode                       = regs.cs_regs.float_mode;
	info.group_id[0]                      = regs.cs_regs.tgid_x_en != 0;
	info.group_id[1]                      = regs.cs_regs.tgid_y_en != 0;
	info.group_id[2]                      = regs.cs_regs.tgid_z_en != 0;
	info.wave_size                        = regs.cs_regs.wave_size;
	info.thread_ids_num      = regs.cs_regs.tidig_comp_cnt + 1;
	info.tg_size_en          = regs.cs_regs.tg_size_en != 0;

	info.workgroup_register = regs.cs_regs.user_sgpr;
}

static void AppendGfx7GsFoldKey(const ShaderGfx7GsFold& fold, std::vector<uint32_t>& key) {
	key.push_back(fold.exports_num);
	if (fold.exports_num == 0) {
		return;
	}
	key.push_back(fold.ring_offset_sgpr);
	for (uint32_t i = 0; i < fold.exports_num; i++) {
		const auto& e = fold.exports[i];
		key.insert(key.end(), {e.target, e.en, static_cast<uint32_t>(e.done)});
		for (uint32_t c = 0; c < 4u; c++) {
			key.insert(key.end(), {static_cast<uint32_t>(e.kind[c]), e.value[c]});
		}
	}
}

void BuildStageStaticKey(const ShaderVertexInputInfo& info, std::vector<uint32_t>& key) {
	EXIT_IF(info.resources_num < 0 || info.resources_num > ShaderVertexInputInfo::RES_MAX);
	key.clear();
	key.push_back(static_cast<uint32_t>(info.fetch_embedded));
	key.push_back(static_cast<uint32_t>(info.fetch_attrib_reg));
	key.push_back(static_cast<uint32_t>(info.fetch_buffer_reg));
	key.push_back(info.resources_num);
	key.push_back(info.wave_size);
	key.push_back(info.scratch_size_dwords);
	key.push_back(info.lds_size_dwords);
	key.push_back(info.pa_cl_vs_out_cntl);
	key.push_back(info.user_clip_planes);
	key.push_back(info.indirect_vertex_sgpr);
	key.push_back(info.indirect_instance_sgpr);
	key.push_back(static_cast<uint32_t>(info.clip_space.enabled));
	if (info.clip_space.enabled) {
		for (const float value: info.clip_space.scale) {
			key.push_back(std::bit_cast<uint32_t>(value));
		}
		for (const float value: info.clip_space.offset) {
			key.push_back(std::bit_cast<uint32_t>(value));
		}
		for (const float value: info.clip_space.half_extent) {
			key.push_back(std::bit_cast<uint32_t>(value));
		}
	}

	key.push_back(info.mesh.threads_num[0]);
	if (info.mesh.threads_num[0] != 0) {
		const auto& mesh = info.mesh;
		key.insert(key.end(), {mesh.wave_size, mesh.host_subgroup_size, mesh.lds_size_dwords,
		                       mesh.scratch_size_dwords, mesh.input_primitive,
		                       mesh.primitives_per_group, mesh.vertices_per_group,
		                       mesh.max_vertices, mesh.max_primitives, mesh.provoking_vertex,
		                       static_cast<uint32_t>(mesh.fast_launch),
		                       static_cast<uint32_t>(mesh.emulate)});
	}
	key.push_back(static_cast<uint32_t>(info.gfx7_vs));
	AppendGfx7GsFoldKey(info.gfx7_gs, key);
	key.push_back(info.tess.input_control_points);
	if (info.tess.input_control_points != 0) {
		const auto& tess = info.tess;
		key.insert(key.end(), {tess.output_control_points, tess.ls_stride, tess.hs_stride,
		                       tess.patch_base, tess.patch_size, tess.domain, tess.partitioning,
		                       tess.output_topology});
		key.push_back(static_cast<uint32_t>(tess.carried.size()));
		for (const auto& carry: tess.carried) {
			key.insert(key.end(), {carry.vgpr, carry.offset});
		}
	}

	for (int i = 0; i < info.resources_num; i++) {
		const auto& resource    = info.resources[i];
		const auto& destination = info.resources_dst[i];
		key.push_back(destination.registers_num);
		key.push_back(static_cast<uint32_t>(destination.attr_id));
		key.push_back(resource.fields[3] & 0x7ffffu); // Channels and format used by embedded fetch.
	}
	// Last and only when set, so the keys of every other vertex shader stay as they were.
	if (info.rect_list_builtins) {
		key.push_back(0x52454354u);
	}
}

void BuildStageStaticKey(const ShaderPixelInputInfo& info, std::vector<uint32_t>& key) {
	EXIT_IF(info.input_num > std::size(info.interpolator_settings));
	key.clear();
	key.push_back(info.scratch_size_dwords);
	key.push_back(info.lds_size_dwords);
	key.push_back(info.input_num);
	key.push_back(info.wave_size);
	key.push_back(info.ps_system_input_base);
	key.push_back(info.ps_unloaded_system_inputs);
	key.push_back(info.custom_interpolation_mask);
	key.push_back(info.ps_perspective_center_vgpr);
	key.push_back(info.ps_perspective_sample_vgpr);
	key.push_back(info.ps_perspective_centroid_vgpr);
	key.push_back(static_cast<uint32_t>(info.ps_pos_x));
	key.push_back(static_cast<uint32_t>(info.ps_pos_y));
	key.push_back(static_cast<uint32_t>(info.ps_pos_z));
	key.push_back(static_cast<uint32_t>(info.ps_pos_w));
	key.push_back(static_cast<uint32_t>(info.ps_front_face));
	key.push_back(static_cast<uint32_t>(info.ps_ancillary));
	key.push_back(static_cast<uint32_t>(info.ps_no_perspective));
	key.push_back(static_cast<uint32_t>(info.parameter_mode));
	key.push_back(static_cast<uint32_t>(info.ps_pixel_kill_enable));
	key.push_back(static_cast<uint32_t>(info.ps_depth_export_enable));
	key.push_back(static_cast<uint32_t>(info.ps_sample_mask_export_enable));
	key.push_back(static_cast<uint32_t>(info.ps_early_z));
	key.push_back(static_cast<uint32_t>(info.dual_source_blending));
	key.push_back(static_cast<uint32_t>(info.alpha_blend_source));
	key.insert(key.end(), std::begin(info.target_output_mode), std::end(info.target_output_mode));
	key.push_back(uint32_t {info.target_uint_mask} | (uint32_t {info.target_sint_mask} << 8u));
	const auto mask = info.target_shader_mask;
	key.push_back((mask | (mask >> 1u) | (mask >> 2u) | (mask >> 3u)) & 0x11111111u);
	for (uint32_t base = 0; base < info.target_export_mapping.size(); base += 4u) {
		uint32_t packed = 0;
		for (uint32_t i = 0; i < 4u; i++) {
			packed |= static_cast<uint32_t>(info.target_export_mapping[base + i].packed)
			          << (i * 8u);
		}
		key.push_back(packed);
	}
	key.insert(key.end(), std::begin(info.interpolator_settings),
	           std::begin(info.interpolator_settings) + info.input_num);
}

void BuildStageStaticKey(const ShaderComputeInputInfo& info, std::vector<uint32_t>& key) {
	key.clear();
	key.push_back(info.workgroup_register);
	key.push_back(info.wave_size | (static_cast<uint32_t>(info.float_mode) << 8u));
	key.push_back(info.host_subgroup_size);
	key.push_back(info.thread_ids_num);
	key.push_back(info.lds_size_dwords);
	key.push_back(info.scratch_size_dwords);
	key.push_back(static_cast<uint32_t>(info.dispatch_thread_dimensions) |
	              (static_cast<uint32_t>(info.async_compute) << 1u));
	for (int i = 0; i < 3; i++) {
		key.push_back(info.threads_num[i]);
		key.push_back(static_cast<uint32_t>(info.group_id[i]));
	}
	key.push_back(static_cast<uint32_t>(info.tg_size_en));
}

bool VertexProgramUsesMesh(const HW::VertexShaderInfo& regs, const HW::Context& context,
                           bool mesh_shader_enabled) {
	if (ShaderRecompiler::Decoder::GetGuestIsa() == ShaderRecompiler::Decoder::GuestIsa::Gfx7) {
		return false; // PS4 hardware VS
	}
	if ((context.GetShaderStages() & 0x20u) != 0) {
		return true;
	}
	const auto [data, hash] = ShaderGetMappedData(regs.es_regs.data_addr, "VertexProgramUsesMesh():");
	(void)hash;
	return mesh_shader_enabled && data.type == Prospero::ShaderBinaryType::kGs &&
	       regs.gs_regs.rsrc2.lds_size != 0;
}

// A PS4 vertex shader starts by calling its fetch shader, which loads the vertex attributes:
// `s_swappc_b64 s[n:n+1], s[n:n+1]` with the fetch shader's address in that user-SGPR pair; the
// fetch shader returns with `s_setpc_b64 s[n:n+1]`. The two compile as one program, the fetch
// shader in front and the rest of the VS behind it. Only a scalar move to VCC_HI (Gnm's shader
// tag) may precede the call.
static void PrepareGfx7FetchCall(const HW::UserSgprInfo& sgprs, uint32_t user_sgprs,
                                 ShaderParams& params) {
	namespace Decoder = ShaderRecompiler::Decoder;
	const auto& code  = params.code;
	for (uint32_t word = 0; word < code.size() && word < 16u;) {
		Decoder::Instruction inst;
		Decoder::DecodeInstruction(code, word, inst);
		word += std::max<uint32_t>(inst.word_count, 1u);
		if (inst.opcode == Decoder::Opcode::S_MOV_B32 && inst.dst.kind == Decoder::OperandKind::VccHi) {
			continue;
		}
		if (inst.opcode != Decoder::Opcode::S_SWAPPC_B64) {
			return; // no fetch shader
		}
		const auto pair = inst.src0.reg;
		if ((inst.src0.kind != Decoder::OperandKind::Sgpr || pair + 1u >= user_sgprs) && PrefetchLookupMiss()) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(inst.src0.kind != Decoder::OperandKind::Sgpr || pair + 1u >= user_sgprs);
		const auto fetch = static_cast<uint64_t>(sgprs.value[pair]) |
		                   (static_cast<uint64_t>(sgprs.value[pair + 1u]) << 32u);
		if ((fetch == 0 || (fetch & 3u) != 0) && PrefetchLookupMiss()) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(fetch == 0 || (fetch & 3u) != 0);
		// The fetch shader ends at its S_SETPC_B64; give the decoder room up to 4 KiB. Every draw
		// comes here: read the 4 KiB at once (word by word only when part of it is unmapped), and
		// decode a fetch shader only the first time, or when its words at that address changed.
		std::array<uint32_t, 1024> probe {};
		uint32_t fetch_words = 0;
		if (LibKernel::Memory::ReadGuestMemory(fetch, probe.data(), sizeof(probe))) {
			fetch_words = static_cast<uint32_t>(probe.size());
		} else {
			while (fetch_words < probe.size() &&
			       LibKernel::Memory::ReadGuestMemory(fetch + fetch_words * 4u, &probe[fetch_words], 4u)) {
				fetch_words++;
			}
		}
		if (fetch_words == 0 && PrefetchLookupMiss()) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(fetch_words == 0);
		params.back_code = code.subspan(word);
		struct FetchShader {
			uint32_t words = 0;
			uint64_t hash  = 0;
		};
		static std::mutex                                cache_mutex;
		static std::unordered_map<uint64_t, FetchShader> cache;
		uint32_t front_words = 0;
		uint64_t front_hash  = 0;
		{
			std::scoped_lock lock(cache_mutex);
			if (const auto found = cache.find(fetch);
			    found != cache.end() && found->second.words <= fetch_words &&
			    XXH3_64bits(probe.data(), found->second.words * 4u) == found->second.hash) {
				front_words = found->second.words;
				front_hash  = found->second.hash;
			}
		}
		if (front_words == 0 && PrefetchLookupMiss()) {
			return;
		}
		if (front_words == 0) {
			const auto front = Decoder::DecodeFrontProgram(
			    std::span {reinterpret_cast<const uint32_t*>(fetch), fetch_words});
			front_words = static_cast<uint32_t>(front.code.size());
			front_hash  = XXH3_64bits(probe.data(), front_words * 4u);
			std::scoped_lock lock(cache_mutex);
			cache[fetch] = {front_words, front_hash};
		}
		params.code = std::span {reinterpret_cast<const uint32_t*>(fetch), front_words};
		const uint64_t hashes[] = {params.hash, front_hash};
		params.hash = XXH3_64bits(hashes, sizeof(hashes));
		return;
	}
}

// `debug.capy.gfx7_disasm 2`: log a PS's user SGPRs and the first table they point at, once.
static void DebugGfx7PixelResources(const HW::PixelShaderInfo& regs) {
#if defined(__ANDROID__)
	static Common::DebugFlags::CachedValue enabled("debug.capy.gfx7_disasm", 0);
	if (enabled.Get() != 2) {
		return;
	}
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> seen;
	{
		std::scoped_lock lock(mutex);
		if (seen.size() >= 32 || !seen.insert(regs.ps_regs.data_addr).second) {
			return;
		}
	}
	const auto& v = regs.ps_user_sgpr.value;
	__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gfx7Ps",
	                    "ps 0x%llx sgprs(%u): %08x %08x %08x %08x %08x %08x %08x %08x",
	                    static_cast<unsigned long long>(regs.ps_regs.data_addr),
	                    static_cast<uint32_t>(regs.ps_regs.rsrc2.user_sgpr), v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
	const uint64_t table = v[2] | (static_cast<uint64_t>(v[3]) << 32u);
	std::array<uint32_t, 24> words {};
	const bool ok = LibKernel::Memory::ReadGuestMemory(table, words.data(), sizeof(words));
	__android_log_print(ANDROID_LOG_WARN, "CapyPS5-Gfx7Ps",
	                    "  table 0x%llx ok=%d: %08x %08x %08x %08x %08x %08x %08x %08x | %08x %08x %08x %08x %08x %08x %08x %08x",
	                    static_cast<unsigned long long>(table), ok ? 1 : 0, words[0], words[1], words[2], words[3], words[4],
	                    words[5], words[6], words[7], words[8], words[9], words[10], words[11], words[12], words[13], words[14],
	                    words[15]);
#else
	(void)regs;
#endif
}

// PS4 legacy geometry pipelines: the ES writes each vertex to the ESGS ring, the GS reads the
// primitive's vertices from it and writes the vertices it emits to the GSVS ring, and a copy VS
// reads that ring and exports. There is no geometry stage here, so a GS that emits its input
// triangle unchanged (Unreal Engine 4 uses one to choose the layer of a volume texture pass) is
// folded away: the ES runs as the vertex shader and makes the copy shader's exports itself
// (ShaderRecompiler FoldGfx7GsIntoEs). The GS and the copy VS are followed as straight-line code;
// anything else is left to the copy VS as before.
//
// Ring layouts (gfx7): ES dword k of a vertex is at ES offset 4k, at GS soffset 256k past the
// vertex offset (v0, v1, v3 for the triangle's vertices, times 4); GS slot s of emitted vertex e
// at GSVS offset 4 (s * max_vert + e), read back by the copy VS at soffset s * max_vert * 64.
namespace {

namespace Gfx7Dec = ShaderRecompiler::Decoder;

struct Gfx7GsValue {
	enum class Kind : uint8_t { Unknown, Constant, VertexOffset, VertexAddress, EsDword };
	Kind     kind   = Kind::Unknown;
	uint32_t value  = 0; // the constant or the ES ring dword
	uint32_t vertex = 0;
	bool     operator==(const Gfx7GsValue&) const = default;
};

struct Gfx7GsState {
	std::array<Gfx7GsValue, 256>             vgpr {};
	std::array<std::optional<uint32_t>, 108> sgpr {}; // s0..s105, vcc_lo, vcc_hi

	[[nodiscard]] std::optional<uint32_t> Scalar(const Gfx7Dec::Operand& op) const {
		switch (op.kind) {
			case Gfx7Dec::OperandKind::LiteralConstant:
			case Gfx7Dec::OperandKind::IntegerInlineConstant:
			case Gfx7Dec::OperandKind::FloatInlineConstant: return op.value;
			case Gfx7Dec::OperandKind::Sgpr: return op.reg < 106u ? sgpr[op.reg] : std::nullopt;
			case Gfx7Dec::OperandKind::VccLo: return sgpr[106];
			case Gfx7Dec::OperandKind::VccHi: return sgpr[107];
			default: return std::nullopt;
		}
	}
	[[nodiscard]] Gfx7GsValue Vector(const Gfx7Dec::Operand& op) const {
		if (op.negate || op.absolute) {
			return {};
		}
		if (op.kind == Gfx7Dec::OperandKind::Vgpr) {
			return op.reg < vgpr.size() ? vgpr[op.reg] : Gfx7GsValue {};
		}
		if (const auto value = Scalar(op); value.has_value()) {
			return {.kind = Gfx7GsValue::Kind::Constant, .value = *value};
		}
		return {};
	}
	// Forgets `count` scalar registers from `op` on.
	void SetScalar(const Gfx7Dec::Operand& op, std::optional<uint32_t> value, uint32_t count = 1) {
		for (uint32_t i = 0; i < count; i++) {
			const auto v = i == 0 ? value : std::nullopt;
			if (op.kind == Gfx7Dec::OperandKind::Sgpr && op.reg + i < 106u) {
				sgpr[op.reg + i] = v;
			} else if (op.kind == Gfx7Dec::OperandKind::VccLo && i < 2u) {
				sgpr[106 + i] = v;
			} else if (op.kind == Gfx7Dec::OperandKind::VccHi && i == 0) {
				sgpr[107] = v;
			}
		}
	}
};

bool DecodeGfx7Straight(uint64_t addr, std::vector<Gfx7Dec::Instruction>& out) {
	const auto words = Gfx7ShaderCodeWords(addr);
	if (words == 0) {
		return false;
	}
	const std::span<const uint32_t> code {reinterpret_cast<const uint32_t*>(addr), words};
	for (uint32_t word = 0; word < words;) {
		auto& inst = out.emplace_back();
		Gfx7Dec::DecodeInstruction(code, word, inst);
		if (inst.opcode == Gfx7Dec::Opcode::UNKNOWN || inst.opcode == Gfx7Dec::Opcode::UNSUPPORTED) {
			return false;
		}
		word += std::max<uint32_t>(inst.word_count, 1u);
		if (inst.opcode == Gfx7Dec::Opcode::S_ENDPGM) {
			return true;
		}
	}
	return false;
}

// The moves, shifts and scalar loads both stages use; false for anything else.
bool StepGfx7GsCommon(const Gfx7Dec::Instruction& inst, Gfx7GsState& s) {
	using O = Gfx7Dec::Opcode;
	switch (inst.opcode) {
		case O::S_NOP:
		case O::S_WAITCNT: return true;
		case O::S_MOV_B32:
		case O::S_MOVK_I32: s.SetScalar(inst.dst, s.Scalar(inst.src0)); return true;
		case O::V_MOV_B32:
			if (inst.dst.kind != Gfx7Dec::OperandKind::Vgpr) {
				return false;
			}
			s.vgpr[inst.dst.reg] = s.Vector(inst.src0);
			return true;
		case O::V_LSHLREV_B32: {
			if (inst.dst.kind != Gfx7Dec::OperandKind::Vgpr) {
				return false;
			}
			const auto  shift  = s.Scalar(inst.src0);
			const auto  source = s.Vector(inst.src1);
			Gfx7GsValue result;
			if (shift == 2u && source.kind == Gfx7GsValue::Kind::VertexOffset) {
				result = {.kind = Gfx7GsValue::Kind::VertexAddress, .vertex = source.vertex};
			}
			s.vgpr[inst.dst.reg] = result;
			return true;
		}
		default: break;
	}
	if (inst.family == Gfx7Dec::Family::SMEM) {
		s.SetScalar(inst.dst, std::nullopt, std::max<uint32_t>(inst.data_dwords, 1u));
		return true;
	}
	return false;
}

struct Gfx7GsSlot {
	Gfx7GsValue value;
	uint32_t    emitted = 0; // bit per emitted vertex
};

// The GS: which ES ring dword (or constant) each GSVS slot carries.
const char* AnalyzeGfx7Gs(uint64_t addr, uint32_t gsvs_sgpr, uint32_t max_vert, std::vector<Gfx7GsSlot>& slots) {
	using O = Gfx7Dec::Opcode;
	std::vector<Gfx7Dec::Instruction> code;
	if (!DecodeGfx7Straight(addr, code)) {
		return "GS decode";
	}
	Gfx7GsState s;
	s.vgpr[0] = {.kind = Gfx7GsValue::Kind::VertexOffset, .vertex = 0};
	s.vgpr[1] = {.kind = Gfx7GsValue::Kind::VertexOffset, .vertex = 1};
	s.vgpr[3] = {.kind = Gfx7GsValue::Kind::VertexOffset, .vertex = 2};
	uint32_t emits = 0;
	for (const auto& inst: code) {
		if (StepGfx7GsCommon(inst, s)) {
			continue;
		}
		switch (inst.opcode) {
			case O::S_ENDPGM: break;
			case O::S_SENDMSG: {
				const auto msg = inst.src0.value;
				if ((msg & 0xfu) == 3u) {
					break; // GS_DONE
				}
				// GS EMIT on stream 0 only: no cuts, no other streams.
				if ((msg & 0xfu) != 2u || ((msg >> 4u) & 3u) != 2u || ((msg >> 8u) & 3u) != 0u) {
					return "GS message";
				}
				emits++;
				break;
			}
			case O::BUFFER_LOAD_DWORD: {
				const auto address = s.Vector(inst.src0);
				const auto soffset = s.Scalar(inst.src2);
				if (!inst.offen || inst.idxen || address.kind != Gfx7GsValue::Kind::VertexAddress ||
				    !soffset.has_value() || ((*soffset + inst.offset) % 256u) != 0 ||
				    inst.dst.kind != Gfx7Dec::OperandKind::Vgpr) {
					return "GS ring load";
				}
				s.vgpr[inst.dst.reg] = {.kind   = Gfx7GsValue::Kind::EsDword,
				                        .value  = (*soffset + inst.offset) / 256u,
				                        .vertex = address.vertex};
				break;
			}
			case O::BUFFER_STORE_DWORD: {
				if (inst.src2.kind != Gfx7Dec::OperandKind::Sgpr || inst.src2.reg != gsvs_sgpr || inst.offen ||
				    inst.idxen || (inst.offset & 3u) != 0) {
					return "GS ring store";
				}
				const auto word = inst.offset / 4u;
				if (emits >= 3u || word < emits || (word - emits) % max_vert != 0) {
					return "GS store layout";
				}
				const auto slot  = (word - emits) / max_vert;
				auto       value = s.Vector(inst.dst);
				if (value.kind == Gfx7GsValue::Kind::EsDword && value.vertex == emits) {
					value.vertex = 0;
				} else if (value.kind != Gfx7GsValue::Kind::Constant) {
					return "GS store of a computed value";
				}
				if (slot >= 64u) {
					return "GS slot";
				}
				if (slots.size() <= slot) {
					slots.resize(slot + 1u);
				}
				auto& entry = slots[slot];
				if ((entry.emitted >> emits) & 1u) {
					return "GS slot stored twice";
				}
				if (entry.emitted != 0 && !(entry.value == value)) {
					return "GS slot differs between vertices";
				}
				entry.value = value;
				entry.emitted |= 1u << emits;
				break;
			}
			default: return "GS instruction";
		}
	}
	if (emits != 3u) {
		return "GS vertex count";
	}
	for (const auto& slot: slots) {
		if (slot.emitted != 0 && slot.emitted != 7u) {
			return "GS slot missing for a vertex";
		}
	}
	return nullptr;
}

// The copy VS: its exports, in terms of ES ring dwords.
const char* AnalyzeGfx7CopyVs(uint64_t addr, uint32_t max_vert, const std::vector<Gfx7GsSlot>& slots,
                              ShaderGfx7GsFold& fold) {
	using O = Gfx7Dec::Opcode;
	std::vector<Gfx7Dec::Instruction> code;
	if (!DecodeGfx7Straight(addr, code)) {
		return "copy VS decode";
	}
	Gfx7GsState s;
	s.vgpr[0] = {.kind = Gfx7GsValue::Kind::VertexOffset, .vertex = 0};
	for (const auto& inst: code) {
		if (StepGfx7GsCommon(inst, s)) {
			continue;
		}
		switch (inst.opcode) {
			case O::S_ENDPGM: break;
			case O::BUFFER_LOAD_DWORD: {
				const auto address = s.Vector(inst.src0);
				const auto soffset = s.Scalar(inst.src2);
				const auto stride  = max_vert * 64u;
				if (!inst.offen || inst.idxen || address.kind != Gfx7GsValue::Kind::VertexAddress ||
				    !soffset.has_value() || ((*soffset + inst.offset) % stride) != 0 ||
				    inst.dst.kind != Gfx7Dec::OperandKind::Vgpr) {
					return "copy VS ring load";
				}
				const auto slot = (*soffset + inst.offset) / stride;
				if (slot >= slots.size() || slots[slot].emitted == 0) {
					return "copy VS reads a slot the GS does not write";
				}
				s.vgpr[inst.dst.reg] = slots[slot].value;
				break;
			}
			case O::EXP: {
				if (inst.exp.compr || fold.exports_num >= ShaderGfx7GsFold::MaxExports) {
					return "copy VS export";
				}
				auto& e = fold.exports[fold.exports_num++];
				e.target = inst.exp.target;
				e.en     = inst.exp.en & 0xfu;
				e.done   = inst.exp.done;
				const Gfx7Dec::Operand* sources[] = {&inst.src0, &inst.src1, &inst.src2, &inst.src3};
				for (uint32_t c = 0; c < 4u; c++) {
					if (((e.en >> c) & 1u) == 0) {
						continue;
					}
					const auto value = s.Vector(*sources[c]);
					if (value.kind == Gfx7GsValue::Kind::EsDword && value.value < ShaderGfx7GsFold::RingDwordsMax) {
						e.kind[c] = ShaderGfx7GsFold::Source::RingDword;
					} else if (value.kind == Gfx7GsValue::Kind::Constant) {
						e.kind[c] = ShaderGfx7GsFold::Source::Constant;
					} else {
						return "copy VS exports a computed value";
					}
					e.value[c] = value.value;
				}
				break;
			}
			default: return "copy VS instruction";
		}
	}
	return fold.exports_num == 0 ? "copy VS without exports" : nullptr;
}

// The ES: single-dword ring stores at fixed offsets, one S_ENDPGM at the end, VGPRs below the
// ones the fold adds.
const char* CheckGfx7Es(uint64_t addr, uint32_t rsrc1, uint32_t ring_offset_sgpr) {
	if (((rsrc1 & 0x3fu) + 1u) * 4u > ShaderGfx7GsFold::RingVgprBase) {
		return "ES VGPR count";
	}
	const auto words = Gfx7ShaderCodeWords(addr);
	if (words == 0) {
		return "ES size";
	}
	Gfx7Dec::Program program;
	Gfx7Dec::DecodeProgram(std::span {reinterpret_cast<const uint32_t*>(addr), words}, program);
	uint32_t ends = 0;
	for (const auto& inst: program.instructions) {
		if (inst.opcode == Gfx7Dec::Opcode::S_ENDPGM) {
			ends++;
			continue;
		}
		if ((inst.family == Gfx7Dec::Family::MUBUF || inst.family == Gfx7Dec::Family::MTBUF) &&
		    inst.src2.kind == Gfx7Dec::OperandKind::Sgpr && inst.src2.reg == ring_offset_sgpr &&
		    (inst.opcode != Gfx7Dec::Opcode::BUFFER_STORE_DWORD || inst.offen || inst.idxen ||
		     (inst.offset & 3u) != 0 || inst.offset / 4u >= ShaderGfx7GsFold::RingDwordsMax)) {
			return "ES ring store";
		}
	}
	if (ends != 1u || program.instructions.empty() ||
	    program.instructions.back().opcode != Gfx7Dec::Opcode::S_ENDPGM) {
		return "ES ends";
	}
	return nullptr;
}

} // namespace

// The fold for the bound ES/GS/copy VS, worked out once per combination.
static bool GetGfx7GsFold(const HW::VertexShaderInfo& regs, const HW::Context& context, ShaderGfx7GsFold& fold) {
	const auto& sh = context.GetShaderRegisters();
	const auto  es = regs.es_regs.data_addr;
	const auto  gs = regs.gs_regs.data_addr;
	const auto  vs = regs.vs_regs.data_addr;
	if (es == 0 || gs == 0 || vs == 0) {
		return false;
	}
	const uint32_t max_vert        = sh.m_vgtGsMaxVertOut & 0x7ffu;
	const uint32_t gs_user_sgprs   = regs.gs_regs.rsrc2.user_sgpr & 0x1fu;
	const uint32_t es_user_sgprs   = (regs.es_regs.rsrc2 >> 1u) & 0x1fu;
	const uint64_t key_parts[] = {es, ShaderGetMappedData(es, "Gfx7 ES:").hash, gs,
	                              ShaderGetMappedData(gs, "Gfx7 GS:").hash, vs,
	                              ShaderGetMappedData(vs, "Gfx7 VS:").hash,
	                              (uint64_t {max_vert} << 32u) | sh.m_vgtGsOutPrimType,
	                              (uint64_t {gs_user_sgprs} << 32u) | es_user_sgprs, regs.es_regs.rsrc1};
	const auto key = XXH3_64bits(key_parts, sizeof(key_parts));
	static std::mutex                                                     mutex;
	static std::unordered_map<uint64_t, std::optional<ShaderGfx7GsFold>> cache;
	{
		std::scoped_lock lock(mutex);
		if (const auto it = cache.find(key); it != cache.end()) {
			if (it->second.has_value()) {
				fold = *it->second;
			}
			return it->second.has_value();
		}
	}
	if (PrefetchLookupMiss()) {
		return false;
	}
	ShaderGfx7GsFold        result;
	result.ring_offset_sgpr = es_user_sgprs;
	std::vector<Gfx7GsSlot> slots;
	const char*             failure = nullptr;
	if (sh.m_vgtGsOutPrimType != 2u) {
		failure = "GS output primitive is not a triangle strip";
	} else if (max_vert < 3u) {
		failure = "GS max vertices";
	} else {
		failure = AnalyzeGfx7Gs(gs, gs_user_sgprs, max_vert, slots);
	}
	if (failure == nullptr) {
		failure = AnalyzeGfx7CopyVs(vs, max_vert, slots, result);
	}
	if (failure == nullptr) {
		failure = CheckGfx7Es(es, regs.es_regs.rsrc1, es_user_sgprs);
	}
	if (failure != nullptr) {
		Common::DebugFlags::NoteOnce("CapyPS5-Gfx7", key, "legacy GS 0x%llx (ES 0x%llx, copy VS 0x%llx) not folded: %s",
		                             static_cast<unsigned long long>(gs), static_cast<unsigned long long>(es),
		                             static_cast<unsigned long long>(vs), failure);
	} else {
		Common::DebugFlags::NoteOnce("CapyPS5-Gfx7", key, "legacy GS 0x%llx folded into ES 0x%llx (copy VS 0x%llx, %u exports)",
		                             static_cast<unsigned long long>(gs), static_cast<unsigned long long>(es),
		                             static_cast<unsigned long long>(vs), result.exports_num);
	}
	std::scoped_lock lock(mutex);
	if (failure == nullptr) {
		cache.emplace(key, result);
		fold = result;
		return true;
	}
	cache.emplace(key, std::nullopt);
	return false;
}

static ShaderParams PrepareGfx7VertexProgram(const HW::VertexShaderInfo& regs,
                                             const HW::Context& context,
                                             ShaderVertexInputInfo& info) {
	// GS_EN (VGT_SHADER_STAGES_EN bit 5): the VS is the copy shader of a legacy GS pipeline.
	if (ShaderGfx7GsFold fold; (context.GetShaderStages() & 0x20u) != 0 && GetGfx7GsFold(regs, context, fold)) {
		const auto& es = regs.es_regs;
		const auto [data, hash] = ShaderGetMappedData(es.data_addr, "Gfx7 ES:");
		// SPI_SHADER_PGM_RSRC2_ES.USER_SGPR, bits 5:1.
		const uint32_t user_sgprs = (es.rsrc2 >> 1u) & 0x1fu;
		auto params = GetShaderParams(es.data_addr, hash,
		                              std::span<const uint32_t>(regs.es_user_sgpr.value, user_sgprs), data);
		PrepareGfx7FetchCall(regs.es_user_sgpr, user_sgprs, params);
		info                     = {};
		info.gfx7_vs             = true;
		info.gfx7_gs             = fold;
		info.pa_cl_vs_out_cntl   = context.GetShaderRegisters().m_paClVsOutCntl;
		info.scratch_size_dwords = data.scratch_size_dwords;
		info.wave_size           = 64;
		return params;
	}
	const auto& vs = regs.vs_regs;
	EXIT_NOT_IMPLEMENTED(vs.data_addr == 0);
	const auto [data, hash] = ShaderGetMappedData(vs.data_addr, "Gfx7 VS:");
	// SPI_SHADER_PGM_RSRC2_VS.USER_SGPR, bits 5:1.
	const uint32_t user_sgprs = (vs.rsrc2 >> 1u) & 0x1fu;
	auto params = GetShaderParams(vs.data_addr, hash,
	                              std::span<const uint32_t>(regs.vs_user_sgpr.value, user_sgprs), data);
	PrepareGfx7FetchCall(regs.vs_user_sgpr, user_sgprs, params);
	// `setprop debug.capy.watch_vs <address>`: that PS4 vertex shader's user SGPRs and the first
	// 48 dwords of the table its s[0:1] points at (tag CapyPS5-Gfx7).
	static Common::DebugFlags::CachedValue watch_vs("debug.capy.watch_vs", 0);
	if (watch_vs.Get() != 0 && vs.data_addr == static_cast<uint64_t>(watch_vs.Get())) {
		const uint64_t table = uint64_t {regs.vs_user_sgpr.value[0]} | (uint64_t {regs.vs_user_sgpr.value[1]} << 32u);
		std::array<uint32_t, 48> dwords {};
		const bool ok = LibKernel::Memory::ReadGuestMemory(table, dwords.data(), sizeof(dwords));
		std::string text = fmt::format("watch_vs sgprs={} table=0x{:x} ok={}:", user_sgprs, table, ok);
		for (uint32_t i = 0; i < 16u && i < user_sgprs; i++) {
			text += fmt::format(" s{}={:08x}", i, regs.vs_user_sgpr.value[i]);
		}
		for (size_t i = 0; i < dwords.size(); i++) {
			text += fmt::format("{}{:08x}", i % 4u == 0u ? " | " : " ", dwords[i]);
		}
		Common::DebugFlags::NoteOnce("CapyPS5-Gfx7", table ^ 0x57565300ull ^ (uint64_t {dwords[33]} << 20u), "%s", text.c_str());
	}
	info                     = {};
	info.gfx7_vs             = true;
	info.pa_cl_vs_out_cntl   = context.GetShaderRegisters().m_paClVsOutCntl;
	info.scratch_size_dwords = data.scratch_size_dwords;
	info.wave_size           = 64;
	return params;
}

ShaderParams PrepareProgram(const HW::VertexShaderInfo& regs, const HW::Context& context,
                            const HW::UserConfig& user_config, ShaderVertexInputInfo& info,
                            bool mesh_shader_enabled, bool emulate_merged_gs) {
	if (ShaderRecompiler::Decoder::GetGuestIsa() == ShaderRecompiler::Decoder::GuestIsa::Gfx7) {
		ShaderDebugDisassembleGfx7(regs.vs_regs.data_addr, "vs");
		return PrepareGfx7VertexProgram(regs, context, info);
	}
	const auto& sh     = context.GetShaderRegisters();
	const auto [data, hash] = ShaderGetMappedData(regs.es_regs.data_addr, "ShaderGetInputInfoVS():");
	const bool merged = (context.GetShaderStages() & 0x20u) != 0;
	// GS_EN controls amplification, not whether an NGG shader uses a workgroup.
	const bool native_ngg = mesh_shader_enabled && !merged && data.type == Prospero::ShaderBinaryType::kGs &&
	                        regs.gs_regs.rsrc2.lds_size != 0;
	const bool use_mesh = (mesh_shader_enabled || emulate_merged_gs) && (merged || native_ngg);
	auto        params = GetShaderParams(
	    regs.es_regs.data_addr, hash,
	    std::span<const uint32_t>(regs.gs_user_sgpr.value, regs.gs_regs.rsrc2.user_sgpr), data,
	    use_mesh ? 8u : 0u);
	if (!use_mesh) {
		if (!ShaderGetStaticVertexInputInfo(regs.es_regs.data_addr, regs.gs_user_sgpr,
		                                    regs.gs_regs.rsrc2.user_sgpr, sh, data, info)) {
			EXIT("failed to prepare vertex shader program\n");
		}
		info.wave_size = (context.GetShaderStages() & 0x00400000u) != 0 ? 32u : 64u;
		info.lds_size_dwords = static_cast<uint32_t>(regs.gs_regs.rsrc2.lds_size) * 128u;
		return params;
	}
	// NGG user SGPRs start at s8; a separately compiled GS back half also receives
	// its user-data pointer in s0:s1.
	info                     = {};
	info.logical_stage       = ShaderType::Mesh;
	info.pa_cl_vs_out_cntl   = sh.m_paClVsOutCntl;
	auto& mesh               = info.mesh;
	mesh.emulate             = !mesh_shader_enabled;
	mesh.input_primitive     = static_cast<uint32_t>(user_config.GetPrimType());
	mesh.wave_size           = (context.GetShaderStages() & 0x00400000u) != 0 ? 32u : 64u;
	mesh.max_vertices        = sh.m_geMaxOutputPerSubgroup;
	mesh.provoking_vertex    = context.GetModeControl().provoking_vtx_last ? 2u : 0u;
	mesh.lds_size_dwords     = static_cast<uint32_t>(regs.gs_regs.rsrc2.lds_size) * 128u;
	mesh.scratch_size_dwords = data.scratch_size_dwords;
	const auto fast_launch = (context.GetShaderStages() >> 19u) & 3u;
	EXIT_NOT_IMPLEMENTED(fast_launch > 1u);
	mesh.fast_launch = fast_launch != 0;
	if (data.type == Prospero::ShaderBinaryType::kGsFront) {
		EXIT_IF(regs.gs_regs.data_addr == 0);
		const auto [back, back_hash] = ShaderGetMappedData(regs.gs_regs.data_addr, "ShaderGetInputInfoGS():");
		const auto back_params =
		    GetShaderParams(regs.gs_regs.data_addr, back_hash, {}, back);
		params.back_code = back_params.code;
		params.user_data[0] = static_cast<uint32_t>(regs.gs_regs.user_data_addr);
		params.user_data[1] = static_cast<uint32_t>(regs.gs_regs.user_data_addr >> 32u);
		const uint64_t hashes[] = {params.hash, back_params.hash};
		params.hash = XXH3_64bits(hashes, sizeof(hashes));
		mesh.scratch_size_dwords = std::max(mesh.scratch_size_dwords, back.scratch_size_dwords);
	}
	const auto& group = user_config.GetGeControl();
	if (mesh.fast_launch) {
		const auto& user_vgpr = user_config.GetGeUserVgprEn();
		EXIT_NOT_IMPLEMENTED(data.type != Prospero::ShaderBinaryType::kGs ||
		                     regs.gs_regs.rsrc1.gs_vgpr_component_count != 0u ||
		                     regs.gs_regs.rsrc2.es_vgpr_component_count != 1u ||
		                     user_config.GetPrimType() != Prospero::PrimitiveType::kPointList ||
		                     group.primitive_group_size != 1u || group.vertex_group_size != 1u ||
		                     user_vgpr.vgpr1 || user_vgpr.vgpr2 || user_vgpr.vgpr3 ||
		                     mesh.max_vertices != sh.m_vgtGsMaxVertOut);
	} else if (merged) {
		EXIT_NOT_IMPLEMENTED(regs.gs_regs.rsrc1.gs_vgpr_component_count != 3u ||
		                     regs.gs_regs.rsrc2.es_vgpr_component_count != 3u);
	}
	if ((user_config.GetPrimType() != Prospero::PrimitiveType::kPointList &&
	     user_config.GetPrimType() != Prospero::PrimitiveType::kLineList &&
	     user_config.GetPrimType() != Prospero::PrimitiveType::kLineStrip &&
	     user_config.GetPrimType() != Prospero::PrimitiveType::kTriFan &&
	     user_config.GetPrimType() != Prospero::PrimitiveType::kTriStrip &&
	     user_config.GetPrimType() != Prospero::PrimitiveType::kTriList) ||
	    sh.m_vgtGsOutPrimType != 2u || (!native_ngg && sh.m_vgtGsMaxVertOut < 3u) ||
	    group.vertex_group_size < mesh.InputPrimitiveSize() ||
	    mesh.max_vertices == 0u) {
		EXIT("unsupported GS assembly: input=%u output=%u vertices=%u GE=%u/%u max_output=%u\n",
		     mesh.input_primitive, sh.m_vgtGsOutPrimType, sh.m_vgtGsMaxVertOut,
		     group.primitive_group_size, group.vertex_group_size, mesh.max_vertices);
	}
	mesh.max_primitives = mesh.fast_launch ? mesh.max_vertices :
	                      native_ngg ? mesh.InputPrimitiveCount(mesh.max_vertices) :
	                      group.primitive_group_size * (sh.m_vgtGsMaxVertOut - 2u);
	mesh.primitives_per_group = std::min({static_cast<uint32_t>(group.primitive_group_size),
	                                      mesh.InputPrimitiveCount(group.vertex_group_size),
	                                      native_ngg ? mesh.max_primitives :
	                                          mesh.max_vertices / sh.m_vgtGsMaxVertOut});
	EXIT_IF(mesh.primitives_per_group == 0u);
	mesh.vertices_per_group = mesh.InputVertexCount(mesh.primitives_per_group);
	const auto threads = native_ngg && !mesh.fast_launch ? mesh.vertices_per_group : mesh.max_vertices;
	mesh.threads_num[0] = ((threads + mesh.wave_size - 1u) / mesh.wave_size) * mesh.wave_size;
	mesh.threads_num[1] = mesh.threads_num[2] = 1u;
	return params;
}

struct MergedHullSplit {
	ShaderRecompiler::MergedHullHalves halves;
	uint64_t                           local_hash   = 0;
	uint64_t                           control_hash = 0;
};

static const MergedHullSplit& ShaderSplitMergedHull(std::span<const uint32_t> code, uint64_t hash) {
	static std::mutex                                    mutex;
	static std::unordered_map<uint64_t, MergedHullSplit> splits;
	std::scoped_lock                                     lock(mutex);
	const auto [entry, inserted] = splits.try_emplace(hash);
	auto& split                  = entry->second;
	if (inserted) {
		split.halves = ShaderRecompiler::SplitMergedHullProgram(code);
		split.local_hash =
		    XXH3_64bits(split.halves.local.data(), split.halves.local.size() * sizeof(uint32_t));
		split.control_hash = XXH3_64bits(split.halves.control.data(),
		                                 split.halves.control.size() * sizeof(uint32_t));
	}
	return split;
}

std::array<ShaderParams, 3>
PrepareTessellationPrograms(const HW::VertexShaderInfo& regs, const HW::Context& context,
                            std::array<ShaderVertexInputInfo, 3>& input_info) {
	const auto& sh        = context.GetShaderRegisters();
	const auto [local, local_hash] = ShaderGetMappedData(regs.ls_regs.data_addr, "ShaderGetInputInfoLS():");
	const bool merged          = local.type == Prospero::ShaderBinaryType::kHs;
	const auto control_address = merged ? regs.ls_regs.data_addr : regs.hs_regs.data_addr;
	const auto [control, control_hash] =
	    merged ? ShaderMapEntry {local, local_hash}
		       : ShaderGetMappedData(control_address, "ShaderGetInputInfoHS():");
	const auto [evaluation, evaluation_hash] = ShaderGetMappedData(regs.es_regs.data_addr, "ShaderGetInputInfoTES():");
	EXIT_NOT_IMPLEMENTED((!merged && (local.type != Prospero::ShaderBinaryType::kHsFront ||
	                                  control.type != Prospero::ShaderBinaryType::kHsBack)) ||
	                     evaluation.type != Prospero::ShaderBinaryType::kGs);
	const auto stages = context.GetShaderStages();
	EXIT_NOT_IMPLEMENTED((stages & 0x4u) == 0);
	EXIT_IF(!merged && regs.hs_regs.user_data_addr == 0);

	const auto local_users      = std::span(regs.hs_user_sgpr.value, regs.hs_regs.rsrc2.user_sgpr);
	const auto evaluation_users = std::span(regs.gs_user_sgpr.value, regs.gs_regs.rsrc2.user_sgpr);
	std::array<ShaderParams, 3> params {
	    GetShaderParams(regs.ls_regs.data_addr, local_hash, local_users, local),
	    GetShaderParams(control_address, control_hash, local_users, control, 8u),
	    GetShaderParams(regs.es_regs.data_addr, evaluation_hash, evaluation_users, evaluation),
	};
	if (merged) {
		const auto& split = ShaderSplitMergedHull(params[0].code, local_hash);
		params[0].code    = split.halves.local;
		params[0].hash    = split.local_hash;
		params[1].code    = split.halves.control;
		params[1].hash    = split.control_hash;
	}
	// The fused HS back half receives its separate user-data address in s0:s1.
	// RDNA2 reserves s0:s7 before the native HS user SGPRs.
	params[1].user_data[0] = static_cast<uint32_t>(regs.hs_regs.user_data_addr);
	params[1].user_data[1] = static_cast<uint32_t>(regs.hs_regs.user_data_addr >> 32u);

	input_info = {};
	if (!ShaderGetStaticVertexInputInfo(regs.ls_regs.data_addr, regs.hs_user_sgpr,
	                                    regs.hs_regs.rsrc2.user_sgpr, sh, local, input_info[0])) {
		EXIT("failed to prepare local shader program\n");
	}
	// LS and HS share the HS wave; the TES runs in the GS wave.
	input_info[0].logical_stage       = ShaderType::Local;
	input_info[0].wave_size           = (stages & 0x00200000u) != 0 ? 32u : 64u;
	input_info[1].logical_stage       = ShaderType::TessellationControl;
	input_info[1].wave_size           = input_info[0].wave_size;
	input_info[1].scratch_size_dwords = control.scratch_size_dwords;
	input_info[2].logical_stage       = ShaderType::TessellationEvaluation;
	input_info[2].wave_size           = (stages & 0x00400000u) != 0 ? 32u : 64u;
	input_info[2].scratch_size_dwords = evaluation.scratch_size_dwords;
	input_info[2].pa_cl_vs_out_cntl   = sh.m_paClVsOutCntl;

	ShaderTessellationInputInfo tess {
	    .input_control_points  = (sh.m_vgtLsHsConfig >> 8u) & 0x3fu,
	    .output_control_points = (sh.m_vgtLsHsConfig >> 14u) & 0x3fu,
	    .domain                = sh.m_vgtTfParam & 0x3u,
	    .partitioning          = (sh.m_vgtTfParam >> 2u) & 0x3u,
	    .output_topology       = (sh.m_vgtTfParam >> 5u) & 0x3u,
	};
	EXIT_IF(tess.input_control_points == 0 || tess.input_control_points > 32 ||
	        tess.output_control_points == 0 || tess.output_control_points > 32);
	// Reflection decodes both programs; the key also covers the VGT fields cached in tess.
	const uint64_t key[] = {local_hash, control_hash,
	                        uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u | sh.m_vgtTfParam};
	{
		std::scoped_lock lock(g_tess_layouts_mutex);
		auto [entry, inserted] = g_tess_layouts.try_emplace(XXH3_64bits(key, sizeof(key)), tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(params[0].code, params[1].code,
			                                              entry->second);
		}
		tess = entry->second;
	}
	for (auto& stage: input_info) {
		stage.tess = tess;
	}
	return params;
}

ShaderParams PrepareProgram(
    const HW::PixelShaderInfo& regs, const HW::ShaderRegisters& sh,
    std::span<const Prospero::ColorComponentMapping, 8> target_export_mapping,
    ShaderPixelInputInfo&                               ps_info) {
	DebugGfx7PixelResources(regs);
	// Shaders bound by a PGM_LO write alone never reach the PGM_HI disassembly hook.
	ShaderDebugDisassembleGfx7(regs.ps_regs.data_addr, "ps");
	const auto [data, hash] = ShaderGetMappedData(regs.ps_regs.data_addr, "ShaderGetInputInfoPS():");
	ShaderGetStaticInputInfoPS(regs, sh, target_export_mapping, data, ps_info);

	return GetShaderParams(
	    regs.ps_regs.data_addr, hash,
	    std::span<const uint32_t>(regs.ps_user_sgpr.value, regs.ps_regs.rsrc2.user_sgpr), data);
}

ShaderParams PrepareProgram(const HW::ComputeShaderInfo& regs, const HW::ShaderRegisters& sh,
                            ShaderComputeInputInfo& info) {
	const auto [data, hash] = ShaderGetMappedData(regs.cs_regs.data_addr, "ShaderGetInputInfoCS():");
	ShaderDebugDisassembleGfx7(regs.cs_regs.data_addr, "cs");
	ShaderGetStaticInputInfoCS(regs, sh, data, info);
	return GetShaderParams(
	    regs.cs_regs.data_addr, hash,
	    std::span<const uint32_t>(regs.cs_user_sgpr.value, regs.cs_regs.user_sgpr), data);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void ShaderDbgDumpInputInfo(const ShaderVertexInputInfo& info) {
	KYTY_PROFILER_BLOCK("ShaderDbgDumpInputInfo(Vs)");

	LOGF("ShaderDbgDumpInputInfo()\n");

	LOGF("\t fetch_external = %s\n"
	     "\t fetch_embedded = %s\n",
	     info.fetch_external ? "true" : "false", info.fetch_embedded ? "true" : "false");

	for (int i = 0; i < info.resources_num; i++) {
		LOGF("\t input %d\n", i);

		const auto& r  = info.resources[i];
		const auto& rd = info.resources_dst[i];

		LOGF("\t\t register_start   = %d\n"
		     "\t\t registers_num    = %d\n"
		     "\t\t fetch_index      = %" PRIu32 "\n"
		     "\t\t buffer_index     = %d\n",
		     rd.register_start, rd.registers_num, rd.fetch_index, rd.buffer_index);
		LOGF("\t\t fields           = %08" PRIx32 "%08" PRIx32 "%08" PRIx32 "%08" PRIx32 "\n",
		     r.fields[3], r.fields[2], r.fields[1], r.fields[0]);
		LOGF("\t\t Base()           = %" PRIx64 "\n"
		     "\t\t Stride()         = %" PRIu16 "\n"
		     "\t\t SwizzleEnabled() = %s\n"
		     "\t\t NumRecords()     = %" PRIu32 "\n"
		     "\t\t DstSelX()        = %" PRIu8 "\n"
		     "\t\t DstSelY()        = %" PRIu8 "\n"
		     "\t\t DstSelZ()        = %" PRIu8 "\n"
		     "\t\t DstSelW()        = %" PRIu8 "\n",
		     r.Base48(), r.Stride(), r.SwizzleEnabled() ? "true" : "false", r.NumRecords(),
		     r.DstSelX(), r.DstSelY(), r.DstSelZ(), r.DstSelW());
		LOGF("\t\t Format()         = %" PRIu8 "\n"
		     "\t\t OutOfBounds()    = %" PRIu8 "\n",
		     r.RawFormat(), r.OutOfBounds());
		LOGF("\t\t AddTid()         = %s\n", r.AddTid() ? "true" : "false");
	}

	for (int i = 0; i < info.buffers_num; i++) {
		LOGF("\t buffer %d\n", i);

		const auto& r = info.buffers[i];
		LOGF("\t\t addr        = %" PRIx64 "\n"
		     "\t\t stride      = %" PRIu32 "\n"
		     "\t\t num_records = %" PRIu32 "\n"
		     "\t\t fetch_index = %" PRIu32 "\n",
		     r.addr, r.stride, r.num_records, r.fetch_index);
	}
}

void ShaderDbgDumpInputInfo(const ShaderPixelInputInfo& info) {
	KYTY_PROFILER_BLOCK("ShaderDbgDumpInputInfo(Ps)");

	LOGF("ShaderDbgDumpInputInfo()\n");

	LOGF("\t input_num            = %u\n"
	     "\t ps_system_input_base = %u\n"
	     "\t ps_unloaded_system_inputs = 0x%08" PRIx32 "\n"
	     "\t custom_interpolation_mask = 0x%08" PRIx32 "\n"
	     "\t ps_perspective_center_vgpr = %" PRIu32 "\n"
	     "\t ps_perspective_sample_vgpr = %" PRIu32 "\n"
	     "\t ps_perspective_centroid_vgpr = %" PRIu32 "\n"
	     "\t ps_pos_x             = %s\n"
	     "\t ps_pos_y             = %s\n"
	     "\t ps_pos_z             = %s\n"
	     "\t ps_pos_w             = %s\n"
	     "\t ps_front_face        = %s\n"
	     "\t ps_ancillary         = %s\n"
	     "\t ps_sample_shading    = %s\n"
	     "\t ps_no_perspective    = %s\n"
	     "\t ps_pixel_kill_enable = %s\n"
	     "\t ps_early_z           = %s\n"
	     "\t ps_execute_on_noop   = %s\n",
	     info.input_num, info.ps_system_input_base, info.ps_unloaded_system_inputs,
	     info.custom_interpolation_mask,
	     info.ps_perspective_center_vgpr, info.ps_perspective_sample_vgpr,
	     info.ps_perspective_centroid_vgpr,
	     info.ps_pos_x ? "true" : "false",
	     info.ps_pos_y ? "true" : "false", info.ps_pos_z ? "true" : "false",
	     info.ps_pos_w ? "true" : "false", info.ps_front_face ? "true" : "false",
	     info.ps_ancillary ? "true" : "false",
	     info.ps_sample_shading ? "true" : "false", info.ps_no_perspective ? "true" : "false",
	     info.ps_pixel_kill_enable ? "true" : "false", info.ps_early_z ? "true" : "false",
	     info.ps_execute_on_noop ? "true" : "false");

	for (uint32_t i = 0; i < info.input_num; i++) {
		LOGF("\t interpolator_settings[%u] = %u\n", i, info.interpolator_settings[i]);
	}
}

void ShaderDbgDumpInputInfo(const ShaderComputeInputInfo& info) {
	LOGF("ShaderDbgDumpInputInfo()\n");

	LOGF("\t workgroup_register = %d\n"
	     "\t thread_ids_num     = %d\n"
	     "\t wave_size          = %u\n"
	     "\t lds_size_dwords    = %u\n"
	     "\t threads_num        = {%u, %u, %u}\n"
	     "\t tg_size_en         = %s\n",
	     info.workgroup_register, info.thread_ids_num, info.wave_size, info.lds_size_dwords,
	     info.threads_num[0], info.threads_num[1], info.threads_num[2],
	     info.tg_size_en ? "true" : "false");
	LOGF("\t threadgroup_id     = {%s, %s, %s}\n", info.group_id[0] ? "true" : "false",
	     info.group_id[1] ? "true" : "false", info.group_id[2] ? "true" : "false");
}

} // namespace Libs::Graphics
