// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_SHADER_RECTLISTSHADER_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_RECTLISTSHADER_H_

#include <cstdint>
#include <vector>

namespace Libs::Graphics {

namespace ShaderRecompiler::IR {
struct ShaderInfo;
} // namespace ShaderRecompiler::IR

struct ShaderPixelInputInfo;
struct ShaderVertexInputInfo;

struct RectListShaders {
	std::vector<uint32_t> control;
	std::vector<uint32_t> evaluation;
};

// Locations at which a vertex shader compiled with ShaderVertexInputInfo::rect_list_builtins
// writes gl_Layer and gl_ViewportIndex for the generated stages: the first ones its parameters
// leave free. UINT32_MAX: not written, or no location is free (the output stays a built-in).
struct RectListBuiltinLocations {
	uint32_t layer          = UINT32_MAX;
	uint32_t viewport_index = UINT32_MAX;
};

RectListBuiltinLocations GetRectListBuiltinLocations(const ShaderRecompiler::IR::ShaderInfo& info);

RectListShaders BuildRectListShaders(const ShaderVertexInputInfo& vertex_info,
                                     const ShaderPixelInputInfo*  pixel_info);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_SHADER_RECTLISTSHADER_H_
