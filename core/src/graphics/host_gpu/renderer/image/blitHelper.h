// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <compare>
#include <cstdint>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
struct GraphicContext;

class BlitHelper final {
public:
	inline static constexpr auto ColorToMsDepthLayout =
	    vk::ImageLayout::eDepthStencilAttachmentOptimal;

	BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler);
	~BlitHelper();
	KYTY_CLASS_NO_COPY(BlitHelper);

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);
	// Draws sample 0 of each layer of a multisampled color image into a one-sample image of the
	// same format and extent (KytyPS5 pull request #2650).
	void CopyFirstSample(Image& source, Image& destination, uint32_t base_layer,
	                     uint32_t layer_count);
	// Copies every sample of a multisampled image into one of another format with the same sample
	// count (KytyPS5 pull request #2768): color through same-size uint formats, depth by value.
	void CopyMsaa(Image& source, Image& destination);

private:
	enum class Pass : uint8_t {
		ColorToMsDepth,
		FirstSampleFloat,
		FirstSampleUint,
		FirstSampleSint,
		MsaaUintToUint,
		MsaaFloatToUint,
		MsaaUintToDepth,
		MsaaFloatToDepth,
	};

	struct PipelineKey {
		Pass       pass    = Pass::ColorToMsDepth;
		uint32_t   samples = 1;
		vk::Format format  = vk::Format::eUndefined;

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	// Float, uint and sint first-sample copies, in Pass order.
	std::array<vk::ShaderModule, 3> m_first_sample_shaders {};
	// Multisampled cross-format copies, in Pass order.
	std::array<vk::ShaderModule, 4> m_ms_copy_shaders {};
	std::vector<Pipeline>   m_pipelines;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
