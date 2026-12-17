// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "graphics/host_gpu/renderer/image/blitHelper.h"

#include "common/assert.h"
#include "gpu_blit_shaders/gpu_blit_color_to_ms_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_first_sample_float_spv.h"
#include "gpu_blit_shaders/gpu_blit_first_sample_sint_spv.h"
#include "gpu_blit_shaders/gpu_blit_first_sample_uint_spv.h"
#include "gpu_blit_shaders/gpu_blit_fs_triangle_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_float_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_float_uint_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_uint_depth_spv.h"
#include "gpu_blit_shaders/gpu_blit_ms_copy_uint_uint_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics {

namespace {

// Push constants of gpu_blit_ms_copy.frag.
struct MsaaCopyParams {
	uint32_t src_transform;
	uint32_t dst_transform;
	uint32_t src_kind;
	uint32_t dst_kind;
};
static_assert(sizeof(MsaaCopyParams) == 16);

// The shader's depth kinds: 0 = D32 float, 1 = D16 unorm, 2 = D24 unorm.
[[nodiscard]] std::optional<uint32_t> MsaaDepthKind(vk::Format format) {
	switch (DepthAspectTransferFormat(format)) {
		case vk::Format::eD32Sfloat: return 0u;
		case vk::Format::eD16Unorm: return 1u;
		case vk::Format::eX8D24UnormPack32: return 2u;
		default: return std::nullopt;
	}
}

// A color image is sampled and attached through the uint format of its texel size, which makes
// the copy a bit-exact reinterpretation.
[[nodiscard]] vk::Format UintTexelFormat(uint32_t bytes) {
	switch (bytes) {
		case 1: return vk::Format::eR8Uint;
		case 2: return vk::Format::eR16Uint;
		case 4: return vk::Format::eR32Uint;
		case 8: return vk::Format::eR32G32Uint;
		case 16: return vk::Format::eR32G32B32A32Uint;
		default: EXIT("BlitHelper: unsupported multisample copy texel size %u\n", bytes);
	}
}

} // namespace

BlitHelper::BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_graphics(graphics), m_scheduler(scheduler) {
	vk::DescriptorSetLayoutBinding texture_binding {};
	texture_binding.binding         = 0;
	texture_binding.descriptorType  = vk::DescriptorType::eSampledImage;
	texture_binding.descriptorCount = 1;
	texture_binding.stageFlags      = vk::ShaderStageFlagBits::eFragment;

	vk::DescriptorSetLayoutCreateInfo descriptor_info {};
	descriptor_info.flags        = m_graphics.push_descriptors_enabled
	                                   ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                                   : vk::DescriptorSetLayoutCreateFlags {};
	descriptor_info.bindingCount = 1;
	descriptor_info.pBindings    = &texture_binding;
	RequireVulkanSuccess(m_graphics.device.createDescriptorSetLayout(&descriptor_info, nullptr,
	                                                                 &m_descriptor_layout),
	                     "create BlitHelper descriptor layout");

	// Only the multisampled copies push constants.
	const vk::PushConstantRange push_range {vk::ShaderStageFlagBits::eFragment, 0,
	                                        sizeof(MsaaCopyParams)};
	vk::PipelineLayoutCreateInfo layout_info {};
	layout_info.setLayoutCount         = 1;
	layout_info.pSetLayouts            = &m_descriptor_layout;
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges    = &push_range;
	RequireVulkanSuccess(
	    m_graphics.device.createPipelineLayout(&layout_info, nullptr, &m_pipeline_layout),
	    "create BlitHelper pipeline layout");

	m_vertex_shader   = CompileSPV(GPU_BLIT_FS_TRIANGLE_SPV, m_graphics.device);
	m_fragment_shader = CompileSPV(GPU_BLIT_COLOR_TO_MS_DEPTH_SPV, m_graphics.device);
	m_first_sample_shaders = {CompileSPV(GPU_BLIT_FIRST_SAMPLE_FLOAT_SPV, m_graphics.device),
	                          CompileSPV(GPU_BLIT_FIRST_SAMPLE_UINT_SPV, m_graphics.device),
	                          CompileSPV(GPU_BLIT_FIRST_SAMPLE_SINT_SPV, m_graphics.device)};
	m_ms_copy_shaders = {CompileSPV(GPU_BLIT_MS_COPY_UINT_UINT_SPV, m_graphics.device),
	                     CompileSPV(GPU_BLIT_MS_COPY_FLOAT_UINT_SPV, m_graphics.device),
	                     CompileSPV(GPU_BLIT_MS_COPY_UINT_DEPTH_SPV, m_graphics.device),
	                     CompileSPV(GPU_BLIT_MS_COPY_FLOAT_DEPTH_SPV, m_graphics.device)};
}

BlitHelper::~BlitHelper() {
	for (const auto& pipeline: m_pipelines) {
		m_graphics.device.destroyPipeline(pipeline.handle, nullptr);
	}
	for (const auto shader: m_first_sample_shaders) {
		if (shader != nullptr) {
			m_graphics.device.destroyShaderModule(shader, nullptr);
		}
	}
	for (const auto shader: m_ms_copy_shaders) {
		if (shader != nullptr) {
			m_graphics.device.destroyShaderModule(shader, nullptr);
		}
	}
	if (m_fragment_shader != nullptr) {
		m_graphics.device.destroyShaderModule(m_fragment_shader, nullptr);
	}
	if (m_vertex_shader != nullptr) {
		m_graphics.device.destroyShaderModule(m_vertex_shader, nullptr);
	}
	if (m_pipeline_layout != nullptr) {
		m_graphics.device.destroyPipelineLayout(m_pipeline_layout, nullptr);
	}
	if (m_descriptor_layout != nullptr) {
		m_graphics.device.destroyDescriptorSetLayout(m_descriptor_layout, nullptr);
	}
}

vk::Pipeline BlitHelper::GetPipeline(PipelineKey key) {
	const auto cached = std::ranges::find(m_pipelines, key, &Pipeline::key);
	if (cached != m_pipelines.end()) {
		return cached->handle;
	}

	const bool ms_copy = key.pass >= Pass::MsaaUintToUint;
	const bool color   = key.pass != Pass::ColorToMsDepth && key.pass != Pass::MsaaUintToDepth &&
	                   key.pass != Pass::MsaaFloatToDepth;
	const auto samples = vulkan_sample_count(key.samples);
	EXIT_IF(samples == vk::SampleCountFlagBits {} || key.format == vk::Format::eUndefined);

	std::array<vk::PipelineShaderStageCreateInfo, 2> stages {};
	stages[0].stage  = vk::ShaderStageFlagBits::eVertex;
	stages[0].module = m_vertex_shader;
	stages[0].pName  = "main";
	stages[1].stage  = vk::ShaderStageFlagBits::eFragment;
	stages[1].module =
	    ms_copy ? m_ms_copy_shaders[static_cast<size_t>(key.pass) -
	                                static_cast<size_t>(Pass::MsaaUintToUint)]
	    : key.pass == Pass::ColorToMsDepth
	        ? m_fragment_shader
	        : m_first_sample_shaders[static_cast<size_t>(key.pass) - 1u];
	stages[1].pName  = "main";

	vk::PipelineVertexInputStateCreateInfo vertex_input {};
	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	input_assembly.topology = vk::PrimitiveTopology::eTriangleList;
	vk::PipelineViewportStateCreateInfo viewport {};
	viewport.viewportCount = 1;
	viewport.scissorCount  = 1;
	vk::PipelineRasterizationStateCreateInfo rasterization {};
	rasterization.lineWidth = 1.0f;
	vk::PipelineMultisampleStateCreateInfo multisample {};
	multisample.rasterizationSamples = samples;
	if (ms_copy) {
		// One invocation per sample (the shader reads gl_SampleID).
		multisample.sampleShadingEnable = VK_TRUE;
		multisample.minSampleShading    = 1.0f;
	}
	vk::PipelineDepthStencilStateCreateInfo depth {};
	depth.depthTestEnable  = color ? VK_FALSE : VK_TRUE;
	depth.depthWriteEnable = color ? VK_FALSE : VK_TRUE;
	depth.depthCompareOp   = vk::CompareOp::eAlways;
	vk::PipelineColorBlendAttachmentState color_write {};
	color_write.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
	                             vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
	vk::PipelineColorBlendStateCreateInfo color_blend {};
	if (color) {
		color_blend.attachmentCount = 1;
		color_blend.pAttachments    = &color_write;
	}
	const std::array dynamic_states {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
	vk::PipelineDynamicStateCreateInfo dynamic {};
	dynamic.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic.pDynamicStates    = dynamic_states.data();

	vk::PipelineRenderingCreateInfo rendering {};
	if (color) {
		rendering.colorAttachmentCount    = 1;
		rendering.pColorAttachmentFormats = &key.format;
	} else {
		rendering.depthAttachmentFormat = key.format;
	}

	vk::GraphicsPipelineCreateInfo create {};
	create.pNext               = &rendering;
	create.stageCount          = static_cast<uint32_t>(stages.size());
	create.pStages             = stages.data();
	create.pVertexInputState   = &vertex_input;
	create.pInputAssemblyState = &input_assembly;
	create.pViewportState      = &viewport;
	create.pRasterizationState = &rasterization;
	create.pMultisampleState   = &multisample;
	create.pDepthStencilState  = &depth;
	create.pColorBlendState    = &color_blend;
	create.pDynamicState       = &dynamic;
	create.layout              = m_pipeline_layout;

	vk::Pipeline pipeline = nullptr;
	RequireVulkanSuccess(
	    m_graphics.device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &pipeline),
	    "create BlitHelper pipeline");
	m_pipelines.push_back({key, pipeline});
	return pipeline;
}

void BlitHelper::ReinterpretColorAsMsDepth(Image& source, Image& destination) {
	const auto& source_info      = source.info;
	const auto& destination_info = destination.info;
	EXIT_IF(DepthAspectTransferFormat(source_info.pixel_format) != vk::Format::eUndefined ||
	        DepthAspectTransferFormat(destination_info.pixel_format) == vk::Format::eUndefined ||
	        source_info.samples != 1 || destination_info.samples <= 1 ||
	        destination_info.samples > 4 || source.backing.image_type != vk::ImageType::e2D ||
	        destination.backing.image_type != vk::ImageType::e2D ||
	        source_info.extent.width != destination_info.extent.width ||
	        source_info.extent.height != destination_info.extent.height ||
	        source_info.extent.depth != 1 || destination_info.extent.depth != 1 ||
	        source.backing.image == nullptr || destination.backing.image == nullptr);
	m_scheduler.EndRendering();

	ImageViewInfo source_view_info {};
	source_view_info.format = source_info.pixel_format;
	source_view_info.type   = vk::ImageViewType::e2D;
	source_view_info.aspect = vk::ImageAspectFlagBits::eColor;
	source_view_info.usage  = vk::ImageUsageFlagBits::eSampled;
	const auto source_view  = source.FindView(source_view_info);

	ImageViewInfo destination_view_info {};
	destination_view_info.format = destination_info.pixel_format;
	destination_view_info.type   = vk::ImageViewType::e2D;
	destination_view_info.aspect = vk::ImageAspectFlagBits::eDepth;
	destination_view_info.usage  = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	const auto destination_view  = destination.FindView(destination_view_info);

	auto& command_buffer = m_scheduler.Current();
	auto  command        = command_buffer.Handle();
	source.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead, {},
	               command);
	destination.Transit(ColorToMsDepthLayout, vk::AccessFlagBits2::eDepthStencilAttachmentWrite, {},
	                    command);

	vk::RenderingAttachmentInfo depth_attachment {};
	depth_attachment.imageView               = destination_view;
	depth_attachment.imageLayout             = ColorToMsDepthLayout;
	depth_attachment.loadOp                  = vk::AttachmentLoadOp::eClear;
	depth_attachment.storeOp                 = vk::AttachmentStoreOp::eStore;
	depth_attachment.clearValue.depthStencil = {0.0f, 0};

	vk::RenderingInfo rendering {};
	rendering.renderArea.extent = {destination_info.extent.width, destination_info.extent.height};
	rendering.layerCount        = 1;
	rendering.pDepthAttachment  = &depth_attachment;
	command.beginRendering(&rendering);

	vk::DescriptorImageInfo descriptor_image {};
	descriptor_image.imageView   = source_view;
	descriptor_image.imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
	vk::WriteDescriptorSet descriptor_write {};
	descriptor_write.dstBinding      = 0;
	descriptor_write.descriptorCount = 1;
	descriptor_write.descriptorType  = vk::DescriptorType::eSampledImage;
	descriptor_write.pImageInfo      = &descriptor_image;
	BindDescriptorWrites(m_graphics.device, m_scheduler.Context().GetDescriptorHeap(), command,
	                     vk::PipelineBindPoint::eGraphics, m_pipeline_layout, m_descriptor_layout,
	                     std::span<vk::WriteDescriptorSet> {&descriptor_write, 1},
	                     m_graphics.push_descriptors_enabled);
	command.bindPipeline(vk::PipelineBindPoint::eGraphics,
	                     GetPipeline({Pass::ColorToMsDepth, destination_info.samples,
	                                  destination_info.pixel_format}));

	const vk::Viewport viewport {0.0f,
	                             0.0f,
	                             static_cast<float>(destination_info.extent.width),
	                             static_cast<float>(destination_info.extent.height),
	                             0.0f,
	                             1.0f};
	const vk::Rect2D   scissor {{0, 0},
	                            {destination_info.extent.width, destination_info.extent.height}};
	command.setViewport(0, 1, &viewport);
	command.setScissor(0, 1, &scissor);
	command.draw(3, 1, 0, 0);
	command.endRendering();
	// The helper pipeline has static state that invalidates the guest draw's dynamic state.
	m_scheduler.GetDynamicState().Invalidate();
}

// Adapted from KytyPS5 pull request #2650 (KytyPS5 contributors). A Vulkan resolve does not
// promise sample 0 (float formats may average), so a fragment pass fetches it.
void BlitHelper::CopyFirstSample(Image& source, Image& destination, uint32_t base_layer,
                                 uint32_t layer_count) {
	const auto& source_info      = source.info;
	const auto& destination_info = destination.info;
	EXIT_IF(source.backing.samples <= 1 || destination.backing.samples != 1 ||
	        source_info.pixel_format != destination_info.pixel_format ||
	        source.backing.image_type != vk::ImageType::e2D ||
	        destination.backing.image_type != vk::ImageType::e2D ||
	        source.backing.extent.width != destination.backing.extent.width ||
	        source.backing.extent.height != destination.backing.extent.height ||
	        base_layer + layer_count > destination.backing.layers ||
	        !(destination.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) ||
	        source.backing.image == nullptr || destination.backing.image == nullptr);
	m_scheduler.EndRendering();

	auto command = m_scheduler.Current().Handle();
	source.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead, {},
	               command);
	destination.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	                    vk::AccessFlagBits2::eColorAttachmentWrite, {}, command);

	const std::string_view numeric = vk::componentNumericFormat(source_info.pixel_format, 0);
	const auto pass = numeric == "UINT"   ? Pass::FirstSampleUint
	                  : numeric == "SINT" ? Pass::FirstSampleSint
	                                      : Pass::FirstSampleFloat;
	const auto width  = destination.backing.extent.width;
	const auto height = destination.backing.extent.height;
	const vk::Viewport viewport {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height),
	                             0.0f, 1.0f};
	const vk::Rect2D   scissor {{0, 0}, {width, height}};

	for (uint32_t layer = base_layer; layer < base_layer + layer_count; ++layer) {
		ImageViewInfo source_view_info {};
		source_view_info.format     = source_info.pixel_format;
		source_view_info.base_layer = layer;
		const auto source_view      = source.FindView(source_view_info);

		ImageViewInfo destination_view_info {};
		destination_view_info.format     = destination_info.pixel_format;
		destination_view_info.usage      = vk::ImageUsageFlagBits::eColorAttachment;
		destination_view_info.base_layer = layer;
		const auto destination_view      = destination.FindView(destination_view_info);

		vk::RenderingAttachmentInfo color_attachment {};
		color_attachment.imageView   = destination_view;
		color_attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
		color_attachment.loadOp      = vk::AttachmentLoadOp::eDontCare;
		color_attachment.storeOp     = vk::AttachmentStoreOp::eStore;

		vk::RenderingInfo rendering {};
		rendering.renderArea.extent    = vk::Extent2D {width, height};
		rendering.layerCount           = 1;
		rendering.colorAttachmentCount = 1;
		rendering.pColorAttachments    = &color_attachment;
		command.beginRendering(&rendering);

		vk::DescriptorImageInfo descriptor_image {};
		descriptor_image.imageView   = source_view;
		descriptor_image.imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
		vk::WriteDescriptorSet descriptor_write {};
		descriptor_write.dstBinding      = 0;
		descriptor_write.descriptorCount = 1;
		descriptor_write.descriptorType  = vk::DescriptorType::eSampledImage;
		descriptor_write.pImageInfo      = &descriptor_image;
		BindDescriptorWrites(m_graphics.device, m_scheduler.Context().GetDescriptorHeap(), command,
		                     vk::PipelineBindPoint::eGraphics, m_pipeline_layout, m_descriptor_layout,
		                     std::span<vk::WriteDescriptorSet> {&descriptor_write, 1},
		                     m_graphics.push_descriptors_enabled);
		command.bindPipeline(vk::PipelineBindPoint::eGraphics,
		                     GetPipeline({pass, 1, destination_info.pixel_format}));
		command.setViewport(0, 1, &viewport);
		command.setScissor(0, 1, &scissor);
		command.draw(3, 1, 0, 0);
		command.endRendering();
	}
	destination.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead,
	                    {}, command);
	// The helper pipeline has static state that invalidates the guest draw's dynamic state.
	m_scheduler.GetDynamicState().Invalidate();
}

// Adapted from KytyPS5 pull request #2768 (KytyPS5 contributors). Transport Fever 2 copies
// multisampled images between formats; a buffer copy cannot hold samples, so a fragment pass
// with one invocation per sample writes them.
void BlitHelper::CopyMsaa(Image& source, Image& destination) {
	const auto& src = source.backing;
	const auto& dst = destination.backing;
	EXIT_IF(src.samples <= 1 || src.samples != dst.samples || src.image_type != vk::ImageType::e2D ||
	        dst.image_type != vk::ImageType::e2D || src.mip_levels != 1 || dst.mip_levels != 1 ||
	        source.info.IsBlock() || destination.info.IsBlock() || src.image == nullptr ||
	        dst.image == nullptr);
	const auto src_depth = MsaaDepthKind(src.format);
	const auto dst_depth = MsaaDepthKind(dst.format);
	// A fragment shader cannot write stencil, and the depth source path reads only depth.
	if (src.format == vk::Format::eS8Uint || dst.format == vk::Format::eS8Uint) {
		EXIT("TextureCache: multisample stencil-only image copy is unsupported\n");
	}
	const bool src_color = !src_depth;
	const bool dst_color = !dst_depth;
	const auto texel_bytes = [](const Image& image) {
		const auto depth_bytes = DepthAspectTransferBytes(image.backing.format);
		return depth_bytes != 0 ? depth_bytes : image.info.bytes_per_block;
	};
	// Depth to depth converts by value; a color side must match the other side's texel size.
	vk::Format uint_format = vk::Format::eUndefined;
	if (src_color || dst_color) {
		if (texel_bytes(source) != texel_bytes(destination)) {
			EXIT("TextureCache: cross-format multisample image copy between %u- and %u-byte texels "
			     "is unsupported\n",
			     texel_bytes(source), texel_bytes(destination));
		}
		uint_format = UintTexelFormat(src_color ? texel_bytes(source) : texel_bytes(destination));
		// Integer formats may support fewer sample counts than the images' own formats.
		const auto sample_count = vulkan_sample_count(src.samples);
		for (const auto usage: {vk::ImageUsageFlagBits::eSampled, vk::ImageUsageFlagBits::eColorAttachment}) {
			vk::ImageFormatProperties properties {};
			if (m_graphics.GetImageFormatProperties(uint_format, vk::ImageType::e2D,
			                                        vk::ImageTiling::eOptimal, usage, {},
			                                        &properties) != vk::Result::eSuccess ||
			    (properties.sampleCounts & sample_count) == vk::SampleCountFlags {}) {
				EXIT("TextureCache: %s does not support %u samples for a multisample copy\n",
				     vk::to_string(uint_format).c_str(), src.samples);
			}
		}
	}
	EXIT_IF(dst_color ? !(dst.usage & vk::ImageUsageFlagBits::eColorAttachment)
	                  : !(dst.usage & vk::ImageUsageFlagBits::eDepthStencilAttachment));
	const Pass pass = dst_color ? (src_color ? Pass::MsaaUintToUint : Pass::MsaaFloatToUint)
	                            : (src_color ? Pass::MsaaUintToDepth : Pass::MsaaFloatToDepth);
	const auto attachment_format = dst_color ? uint_format : dst.format;
	const auto attachment_layout = dst_color ? vk::ImageLayout::eColorAttachmentOptimal
	                                         : ColorToMsDepthLayout;
	m_scheduler.EndRendering();

	auto command = m_scheduler.Current().Handle();
	source.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderRead, {},
	               command);
	destination.Transit(attachment_layout,
	                    dst_color ? vk::AccessFlagBits2::eColorAttachmentWrite
	                              : vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
	                    {}, command);

	const auto pipeline = GetPipeline({pass, src.samples, attachment_format});
	// The copy covers the overlap of both images, like an image copy of the cached extent.
	const auto width  = std::min(src.extent.width, dst.extent.width);
	const auto height = std::min(src.extent.height, dst.extent.height);
	const auto layers = std::min(src.layers, dst.layers);
	EXIT_IF(width == 0 || height == 0 || layers == 0);
	const vk::Viewport viewport {0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height),
	                             0.0f, 1.0f};
	const vk::Rect2D   scissor {{0, 0}, {width, height}};
	const MsaaCopyParams params {static_cast<uint32_t>(source.info.GetColorTransform()),
	                             static_cast<uint32_t>(destination.info.GetColorTransform()),
	                             src_depth.value_or(0u), dst_depth.value_or(0u)};

	for (uint32_t layer = 0; layer < layers; layer++) {
		ImageViewInfo source_view_info {};
		source_view_info.format     = src_color ? uint_format : src.format;
		source_view_info.aspect     = src_color ? vk::ImageAspectFlagBits::eColor
		                                        : vk::ImageAspectFlagBits::eDepth;
		source_view_info.base_layer = layer;
		const auto source_view      = source.FindView(source_view_info);

		ImageViewInfo destination_view_info {};
		destination_view_info.format     = attachment_format;
		destination_view_info.aspect     = dst_color ? vk::ImageAspectFlagBits::eColor
		                                             : vk::ImageAspectFlagBits::eDepth;
		destination_view_info.usage      = dst_color ? vk::ImageUsageFlagBits::eColorAttachment
		                                             : vk::ImageUsageFlagBits::eDepthStencilAttachment;
		destination_view_info.base_layer = layer;
		const auto destination_view      = destination.FindView(destination_view_info);

		vk::RenderingAttachmentInfo attachment {};
		attachment.imageView   = destination_view;
		attachment.imageLayout = attachment_layout;
		// Every sample of the render area is written.
		attachment.loadOp      = vk::AttachmentLoadOp::eDontCare;
		attachment.storeOp     = vk::AttachmentStoreOp::eStore;

		vk::RenderingInfo rendering {};
		rendering.renderArea.extent = vk::Extent2D {width, height};
		rendering.layerCount        = 1;
		if (dst_color) {
			rendering.colorAttachmentCount = 1;
			rendering.pColorAttachments    = &attachment;
		} else {
			rendering.pDepthAttachment = &attachment;
		}
		command.beginRendering(&rendering);

		vk::DescriptorImageInfo descriptor_image {};
		descriptor_image.imageView   = source_view;
		descriptor_image.imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
		vk::WriteDescriptorSet descriptor_write {};
		descriptor_write.dstBinding      = 0;
		descriptor_write.descriptorCount = 1;
		descriptor_write.descriptorType  = vk::DescriptorType::eSampledImage;
		descriptor_write.pImageInfo      = &descriptor_image;
		BindDescriptorWrites(m_graphics.device, m_scheduler.Context().GetDescriptorHeap(), command,
		                     vk::PipelineBindPoint::eGraphics, m_pipeline_layout, m_descriptor_layout,
		                     std::span<vk::WriteDescriptorSet> {&descriptor_write, 1},
		                     m_graphics.push_descriptors_enabled);
		command.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline);
		command.pushConstants(m_pipeline_layout, vk::ShaderStageFlagBits::eFragment, 0,
		                      sizeof(params), &params);
		command.setViewport(0, 1, &viewport);
		command.setScissor(0, 1, &scissor);
		command.draw(3, 1, 0, 0);
		command.endRendering();
	}
	// The helper pipeline has static state that invalidates the guest draw's dynamic state.
	m_scheduler.GetDynamicState().Invalidate();
}

} // namespace Libs::Graphics
