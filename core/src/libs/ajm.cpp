// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "common/assert.h"
#include "common/common.h"
#include "common/logging/log.h"
#include "libs/ajm/aac_decoder.h"
#include "libs/ajm/atrac9_decoder.h"
#include "libs/ajm/decoder.h"
#include "libs/ajm/mp3_decoder.h"
#include "libs/ajm/opus_decoder.h"
#include "libs/ajm/resampler.h"
#include "libs/audio.h"
#include "libs/errno.h"
#include "libs/libs.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Audio::Ajm {

LIB_NAME("Ajm", "Ajm");

struct AjmBatchInfo {
	void*       buffer;
	size_t      offset;
	size_t      size;
	void*       last_good_job;
	const void* last_good_job_ra;
};

struct AjmBatchError {
	int         error_code;
	const void* job_addr;
	uint32_t    cmd_offset;
	const void* job_ra;
};

struct AjmBuffer {
	void*  address;
	size_t size;
};

struct AjmSidebandResult {
	int32_t result;
	int32_t internal_result;
};

struct AjmSidebandStream {
	int32_t  size_consumed;
	int32_t  size_produced;
	uint64_t total_decoded_samples;
};

struct AjmSidebandMFrame {
	uint32_t num_frames;
	uint32_t reserved;
};

struct AjmGetStatisticsResult {
	AjmSidebandResult result;
	float             engine_usage_batch;
	float             engine_usage_interval[3];
	uint32_t          memory[6];
};

enum class AjmCodec : uint32_t {
	DecMp3           = 0,
	DecAt9           = 1,
	DecM4aac         = 2,
	DecUnknownNewABI = 14,
	DecOpus          = 24,
};

constexpr int32_t AJM_ERROR_INVALID_CONTEXT     = static_cast<int32_t>(0x80930002u);
constexpr int32_t AJM_ERROR_INVALID_PARAMETER   = static_cast<int32_t>(0x80930005u);
constexpr int32_t AJM_ERROR_OUT_OF_RESOURCES    = static_cast<int32_t>(0x80930007u);
constexpr int32_t AJM_ERROR_CODEC_NOT_SUPPORTED = static_cast<int32_t>(0x80930008u);
constexpr int32_t AJM_ERROR_JOB_CREATION        = static_cast<int32_t>(0x80930012u);
constexpr size_t  AJM_JOB_CONTROL_SIZE          = 48;
constexpr size_t  AJM_JOB_RUN_SIZE              = 64;
constexpr size_t  AJM_JOB_GET_STATISTICS_SIZE =
    sizeof(uint32_t) + sizeof(float) * 3 + 8 + AJM_JOB_RUN_SIZE;
constexpr size_t AJM_JOB_SET_RESAMPLE_PARAMETERS_SIZE =
    sizeof(float) * 2 + sizeof(uint32_t) + 12 + AJM_JOB_CONTROL_SIZE;
constexpr size_t   AJM_SIDEBAND_RESULT_SIZE           = sizeof(AjmSidebandResult);
constexpr size_t   AJM_SIDEBAND_STREAM_SIZE           = sizeof(AjmSidebandStream);
constexpr size_t   AJM_SIDEBAND_MFRAME_SIZE           = sizeof(AjmSidebandMFrame);
constexpr size_t   AJM_SIDEBAND_FORMAT_SIZE           = sizeof(AjmSidebandFormat);
constexpr size_t   AJM_SIDEBAND_GAPLESS_SIZE          = sizeof(AjmSidebandGaplessDecode);
constexpr size_t   AJM_SIDEBAND_RESAMPLE_INFO_SIZE    = sizeof(AjmSidebandResampleInfo);
constexpr uint64_t AJM_FLAG_RUN_GET_CODEC_INFO        = 1ull << 11u;
constexpr uint64_t AJM_FLAG_RUN_MULTIPLE_FRAMES       = 1ull << 12u;
constexpr uint64_t AJM_FLAG_CONTROL_RESET             = 1ull << 13u;
constexpr uint64_t AJM_FLAG_CONTROL_INITIALIZE        = 1ull << 14u;
constexpr uint64_t AJM_FLAG_CONTROL_RESAMPLE          = 1ull << 15u;
constexpr uint64_t AJM_FLAG_CONTROL_RESAMPLE_EX       = 1ull << 16u;
constexpr uint64_t AJM_FLAG_SIDEBAND_RESAMPLE_INFO    = 1ull << 44u;
constexpr uint64_t AJM_FLAG_SIDEBAND_GAPLESS          = 1ull << 45u;
constexpr uint64_t AJM_FLAG_SIDEBAND_FORMAT           = 1ull << 46u;
constexpr uint64_t AJM_FLAG_SIDEBAND_STREAM           = 1ull << 47u;
constexpr uint64_t AJM_INSTANCE_FLAG_FORMAT_OFFSET    = 7u;
constexpr uint64_t AJM_INSTANCE_FLAG_FORMAT_MASK      = 0x7u;
constexpr uint64_t AJM_INSTANCE_FLAG_MAX_CHANNEL_MASK = 0x7fu;

constexpr uint32_t AJM_INSTANCE_SLOT_BITS = 14u;
constexpr uint32_t AJM_MAX_INSTANCES      = (1u << AJM_INSTANCE_SLOT_BITS) - 1u;

static std::atomic_uint32_t g_ajm_next_batch {1};

static uint32_t AjmGetFlagChannelCount(uint64_t flags) {
	return static_cast<uint32_t>(flags & AJM_INSTANCE_FLAG_MAX_CHANNEL_MASK);
}

static AjmSampleEncoding AjmGetFlagSampleEncoding(uint64_t flags) {
	const auto encoding = static_cast<uint32_t>((flags >> AJM_INSTANCE_FLAG_FORMAT_OFFSET) &
	                                            AJM_INSTANCE_FLAG_FORMAT_MASK);
	switch (encoding) {
		case static_cast<uint32_t>(AjmSampleEncoding::S16): return AjmSampleEncoding::S16;
		case static_cast<uint32_t>(AjmSampleEncoding::S32): return AjmSampleEncoding::S32;
		case static_cast<uint32_t>(AjmSampleEncoding::Float): return AjmSampleEncoding::Float;
		default: EXIT("unsupported AJM PCM sample encoding %u\n", encoding);
	}
	return AjmSampleEncoding::S16;
}

static const char* AjmCodecName(uint32_t codec) {
	switch (codec) {
		case static_cast<uint32_t>(AjmCodec::DecMp3): return "MP3 decoder";
		case static_cast<uint32_t>(AjmCodec::DecAt9): return "ATRAC9 decoder";
		case static_cast<uint32_t>(AjmCodec::DecM4aac): return "MPEG4-AAC decoder";
		case 3: return "CELP8 decoder";
		case 4: return "CELP8 encoder";
		case 12: return "CELP16 decoder";
		case 13: return "CELP16 encoder";
		case 22: return "HE-VAG decoder";
		case 23: return "LPCM decoder";
		case static_cast<uint32_t>(AjmCodec::DecOpus): return "Opus decoder";
		default: return "unknown";
	}
}

static_assert(sizeof(AjmDecAt9ConfigDataInfo) == 20);

int KYTY_SYSV_ABI AjmDecAt9ParseConfigData(const void*              config_data,
                                           AjmDecAt9ConfigDataInfo* config_info) {
	PRINT_NAME();
	if (config_data == nullptr || config_info == nullptr) {
		return AJM_ERROR_INVALID_PARAMETER;
	}

	Atrac9CodecInfo codec_info {};
	if (!AjmAt9GetCodecInfo(static_cast<const uint8_t*>(config_data), codec_info)) {
		return AJM_ERROR_INVALID_PARAMETER;
	}

	config_info->channels                  = static_cast<uint32_t>(codec_info.channels);
	config_info->sample_rate               = static_cast<uint32_t>(codec_info.samplingRate);
	config_info->frame_samples_per_channel = static_cast<uint32_t>(codec_info.frameSamples);
	config_info->superframe_samples_per_channel =
	    static_cast<uint32_t>(codec_info.frameSamples) *
	    static_cast<uint32_t>(codec_info.framesInSuperframe);
	config_info->superframe_size = static_cast<uint32_t>(codec_info.superframeSize);
	return OK;
}

static_assert(sizeof(AjmDecMp3ParseFrameInfo) == 40);

int KYTY_SYSV_ABI AjmDecMp3ParseFrame(const void* bitstream, size_t size, int parse_ofl,
                                      AjmDecMp3ParseFrameInfo* frame_info) {
	PRINT_NAME();
	LOGF("\t size = %zu, parse_ofl = %d\n", size, parse_ofl);
	if (frame_info == nullptr) {
		return AJM_ERROR_INVALID_PARAMETER;
	}

	AjmMp3FrameHeader header {};
	if (!AjmParseMp3Header(static_cast<const uint8_t*>(bitstream), size, &header)) {
		return AJM_ERROR_INVALID_PARAMETER;
	}

	*frame_info = {header.frame_size, header.num_channels, header.samples_per_channel,
	               header.bitrate, header.sample_rate};
	return OK;
}

struct AjmInstanceState {
	uint32_t                    context = 0;
	uint32_t                    codec   = 0;
	uint64_t                    flags   = 0;
	AjmGaplessState             gapless;
	std::unique_ptr<AjmDecoder> decoder;
	AjmResampler                resampler;
};

static std::recursive_mutex                           g_ajm_instances_mutex;
static std::unordered_map<uint32_t, AjmInstanceState> g_ajm_instances;
static uint32_t                                       g_ajm_last_instance_slot = 0;

static bool AjmCodecIsSupported(uint32_t codec) {
	return codec == static_cast<uint32_t>(AjmCodec::DecMp3) ||
	       codec == static_cast<uint32_t>(AjmCodec::DecAt9) ||
	       codec == static_cast<uint32_t>(AjmCodec::DecM4aac) ||
	       codec == static_cast<uint32_t>(AjmCodec::DecOpus) ||
	       codec == static_cast<uint32_t>(AjmCodec::DecUnknownNewABI);
}

static bool AjmLogCodecSupport(uint32_t codec) {
	const auto supported = AjmCodecIsSupported(codec);
	if (supported) {
		static std::atomic_bool logged {false};
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			std::printf("AJM codec=%u, name=%s\n", codec, AjmCodecName(codec));
		}
	} else {
		std::printf("AJM codec=%u, name=%s\n", codec, AjmCodecName(codec));
		std::printf("AJM unsupported codec=%u (%s)\n", codec, AjmCodecName(codec));
	}
	return supported;
}

static std::unique_ptr<AjmDecoder> AjmCreateDecoder(uint32_t codec, uint64_t flags) {
	if (!AjmCodecIsSupported(codec)) {
		return {};
	}

	auto channels = AjmGetFlagChannelCount(flags);
	if (channels == 0) {
		channels = 2;
	}

	const auto encoding = AjmGetFlagSampleEncoding(flags);
	switch (codec) {
		case static_cast<uint32_t>(AjmCodec::DecMp3):
			return std::make_unique<AjmMp3Decoder>(channels, 48000, encoding, flags);
		case static_cast<uint32_t>(AjmCodec::DecAt9):
			return std::make_unique<AjmAt9Decoder>(channels, 48000, encoding, flags);
		case static_cast<uint32_t>(AjmCodec::DecM4aac):
			return std::make_unique<AjmAacDecoder>(channels, 48000, encoding, flags);
		case static_cast<uint32_t>(AjmCodec::DecOpus):
			return std::make_unique<AjmOpusDecoder>(channels, encoding);
		default: break;
	}

	return {};
}

static AjmInstanceState* AjmFindInstanceLocked(uint32_t instance) {
	const auto it = g_ajm_instances.find(instance);
	if (it == g_ajm_instances.end()) {
		return nullptr;
	}
	return &it->second;
}

using AjmJobs = std::map<size_t, std::function<void()>>;

static std::mutex                               g_ajm_batches_mutex;
static std::unordered_map<const void*, AjmJobs> g_ajm_batches;
static uint32_t                                 g_ajm_users = 0;

template <typename T>
static std::vector<T> AjmCopyInput(const T* data, size_t count) {
	return data != nullptr ? std::vector<T>(data, data + count) : std::vector<T>();
}

static uint8_t* AjmReserveJob(AjmBatchInfo* info, size_t job_size) {
	EXIT_NOT_IMPLEMENTED(info == nullptr);

	if (info->offset + job_size > info->size) {
		return nullptr;
	}

	auto* job              = static_cast<uint8_t*>(info->buffer) + info->offset;
	info->last_good_job    = job;
	info->last_good_job_ra = nullptr;
	info->offset += job_size;

	std::memset(job, 0, job_size);

	return job;
}

static int AjmAppendJob(AjmBatchInfo* info, size_t job_size, const char* name,
                        std::function<void()> run) {
	const auto offset = info->offset;
	auto*      job    = AjmReserveJob(info, job_size);
	if (job == nullptr) {
		LOGF("\t %s: not enough batch space, offset=0x%016" PRIx64 ", size=0x%016" PRIx64
		     ", job=0x%016" PRIx64 "\n",
		     name, static_cast<uint64_t>(info->offset), static_cast<uint64_t>(info->size),
		     static_cast<uint64_t>(job_size));
		return AJM_ERROR_JOB_CREATION;
	}

	std::scoped_lock lock(g_ajm_batches_mutex);
	auto&            jobs = g_ajm_batches[info->buffer];
	jobs.erase(jobs.lower_bound(offset), jobs.end());
	jobs.emplace(offset, std::move(run));
	return OK;
}

static void AjmRunJobs(const AjmBatchInfo& info) {
	AjmJobs jobs;
	{
		std::scoped_lock lock(g_ajm_batches_mutex);
		if (const auto it = g_ajm_batches.find(info.buffer); it != g_ajm_batches.end()) {
			jobs = it->second;
		}
	}
	for (const auto& [offset, run]: jobs) {
		if (offset < info.offset) {
			run();
		}
	}
}

static int32_t AjmClampInt32(size_t value) {
	return static_cast<int32_t>(
	    std::min<size_t>(value, static_cast<size_t>(std::numeric_limits<int32_t>::max())));
}

static void AjmWriteResult(void* result, size_t size, const AjmDecodeResult& decode_result = {}) {
	if (result == nullptr || size == 0) {
		return;
	}

	std::memset(result, 0, size);

	if (size >= AJM_SIDEBAND_RESULT_SIZE) {
		auto* sideband            = static_cast<AjmSidebandResult*>(result);
		sideband->result          = decode_result.result;
		sideband->internal_result = decode_result.internal_result;
	}
}

static void AjmWriteStreamResult(void* result, size_t result_size,
                                 const AjmDecodeResult& decode_result, bool multiple_frames) {
	if (result == nullptr) {
		return;
	}

	AjmWriteResult(result, result_size, decode_result);

	if (result_size >= AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_STREAM_SIZE) {
		auto* stream          = reinterpret_cast<AjmSidebandStream*>(static_cast<uint8_t*>(result) +
		                                                             AJM_SIDEBAND_RESULT_SIZE);
		stream->size_consumed = AjmClampInt32(decode_result.input_consumed);
		stream->size_produced = AjmClampInt32(decode_result.output_written);
		stream->total_decoded_samples = decode_result.total_decoded_samples;
	}

	if (multiple_frames && result_size >= AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_STREAM_SIZE +
	                                          AJM_SIDEBAND_MFRAME_SIZE) {
		auto* mframe = reinterpret_cast<AjmSidebandMFrame*>(
		    static_cast<uint8_t*>(result) + AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_STREAM_SIZE);
		mframe->num_frames = decode_result.frames;
	}
}

static void AjmWriteFormat(void* result, size_t result_size, const AjmSidebandFormat& format,
                           const AjmDecodeResult& decode_result = {}) {
	if (result == nullptr || result_size < AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_FORMAT_SIZE) {
		AjmWriteResult(result, result_size, decode_result);
		return;
	}

	AjmWriteResult(result, result_size, decode_result);

	auto* format_output = reinterpret_cast<AjmSidebandFormat*>(static_cast<uint8_t*>(result) +
	                                                           AJM_SIDEBAND_RESULT_SIZE);
	*format_output      = format;
}

static void AjmWriteCodecInfo(AjmDecoder* decoder, void* result, size_t result_size,
                              const AjmDecodeResult& decode_result) {
	if (decoder == nullptr || result == nullptr || result_size <= AJM_SIDEBAND_RESULT_SIZE) {
		return;
	}
	decoder->WriteCodecInfo(static_cast<uint8_t*>(result) + AJM_SIDEBAND_RESULT_SIZE,
	                        result_size - AJM_SIDEBAND_RESULT_SIZE, decode_result);
}

static void AjmWriteSideband(uint64_t flags, void* sideband_output, size_t sideband_output_size,
                             AjmDecoder* decoder, const AjmGaplessState* gapless,
                             const AjmDecodeResult& decode_result) {
	if (sideband_output == nullptr || sideband_output_size == 0) {
		return;
	}

	AjmWriteResult(sideband_output, sideband_output_size, decode_result);

	size_t offset = AJM_SIDEBAND_RESULT_SIZE;

	if ((flags & AJM_FLAG_SIDEBAND_STREAM) != 0 &&
	    offset + AJM_SIDEBAND_STREAM_SIZE <= sideband_output_size) {
		auto* stream =
		    reinterpret_cast<AjmSidebandStream*>(static_cast<uint8_t*>(sideband_output) + offset);
		stream->size_consumed         = AjmClampInt32(decode_result.input_consumed);
		stream->size_produced         = AjmClampInt32(decode_result.output_written);
		stream->total_decoded_samples = decode_result.total_decoded_samples;
		offset += AJM_SIDEBAND_STREAM_SIZE;
	}

	if ((flags & AJM_FLAG_SIDEBAND_FORMAT) != 0 &&
	    offset + AJM_SIDEBAND_FORMAT_SIZE <= sideband_output_size) {
		auto* format =
		    reinterpret_cast<AjmSidebandFormat*>(static_cast<uint8_t*>(sideband_output) + offset);
		*format = decode_result.format;
		offset += AJM_SIDEBAND_FORMAT_SIZE;
	}

	if ((flags & AJM_FLAG_SIDEBAND_GAPLESS) != 0 &&
	    offset + AJM_SIDEBAND_GAPLESS_SIZE <= sideband_output_size) {
		auto* gapless_output = reinterpret_cast<AjmSidebandGaplessDecode*>(
		    static_cast<uint8_t*>(sideband_output) + offset);
		if (gapless != nullptr) {
			*gapless_output = gapless->current;
		}
		offset += AJM_SIDEBAND_GAPLESS_SIZE;
	}

	if ((flags & AJM_FLAG_SIDEBAND_RESAMPLE_INFO) != 0 &&
	    offset + AJM_SIDEBAND_RESAMPLE_INFO_SIZE <= sideband_output_size) {
		auto* info = reinterpret_cast<AjmSidebandResampleInfo*>(
		    static_cast<uint8_t*>(sideband_output) + offset);
		*info = decode_result.resample_info;
		offset += AJM_SIDEBAND_RESAMPLE_INFO_SIZE;
	}

	if ((flags & AJM_FLAG_RUN_GET_CODEC_INFO) != 0 && decoder != nullptr) {
		const auto codec_info_size = decoder->CodecInfoSize();
		if (offset + codec_info_size <= sideband_output_size) {
			decoder->WriteCodecInfo(static_cast<uint8_t*>(sideband_output) + offset,
			                        sideband_output_size - offset, decode_result);
			offset += codec_info_size;
		}
	}

	if ((flags & AJM_FLAG_RUN_MULTIPLE_FRAMES) != 0 &&
	    offset + AJM_SIDEBAND_MFRAME_SIZE <= sideband_output_size) {
		auto* mframe =
		    reinterpret_cast<AjmSidebandMFrame*>(static_cast<uint8_t*>(sideband_output) + offset);
		mframe->num_frames = decode_result.frames;
	}
}

static bool AjmCodecIsValid(uint32_t codec) {
	switch (codec) {
		case static_cast<uint32_t>(AjmCodec::DecMp3):
		case static_cast<uint32_t>(AjmCodec::DecAt9):
		case static_cast<uint32_t>(AjmCodec::DecM4aac):
		case 3:
		case 4:
		case 12:
		case 13:
		case static_cast<uint32_t>(AjmCodec::DecUnknownNewABI):
		case 22:
		case 23:
		case static_cast<uint32_t>(AjmCodec::DecOpus): return true;
		default: return false;
	}
}

static AjmDecodeResult AjmDecodeInstance(uint32_t instance, const void* input, size_t input_size,
                                         void* output, size_t output_size, bool multiple_frames) {
	std::scoped_lock lock(g_ajm_instances_mutex);
	auto*            state = AjmFindInstanceLocked(instance);
	if (state == nullptr || state->decoder == nullptr) {
		AjmDecodeResult result {};
		result.result = AJM_RESULT_INVALID_PARAMETER;
		return result;
	}

	// The resampler requires one complete decoded packet per decoder call.
	if (state->codec == static_cast<uint32_t>(AjmCodec::DecOpus) &&
	    (state->flags & AJM_INSTANCE_FLAG_RESAMPLE) != 0) {
		return state->resampler.Decode(*state->decoder, state->flags, input, input_size, output,
		                               output_size, multiple_frames, &state->gapless);
	}
	return state->decoder->Decode(input, input_size, output, output_size, multiple_frames,
	                              &state->gapless);
}

static AjmDecodeResult AjmDecodeSplitInstance(uint32_t instance, const AjmBuffer* input_buffers,
                                              size_t           input_buffers_num,
                                              const AjmBuffer* output_buffers,
                                              size_t output_buffers_num, bool multiple_frames) {
	size_t input_size  = 0;
	size_t output_size = 0;
	for (size_t i = 0; i < input_buffers_num && input_buffers != nullptr; i++) {
		input_size += input_buffers[i].size;
	}
	for (size_t i = 0; i < output_buffers_num && output_buffers != nullptr; i++) {
		output_size += output_buffers[i].size;
	}

	std::vector<uint8_t> input(input_size);
	size_t               input_offset = 0;
	for (size_t i = 0; i < input_buffers_num && input_buffers != nullptr; i++) {
		if (input_buffers[i].address != nullptr && input_buffers[i].size != 0) {
			std::memcpy(input.data() + input_offset, input_buffers[i].address,
			            input_buffers[i].size);
		}
		input_offset += input_buffers[i].size;
	}

	std::vector<uint8_t> output(output_size);
	auto result = AjmDecodeInstance(instance, input.data(), input.size(), output.data(),
	                                output.size(), multiple_frames);

	size_t output_offset = 0;
	for (size_t i = 0; i < output_buffers_num && output_buffers != nullptr; i++) {
		const auto bytes = std::min(
		    output_buffers[i].size,
		    (result.output_written > output_offset ? result.output_written - output_offset : 0));
		if (output_buffers[i].address != nullptr && bytes != 0) {
			std::memcpy(output_buffers[i].address, output.data() + output_offset, bytes);
		}
		output_offset += output_buffers[i].size;
	}

	return result;
}

static AjmDecodeResult AjmInitializeInstance(uint32_t instance, const void* codec_parameters,
                                             size_t codec_parameters_size) {
	std::scoped_lock lock(g_ajm_instances_mutex);
	auto*            state = AjmFindInstanceLocked(instance);
	if (state == nullptr || state->decoder == nullptr) {
		AjmDecodeResult result {};
		result.result = AJM_RESULT_INVALID_PARAMETER;
		return result;
	}

	state->gapless.Reset();
	return state->decoder->Initialize(codec_parameters, codec_parameters_size);
}

static AjmDecodeResult AjmControlInstance(uint32_t instance, uint64_t flags,
                                          const void* sideband_input, size_t sideband_input_size,
                                          AjmDecoder** out_decoder, AjmGaplessState** out_gapless) {
	std::scoped_lock lock(g_ajm_instances_mutex);
	auto*            state = AjmFindInstanceLocked(instance);
	if (state == nullptr || state->decoder == nullptr) {
		AjmDecodeResult result {};
		result.result = AJM_RESULT_INVALID_PARAMETER;
		return result;
	}

	auto* decoder = state->decoder.get();
	if (out_decoder != nullptr) {
		*out_decoder = decoder;
	}
	if (out_gapless != nullptr) {
		*out_gapless = &state->gapless;
	}

	AjmDecodeResult result = decoder->MakeResult();
	if ((flags & AJM_FLAG_SIDEBAND_GAPLESS) != 0) {
		if (sideband_input == nullptr || sideband_input_size < AJM_SIDEBAND_GAPLESS_SIZE) {
			result.result = AJM_RESULT_INVALID_PARAMETER;
			return result;
		}
		state->gapless.Set(*static_cast<const AjmSidebandGaplessDecode*>(sideband_input),
		                   (flags & AJM_FLAG_CONTROL_RESET) != 0);
		sideband_input = static_cast<const uint8_t*>(sideband_input) + AJM_SIDEBAND_GAPLESS_SIZE;
		sideband_input_size -= AJM_SIDEBAND_GAPLESS_SIZE;
	}
	for (const auto flag : {AJM_FLAG_CONTROL_RESAMPLE, AJM_FLAG_CONTROL_RESAMPLE_EX}) {
		if ((flags & flag) == 0) {
			continue;
		}
		const bool   extended = flag == AJM_FLAG_CONTROL_RESAMPLE_EX;
		const size_t size     = extended ? 12 : 8;
		if (sideband_input == nullptr || sideband_input_size < size ||
		    (state->flags & AJM_INSTANCE_FLAG_RESAMPLE) == 0) {
			result.result = AJM_RESULT_INVALID_PARAMETER;
			return result;
		}
		float       ratio, change = 0;
		uint32_t    resample_flags;
		const auto* data = static_cast<const uint8_t*>(sideband_input);
		std::memcpy(&ratio, data, sizeof(ratio));
		if (extended) {
			std::memcpy(&change, data + sizeof(ratio), sizeof(change));
		}
		std::memcpy(&resample_flags, data + size - sizeof(resample_flags), sizeof(resample_flags));
		result.result = state->resampler.SetParameters(ratio, change, resample_flags);
		if (result.result != OK) {
			return result;
		}
		sideband_input = data + size;
		sideband_input_size -= size;
	}
	if ((flags & AJM_FLAG_CONTROL_RESET) != 0) {
		state->gapless.Reset();
		decoder->Reset();
		result = decoder->MakeResult();
	}
	if ((flags & AJM_FLAG_CONTROL_INITIALIZE) != 0) {
		state->gapless.Reset();
		result = decoder->Initialize(sideband_input, sideband_input_size);
	}

	result.resample_info = state->resampler.GetInfo();
	return result;
}

static AjmDecodeResult AjmSetGaplessDecode(uint32_t                 instance,
                                           std::span<const uint8_t> gapless_decode, int reset) {
	const auto flags = AJM_FLAG_SIDEBAND_GAPLESS | (reset != 0 ? AJM_FLAG_CONTROL_RESET : 0);
	return AjmControlInstance(instance, flags, gapless_decode.data(), gapless_decode.size(),
	                          nullptr, nullptr);
}

static AjmDecodeResult AjmGetGaplessDecode(uint32_t                  instance,
                                           AjmSidebandGaplessDecode* gapless_decode) {
	std::scoped_lock lock(g_ajm_instances_mutex);
	auto*            state = AjmFindInstanceLocked(instance);
	if (state == nullptr || state->decoder == nullptr) {
		AjmDecodeResult result {};
		result.result = AJM_RESULT_INVALID_PARAMETER;
		return result;
	}

	if (gapless_decode != nullptr) {
		*gapless_decode = state->gapless.current;
	}
	return state->decoder->MakeResult();
}

static AjmSidebandFormat AjmGetInstanceFormat(uint32_t          instance,
                                              AjmDecodeResult*  out_result  = nullptr,
                                              AjmDecoder**      out_decoder = nullptr,
                                              AjmGaplessState** out_gapless = nullptr) {
	std::scoped_lock lock(g_ajm_instances_mutex);
	auto*            state = AjmFindInstanceLocked(instance);
	if (state == nullptr || state->decoder == nullptr) {
		if (out_result != nullptr) {
			out_result->result = AJM_RESULT_INVALID_PARAMETER;
		}
		return AjmMakeFormat(2, 48000, AjmSampleEncoding::S16);
	}

	if (out_decoder != nullptr) {
		*out_decoder = state->decoder.get();
	}
	if (out_gapless != nullptr) {
		*out_gapless = &state->gapless;
	}
	if (out_result != nullptr) {
		*out_result        = state->decoder->MakeResult();
		out_result->format = state->decoder->GetFormat();
		out_result->resample_info = state->resampler.GetInfo();
	}
	return state->decoder->GetFormat();
}

int KYTY_SYSV_ABI AjmInitialize(int64_t reserved, uint32_t* context) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(context == nullptr);
	if (reserved != 0) {
		LOGF("\t ignoring reserved = 0x%016" PRIx64 "\n", static_cast<uint64_t>(reserved));
	}

	*context = 1;

	std::scoped_lock lock(g_ajm_batches_mutex);
	g_ajm_users++;

	return OK;
}

int KYTY_SYSV_ABI AjmFinalize(uint32_t context) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 "\n", context);
	if (context != 1) {
		return AJM_ERROR_INVALID_CONTEXT;
	}
	std::scoped_lock lock(g_ajm_batches_mutex);
	if (g_ajm_users > 0 && --g_ajm_users == 0) {
		g_ajm_batches.clear();
	}
	return OK;
}

int KYTY_SYSV_ABI AjmModuleRegister(uint32_t context, uint32_t codec, int64_t reserved) {
	PRINT_NAME();

	if (reserved != 0) {
		LOGF("\t ignoring reserved = 0x%016" PRIx64 "\n", static_cast<uint64_t>(reserved));
	}

	LOGF("\t codec = %u\n", codec);
	LOGF("\t %s\n", AjmCodecName(codec));

	const auto valid     = AjmCodecIsValid(codec);
	const auto supported = valid && AjmLogCodecSupport(codec);
	int        result    = OK;
	if (context != 1) {
		result = AJM_ERROR_INVALID_CONTEXT;
	} else if (!valid) {
		result = AJM_ERROR_INVALID_PARAMETER;
	} else if (!supported) {
		result = AJM_ERROR_CODEC_NOT_SUPPORTED;
	}

	if (!supported) {
		LOGF("\t codec is not implemented\n");
	}

	return result;
}

int KYTY_SYSV_ABI AjmModuleUnregister(uint32_t context, uint32_t codec) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 ", codec = %" PRIu32 "\n", context, codec);
	return OK;
}

int KYTY_SYSV_ABI AjmInstanceCreate(uint32_t context, uint32_t codec, uint64_t flags,
                                    uint32_t* instance) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(instance == nullptr);
	const auto supported = AjmLogCodecSupport(codec);

	auto state    = AjmInstanceState {};
	state.context = context;
	state.codec   = codec;
	state.flags   = flags;
	state.decoder = AjmCreateDecoder(codec, flags);

	{
		std::scoped_lock lock(g_ajm_instances_mutex);
		if (g_ajm_instances.size() >= AJM_MAX_INSTANCES) {
			LOGF("\t all instance ids are in use\n");
			return AJM_ERROR_OUT_OF_RESOURCES;
		}
		do {
			g_ajm_last_instance_slot = g_ajm_last_instance_slot % AJM_MAX_INSTANCES + 1u;
			*instance                = (codec << AJM_INSTANCE_SLOT_BITS) | g_ajm_last_instance_slot;
		} while (g_ajm_instances.contains(*instance));
		g_ajm_instances[*instance] = std::move(state);
	}

	LOGF("\t context  = %" PRIu32 "\n"
	     "\t codec    = %" PRIu32 "\n"
	     "\t flags    = 0x%016" PRIx64 "\n"
	     "\t instance = 0x%08" PRIx32 "\n",
	     context, codec, flags, *instance);
	if (!supported) {
		LOGF("\t unsupported codec instance created without decoder\n");
	}

	return OK;
}

int KYTY_SYSV_ABI AjmInstanceDestroy(uint32_t context, uint32_t instance) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 ", instance = 0x%08" PRIx32 "\n", context, instance);

	std::scoped_lock lock(g_ajm_instances_mutex);
	g_ajm_instances.erase(instance);

	return OK;
}

int KYTY_SYSV_ABI AjmMemoryRegister(uint32_t context, void* ptr, size_t pages) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 ", ptr = 0x%016" PRIx64 ", pages = 0x%016" PRIx64 "\n", context,
	     reinterpret_cast<uint64_t>(ptr), static_cast<uint64_t>(pages));
	return OK;
}

int KYTY_SYSV_ABI AjmMemoryUnregister(uint32_t context, void* ptr) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 ", ptr = 0x%016" PRIx64 "\n", context,
	     reinterpret_cast<uint64_t>(ptr));
	return OK;
}

int KYTY_SYSV_ABI AjmBatchInitialize(void* buffer, size_t size, AjmBatchInfo* info) {
	PRINT_NAME();

	if (buffer == nullptr || info == nullptr) {
		return AJM_ERROR_INVALID_PARAMETER;
	}

	info->buffer           = buffer;
	info->offset           = 0;
	info->size             = size;
	info->last_good_job    = nullptr;
	info->last_good_job_ra = nullptr;

	return OK;
}

int KYTY_SYSV_ABI AjmBatchStart(uint32_t context, const AjmBatchInfo* info, int priority,
                                AjmBatchError* error, uint32_t* batch) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(info == nullptr);
	EXIT_NOT_IMPLEMENTED(batch == nullptr);

	(void)context;
	(void)priority;

	if (error != nullptr) {
		std::memset(error, 0, sizeof(AjmBatchError));
	}

	AjmRunJobs(*info);
	*batch = g_ajm_next_batch.fetch_add(1, std::memory_order_relaxed);

	return OK;
}

int KYTY_SYSV_ABI AjmBatchWait(uint32_t context, uint32_t batch, uint32_t timeout,
                               AjmBatchError* error) {
	(void)context;
	(void)batch;
	(void)timeout;

	if (error != nullptr) {
		std::memset(error, 0, sizeof(AjmBatchError));
	}

	return OK;
}

int KYTY_SYSV_ABI AjmBatchCancel(uint32_t context, uint32_t batch) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 ", batch = %" PRIu32 "\n", context, batch);
	return OK;
}

int KYTY_SYSV_ABI AjmBatchErrorDump(const AjmBatchInfo* info, AjmBatchError* error) {
	PRINT_NAME();
	if (error != nullptr) {
		std::memset(error, 0, sizeof(AjmBatchError));
	}
	LOGF("\t info = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(info));
	return OK;
}

int KYTY_SYSV_ABI AjmBatchJobInitialize(AjmBatchInfo* info, uint32_t instance,
                                        const void* codec_parameters, size_t codec_parameters_size,
                                        void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	const auto parameters =
	    AjmCopyInput(static_cast<const uint8_t*>(codec_parameters), codec_parameters_size);
	LOGF("\t instance = 0x%08" PRIx32 ", codec_parameters = 0x%016" PRIx64 ", size = 0x%016" PRIx64
	     "\n",
	     instance, reinterpret_cast<uint64_t>(codec_parameters),
	     static_cast<uint64_t>(codec_parameters_size));
	return AjmAppendJob(info, AJM_JOB_CONTROL_SIZE, "initialize", [=] {
		const auto decode_result =
		    AjmInitializeInstance(instance, parameters.data(), parameters.size());
		AjmWriteResult(result, AJM_SIDEBAND_RESULT_SIZE, decode_result);
	});
}

int KYTY_SYSV_ABI AjmBatchJobClearContext(AjmBatchInfo* info, uint32_t instance, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 "\n", instance);
	return AjmAppendJob(info, AJM_JOB_CONTROL_SIZE, "clear-context", [=] {
		const auto decode_result =
		    AjmControlInstance(instance, AJM_FLAG_CONTROL_RESET, nullptr, 0, nullptr, nullptr);

		AjmWriteResult(result, AJM_SIDEBAND_RESULT_SIZE, decode_result);
	});
}

int KYTY_SYSV_ABI AjmBatchJobDecode(AjmBatchInfo* info, uint32_t instance,
                                    const void* bitstream_input, size_t bitstream_input_size,
                                    void* pcm_output, size_t pcm_output_size, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 ", input = 0x%016" PRIx64 ", input_size = 0x%016" PRIx64
	     ", output = 0x%016" PRIx64 ", output_size = 0x%016" PRIx64 "\n",
	     instance, reinterpret_cast<uint64_t>(bitstream_input),
	     static_cast<uint64_t>(bitstream_input_size), reinterpret_cast<uint64_t>(pcm_output),
	     static_cast<uint64_t>(pcm_output_size));
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "decode", [=] {
		const auto decode_result = AjmDecodeInstance(
		    instance, bitstream_input, bitstream_input_size, pcm_output, pcm_output_size, true);
		AjmWriteStreamResult(
		    result, AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_STREAM_SIZE + AJM_SIDEBAND_MFRAME_SIZE,
		    decode_result, true);
	});
}

int KYTY_SYSV_ABI AjmBatchJobDecodeSingle(AjmBatchInfo* info, uint32_t instance,
                                          const void* bitstream_input, size_t bitstream_input_size,
                                          void* pcm_output, size_t pcm_output_size, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 "\n", instance);
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "decode-single", [=] {
		const auto decode_result = AjmDecodeInstance(
		    instance, bitstream_input, bitstream_input_size, pcm_output, pcm_output_size, false);
		AjmWriteStreamResult(result, AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_STREAM_SIZE,
		                     decode_result, false);
	});
}

int KYTY_SYSV_ABI AjmBatchJobDecodeSplit(AjmBatchInfo* info, uint32_t instance,
                                         const AjmBuffer* input_buffers, size_t input_buffers_num,
                                         const AjmBuffer* output_buffers, size_t output_buffers_num,
                                         void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	const auto inputs  = AjmCopyInput(input_buffers, input_buffers_num);
	const auto outputs = AjmCopyInput(output_buffers, output_buffers_num);
	LOGF("\t instance = 0x%08" PRIx32 ", input_buffers = 0x%016" PRIx64
	     ", input_num = 0x%016" PRIx64 ", output_buffers = 0x%016" PRIx64
	     ", output_num = 0x%016" PRIx64 "\n",
	     instance, reinterpret_cast<uint64_t>(input_buffers),
	     static_cast<uint64_t>(input_buffers_num), reinterpret_cast<uint64_t>(output_buffers),
	     static_cast<uint64_t>(output_buffers_num));
	return AjmAppendJob(
	    info, 16 * (input_buffers_num + output_buffers_num) + 32, "decode-split", [=] {
		    const auto decode_result = AjmDecodeSplitInstance(
		        instance, inputs.data(), inputs.size(), outputs.data(), outputs.size(), true);
		    AjmWriteStreamResult(result,
		                         AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_STREAM_SIZE +
		                             AJM_SIDEBAND_MFRAME_SIZE,
		                         decode_result, true);
	    });
}

int KYTY_SYSV_ABI AjmBatchJobEncode(AjmBatchInfo* info, uint32_t instance, const void* pcm_input,
                                    size_t pcm_input_size, void* bitstream_output,
                                    size_t bitstream_output_size, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 ", input = 0x%016" PRIx64 ", output = 0x%016" PRIx64 "\n",
	     instance, reinterpret_cast<uint64_t>(pcm_input),
	     reinterpret_cast<uint64_t>(bitstream_output));
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "encode", [=] {
		AjmDecodeResult encode_result {};
		encode_result.input_consumed = pcm_input_size;
		encode_result.output_written = bitstream_output_size;
		encode_result.frames = (pcm_input_size != 0 || bitstream_output_size != 0 ? 1u : 0u);
		encode_result.total_decoded_samples = bitstream_output_size;
		if (bitstream_output != nullptr && bitstream_output_size != 0) {
			std::memset(bitstream_output, 0, bitstream_output_size);
		}

		AjmWriteStreamResult(
		    result, AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_STREAM_SIZE + AJM_SIDEBAND_MFRAME_SIZE,
		    encode_result, true);
	});
}

int KYTY_SYSV_ABI AjmBatchJobGetInfo(AjmBatchInfo* info, uint32_t instance, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 "\n", instance);
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "get-info", [=] {
		AjmDecodeResult decode_result {};
		const auto      format = AjmGetInstanceFormat(instance, &decode_result);
		AjmWriteFormat(result, AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_FORMAT_SIZE, format,
		               decode_result);
	});
}

int KYTY_SYSV_ABI AjmBatchJobGetCodecInfo(AjmBatchInfo* info, uint32_t instance, void* result,
                                          size_t result_size) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 ", result_size = 0x%016" PRIx64 "\n", instance,
	     static_cast<uint64_t>(result_size));
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "get-codec-info", [=] {
		std::scoped_lock lock(g_ajm_instances_mutex);
		AjmDecodeResult  decode_result {};
		AjmDecoder*      decoder = nullptr;
		(void)AjmGetInstanceFormat(instance, &decode_result, &decoder);
		AjmWriteResult(result, result_size, decode_result);
		AjmWriteCodecInfo(decoder, result, result_size, decode_result);
	});
}

int KYTY_SYSV_ABI AjmBatchJobSetGaplessDecode(AjmBatchInfo* info, uint32_t instance,
                                              const void* gapless_decode, int reset, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	const auto gapless =
	    AjmCopyInput(static_cast<const uint8_t*>(gapless_decode), AJM_SIDEBAND_GAPLESS_SIZE);
	LOGF("\t instance = 0x%08" PRIx32 ", gapless_decode = 0x%016" PRIx64 ", reset = %d\n", instance,
	     reinterpret_cast<uint64_t>(gapless_decode), reset);
	return AjmAppendJob(info, AJM_JOB_CONTROL_SIZE, "set-gapless", [=] {
		const auto decode_result = AjmSetGaplessDecode(instance, gapless, reset);
		AjmWriteResult(result, AJM_SIDEBAND_RESULT_SIZE, decode_result);
	});
}

int KYTY_SYSV_ABI AjmBatchJobGetGaplessDecode(AjmBatchInfo* info, uint32_t instance, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 "\n", instance);
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "get-gapless", [=] {
		AjmDecodeResult          decode_result {};
		AjmSidebandGaplessDecode gapless_decode {};
		decode_result = AjmGetGaplessDecode(instance, &gapless_decode);
		AjmWriteResult(result, AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_GAPLESS_SIZE, decode_result);
		if (result != nullptr) {
			auto* gapless = reinterpret_cast<AjmSidebandGaplessDecode*>(
			    static_cast<uint8_t*>(result) + AJM_SIDEBAND_RESULT_SIZE);
			*gapless = gapless_decode;
		}
	});
}

int KYTY_SYSV_ABI AjmBatchJobSetResampleParameters(AjmBatchInfo* info, uint32_t instance,
                                                   float ratio, uint32_t flags, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 ", ratio = %f, flags = 0x%08" PRIx32 "\n", instance,
	     static_cast<double>(ratio), flags);
	return AjmAppendJob(info, AJM_JOB_SET_RESAMPLE_PARAMETERS_SIZE, "set-resample", [=] {
		const struct {
			float    ratio;
			uint32_t flags;
		} params {ratio, flags};
		const auto decoded = AjmControlInstance(instance, AJM_FLAG_CONTROL_RESAMPLE, &params,
		                                        sizeof(params), nullptr, nullptr);
		AjmWriteResult(result, AJM_SIDEBAND_RESULT_SIZE, decoded);
	});
}

int KYTY_SYSV_ABI AjmBatchJobSetResampleParametersEx(AjmBatchInfo* info, uint32_t instance,
                                                     float ratio_start,
                                                     float ratio_change_per_sample, uint32_t flags,
                                                     void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 ", ratio_start = %f, ratio_change = %f, flags = 0x%08" PRIx32
	     "\n",
	     instance, static_cast<double>(ratio_start), static_cast<double>(ratio_change_per_sample),
	     flags);
	return AjmAppendJob(info, AJM_JOB_SET_RESAMPLE_PARAMETERS_SIZE, "set-resample-ex", [=] {
		const struct {
			float    ratio;
			float    change;
			uint32_t flags;
		} params {ratio_start, ratio_change_per_sample, flags};
		const auto decoded = AjmControlInstance(instance, AJM_FLAG_CONTROL_RESAMPLE_EX, &params,
		                                        sizeof(params), nullptr, nullptr);
		AjmWriteResult(result, AJM_SIDEBAND_RESULT_SIZE, decoded);
	});
}

int KYTY_SYSV_ABI AjmBatchJobGetResampleInfo(AjmBatchInfo* info, uint32_t instance, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 "\n", instance);
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "get-resample-info", [=] {
		AjmDecodeResult decode_result {};
		(void)AjmGetInstanceFormat(instance, &decode_result);
		AjmWriteResult(result, AJM_SIDEBAND_RESULT_SIZE + AJM_SIDEBAND_RESAMPLE_INFO_SIZE,
		               decode_result);
		if (result != nullptr) {
			auto* resample = reinterpret_cast<AjmSidebandResampleInfo*>(
			    static_cast<uint8_t*>(result) + AJM_SIDEBAND_RESULT_SIZE);
			*resample = decode_result.resample_info;
		}
	});
}

int KYTY_SYSV_ABI AjmBatchJobGetStatistics(AjmBatchInfo* info, float interval, void* result) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	(void)interval;
	return AjmAppendJob(info, AJM_JOB_GET_STATISTICS_SIZE, "get-statistics",
	                    [=] { AjmWriteResult(result, sizeof(AjmGetStatisticsResult)); });
}

int KYTY_SYSV_ABI AjmBatchJobControl(AjmBatchInfo* info, uint32_t instance, uint64_t flags,
                                     const void* sideband_input, size_t sideband_input_size,
                                     void* sideband_output, size_t sideband_output_size) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	const auto input =
	    AjmCopyInput(static_cast<const uint8_t*>(sideband_input), sideband_input_size);
	LOGF("\t instance = 0x%08" PRIx32 ", flags = 0x%016" PRIx64 ", input = 0x%016" PRIx64
	     ", input_size = 0x%016" PRIx64 ", output = 0x%016" PRIx64 ", output_size = 0x%016" PRIx64
	     "\n",
	     instance, flags, reinterpret_cast<uint64_t>(sideband_input),
	     static_cast<uint64_t>(sideband_input_size), reinterpret_cast<uint64_t>(sideband_output),
	     static_cast<uint64_t>(sideband_output_size));
	return AjmAppendJob(info, AJM_JOB_CONTROL_SIZE, "control", [=] {
		std::scoped_lock lock(g_ajm_instances_mutex);
		AjmDecoder*      decoder = nullptr;
		AjmGaplessState* gapless = nullptr;
		const auto       decode_result =
		    AjmControlInstance(instance, flags, input.data(), input.size(), &decoder, &gapless);
		AjmWriteSideband(flags, sideband_output, sideband_output_size, decoder, gapless,
		                 decode_result);
	});
}

int KYTY_SYSV_ABI AjmBatchJobRun(AjmBatchInfo* info, uint32_t instance, uint64_t flags,
                                 const void* data_input, size_t data_input_size, void* data_output,
                                 size_t data_output_size, void* sideband_output,
                                 size_t sideband_output_size) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	LOGF("\t instance = 0x%08" PRIx32 ", flags = 0x%016" PRIx64 ", input = 0x%016" PRIx64
	     ", input_size = 0x%016" PRIx64 ", output = 0x%016" PRIx64 ", output_size = 0x%016" PRIx64
	     "\n",
	     instance, flags, reinterpret_cast<uint64_t>(data_input),
	     static_cast<uint64_t>(data_input_size), reinterpret_cast<uint64_t>(data_output),
	     static_cast<uint64_t>(data_output_size));
	return AjmAppendJob(info, AJM_JOB_RUN_SIZE, "run", [=] {
		std::scoped_lock lock(g_ajm_instances_mutex);
		auto             decode_result =
		    AjmDecodeInstance(instance, data_input, data_input_size, data_output, data_output_size,
		                      (flags & AJM_FLAG_RUN_MULTIPLE_FRAMES) != 0);
		AjmDecoder*      decoder = nullptr;
		AjmGaplessState* gapless = nullptr;
		(void)AjmGetInstanceFormat(instance, nullptr, &decoder, &gapless);
		AjmWriteSideband(flags, sideband_output, sideband_output_size, decoder, gapless,
		                 decode_result);
	});
}

int KYTY_SYSV_ABI AjmBatchJobRunSplit(AjmBatchInfo* info, uint32_t instance, uint64_t flags,
                                      const AjmBuffer* input_buffers, size_t input_buffers_num,
                                      const AjmBuffer* output_buffers, size_t output_buffers_num,
                                      void* sideband_output, size_t sideband_output_size) {
	PRINT_NAME();
	EXIT_NOT_IMPLEMENTED(info == nullptr);
	const auto inputs  = AjmCopyInput(input_buffers, input_buffers_num);
	const auto outputs = AjmCopyInput(output_buffers, output_buffers_num);
	return AjmAppendJob(info, 16 * (input_buffers_num + output_buffers_num) + 32, "run-split", [=] {
		std::scoped_lock lock(g_ajm_instances_mutex);
		auto             decode_result =
		    AjmDecodeSplitInstance(instance, inputs.data(), inputs.size(), outputs.data(),
		                           outputs.size(), (flags & AJM_FLAG_RUN_MULTIPLE_FRAMES) != 0);
		AjmDecoder*      decoder = nullptr;
		AjmGaplessState* gapless = nullptr;
		(void)AjmGetInstanceFormat(instance, nullptr, &decoder, &gapless);
		AjmWriteSideband(flags, sideband_output, sideband_output_size, decoder, gapless,
		                 decode_result);
	});
}

// PS4 buffer API (sceAjmBatchJob*BufferRa / sceAjmBatchStartBuffer). The job functions encode
// each job into the caller's batch buffer as a list of chunks and return the address past it, so
// the batch size the game computes matches the console. sceAjmBatchStartBuffer then walks the
// buffer and runs every job, which also covers batches that are submitted more than once.
// Chunk layout as reverse engineered by shadPS4 (src/core/libraries/ajm/ajm_batch.cpp,
// GPL-2.0-or-later): a 32-bit header (ident in bits 0-5, payload in bits 6-25) followed by a
// 32-bit size or low flag word, and for buffer chunks a 64-bit address.
namespace Ps4Batch {

constexpr uint32_t IDENT_JOB                = 0;
constexpr uint32_t IDENT_INPUT_RUN_BUF      = 1;
constexpr uint32_t IDENT_INPUT_CONTROL_BUF  = 2;
constexpr uint32_t IDENT_CONTROL_FLAGS      = 3;
constexpr uint32_t IDENT_RUN_FLAGS          = 4;
constexpr uint32_t IDENT_RETURN_ADDRESS_BUF = 6;
constexpr uint32_t IDENT_INLINE_BUF         = 7;
constexpr uint32_t IDENT_OUTPUT_RUN_BUF     = 17;
constexpr uint32_t IDENT_OUTPUT_CONTROL_BUF = 18;

constexpr uint32_t INSTANCE_STATISTICS = 0x80000;

// Flag bits the PS4 library keeps for each job kind.
constexpr uint64_t CONTROL_FLAGS_MASK    = 0x00006000'0000E7FFull;
constexpr uint64_t STATISTICS_FLAGS_MASK = 0x00000000'C0018007ull;
constexpr uint64_t RUN_FLAGS_MASK        = 0x0000E000'00001FFFull;

constexpr size_t SMALL_CHUNK_SIZE  = 8;
constexpr size_t BUFFER_CHUNK_SIZE = 16;

constexpr int32_t AJM_ERROR_MALFORMED_BATCH = static_cast<int32_t>(0x80930011u);

static uint32_t MakeHeader(uint32_t ident, uint32_t payload) {
	return (ident & 0x3fu) | ((payload & 0xfffffu) << 6u);
}

static uint8_t* WriteSmall(uint8_t* p, uint32_t ident, uint32_t payload, uint32_t value) {
	const uint32_t words[2] = {MakeHeader(ident, payload), value};
	std::memcpy(p, words, sizeof(words));
	return p + SMALL_CHUNK_SIZE;
}

static uint8_t* WriteBuffer(uint8_t* p, uint32_t ident, const void* address, size_t size) {
	const uint32_t words[2] = {MakeHeader(ident, 0), static_cast<uint32_t>(size)};
	const auto     addr     = reinterpret_cast<uint64_t>(address);
	std::memcpy(p, words, sizeof(words));
	std::memcpy(p + sizeof(words), &addr, sizeof(addr));
	return p + BUFFER_CHUNK_SIZE;
}

static uint8_t* WriteFlags(uint8_t* p, uint32_t ident, uint64_t flags) {
	return WriteSmall(p, ident, static_cast<uint32_t>(flags >> 32u), static_cast<uint32_t>(flags));
}

// Writes the job header once the body is known; returns the address past the job.
static void* FinishJob(uint8_t* job, uint32_t instance, const uint8_t* end) {
	const auto body = static_cast<uint32_t>(end - (job + SMALL_CHUNK_SIZE));
	(void)WriteSmall(job, IDENT_JOB, instance, body);
	return const_cast<uint8_t*>(end);
}

struct Job {
	uint32_t               instance        = 0;
	bool                   has_flags       = false;
	bool                   run             = false;
	uint64_t               flags           = 0;
	std::vector<AjmBuffer> input;
	std::vector<AjmBuffer> output;
	AjmBuffer              control_input  = {nullptr, 0};
	AjmBuffer              control_output = {nullptr, 0};
};

// PS4 sideband output order: result, stream, format, gapless decode, multiple frames, codec info.
static void WriteSideband(const Job& job, AjmDecoder* decoder, const AjmGaplessState* gapless,
                          const AjmDecodeResult& decode_result) {
	auto*      out  = static_cast<uint8_t*>(job.control_output.address);
	const auto size = job.control_output.size;
	if (out == nullptr || size < AJM_SIDEBAND_RESULT_SIZE) {
		return;
	}

	AjmSidebandResult result {decode_result.result, decode_result.internal_result};
	std::memcpy(out, &result, sizeof(result));
	size_t offset = AJM_SIDEBAND_RESULT_SIZE;

	if ((job.flags & AJM_FLAG_SIDEBAND_STREAM) != 0 && offset + AJM_SIDEBAND_STREAM_SIZE <= size) {
		AjmSidebandStream stream {};
		stream.size_consumed         = AjmClampInt32(decode_result.input_consumed);
		stream.size_produced         = AjmClampInt32(decode_result.output_written);
		stream.total_decoded_samples = decode_result.total_decoded_samples;
		std::memcpy(out + offset, &stream, sizeof(stream));
		offset += AJM_SIDEBAND_STREAM_SIZE;
	}
	if ((job.flags & AJM_FLAG_SIDEBAND_FORMAT) != 0 && offset + AJM_SIDEBAND_FORMAT_SIZE <= size) {
		std::memcpy(out + offset, &decode_result.format, AJM_SIDEBAND_FORMAT_SIZE);
		offset += AJM_SIDEBAND_FORMAT_SIZE;
	}
	if ((job.flags & AJM_FLAG_SIDEBAND_GAPLESS) != 0 && offset + AJM_SIDEBAND_GAPLESS_SIZE <= size) {
		AjmSidebandGaplessDecode current {};
		if (gapless != nullptr) {
			current = gapless->current;
		}
		std::memcpy(out + offset, &current, AJM_SIDEBAND_GAPLESS_SIZE);
		offset += AJM_SIDEBAND_GAPLESS_SIZE;
	}
	if (job.run && (job.flags & AJM_FLAG_RUN_MULTIPLE_FRAMES) != 0 &&
	    offset + AJM_SIDEBAND_MFRAME_SIZE <= size) {
		AjmSidebandMFrame mframe {decode_result.frames, 0};
		std::memcpy(out + offset, &mframe, sizeof(mframe));
		offset += AJM_SIDEBAND_MFRAME_SIZE;
	}
	if (job.run && (job.flags & AJM_FLAG_RUN_GET_CODEC_INFO) != 0 && decoder != nullptr &&
	    offset < size) {
		decoder->WriteCodecInfo(out + offset, size - offset, decode_result);
	}
}

static void RunJob(const Job& job) {
	if (job.instance == INSTANCE_STATISTICS) {
		AjmWriteResult(job.control_output.address, job.control_output.size);
		return;
	}

	if (!job.run) {
		AjmDecoder*      decoder = nullptr;
		AjmGaplessState* gapless = nullptr;
		const auto       result =
		    AjmControlInstance(job.instance, job.flags, job.control_input.address,
		                       job.control_input.size, &decoder, &gapless);
		WriteSideband(job, decoder, gapless, result);
		return;
	}

	const bool      multiple_frames = (job.flags & AJM_FLAG_RUN_MULTIPLE_FRAMES) != 0;
	AjmDecodeResult result {};
	if (job.input.size() == 1 && job.output.size() <= 1) {
		const auto output = job.output.empty() ? AjmBuffer {nullptr, 0} : job.output[0];
		result = AjmDecodeInstance(job.instance, job.input[0].address, job.input[0].size,
		                           output.address, output.size, multiple_frames);
	} else {
		result = AjmDecodeSplitInstance(job.instance, job.input.data(), job.input.size(),
		                                job.output.data(), job.output.size(), multiple_frames);
	}
	AjmDecoder*      decoder = nullptr;
	AjmGaplessState* gapless = nullptr;
	(void)AjmGetInstanceFormat(job.instance, nullptr, &decoder, &gapless);
	WriteSideband(job, decoder, gapless, result);
}

static bool ReadWords(const uint8_t* p, const uint8_t* end, size_t size, uint32_t words[2]) {
	if (p > end || static_cast<size_t>(end - p) < size) {
		return false;
	}
	std::memcpy(words, p, sizeof(uint32_t) * 2);
	return true;
}

static AjmBuffer ReadBufferChunk(const uint8_t* p, uint32_t size) {
	uint64_t addr = 0;
	std::memcpy(&addr, p + sizeof(uint32_t) * 2, sizeof(addr));
	return {reinterpret_cast<void*>(addr), size};
}

// Parses the body of one job; returns false on an unknown or truncated chunk.
static bool ParseJob(const uint8_t* p, const uint8_t* end, Job* job, const uint8_t** bad) {
	while (p < end) {
		uint32_t words[2] {};
		if (!ReadWords(p, end, SMALL_CHUNK_SIZE, words)) {
			*bad = p;
			return false;
		}
		const auto ident = words[0] & 0x3fu;
		switch (ident) {
			case IDENT_CONTROL_FLAGS:
			case IDENT_RUN_FLAGS:
				job->has_flags = true;
				job->run       = ident == IDENT_RUN_FLAGS;
				job->flags     = (static_cast<uint64_t>((words[0] >> 6u) & 0xfffffu) << 32u) | words[1];
				p += SMALL_CHUNK_SIZE;
				break;
			case IDENT_INPUT_RUN_BUF:
			case IDENT_INPUT_CONTROL_BUF:
			case IDENT_RETURN_ADDRESS_BUF:
			case IDENT_OUTPUT_RUN_BUF:
			case IDENT_OUTPUT_CONTROL_BUF: {
				if (!ReadWords(p, end, BUFFER_CHUNK_SIZE, words)) {
					*bad = p;
					return false;
				}
				const auto buffer = ReadBufferChunk(p, words[1]);
				if (ident == IDENT_INPUT_RUN_BUF) {
					job->input.push_back(buffer);
				} else if (ident == IDENT_OUTPUT_RUN_BUF) {
					job->output.push_back(buffer);
				} else if (ident == IDENT_INPUT_CONTROL_BUF) {
					job->control_input = buffer;
				} else if (ident == IDENT_OUTPUT_CONTROL_BUF) {
					job->control_output = buffer;
				}
				p += BUFFER_CHUNK_SIZE;
				break;
			}
			default: *bad = p; return false;
		}
	}
	if (!job->has_flags || (job->run && job->input.empty())) {
		*bad = p;
		return false;
	}
	return true;
}

} // namespace Ps4Batch

void* KYTY_SYSV_ABI AjmBatchJobControlBufferRa(void* buffer, uint32_t instance, uint64_t flags,
                                               const void* sideband_input, size_t sideband_input_size,
                                               void* sideband_output, size_t sideband_output_size,
                                               const void* return_address) {
	PRINT_NAME();
	using namespace Ps4Batch;
	if (buffer == nullptr) {
		return nullptr;
	}

	flags &= (instance == INSTANCE_STATISTICS ? STATISTICS_FLAGS_MASK : CONTROL_FLAGS_MASK);
	auto* job = static_cast<uint8_t*>(buffer);
	auto* p   = job + SMALL_CHUNK_SIZE;
	if (return_address != nullptr) {
		p = WriteBuffer(p, IDENT_RETURN_ADDRESS_BUF, return_address, 0);
	}
	p = WriteBuffer(p, IDENT_INPUT_CONTROL_BUF, sideband_input, sideband_input_size);
	p = WriteFlags(p, IDENT_CONTROL_FLAGS, flags);
	p = WriteBuffer(p, IDENT_OUTPUT_CONTROL_BUF, sideband_output, sideband_output_size);

	LOGF("\t instance = 0x%08" PRIx32 ", flags = 0x%016" PRIx64 ", input_size = 0x%016" PRIx64
	     ", output_size = 0x%016" PRIx64 "\n",
	     instance, flags, static_cast<uint64_t>(sideband_input_size),
	     static_cast<uint64_t>(sideband_output_size));
	return FinishJob(job, instance, p);
}

void* KYTY_SYSV_ABI AjmBatchJobInlineBuffer(void* buffer, const void* data_input, size_t data_input_size,
                                            const void** batch_address) {
	PRINT_NAME();
	using namespace Ps4Batch;
	if (buffer == nullptr) {
		return nullptr;
	}

	const auto aligned = (data_input_size + 7u) & ~static_cast<size_t>(7u);
	auto*      chunk   = static_cast<uint8_t*>(buffer);
	auto*      data    = WriteSmall(chunk, IDENT_INLINE_BUF, 0, static_cast<uint32_t>(aligned));
	if (data_input != nullptr && data_input_size != 0) {
		std::memcpy(data, data_input, data_input_size);
	}
	if (batch_address != nullptr) {
		*batch_address = data;
	}
	return data + aligned;
}

void* KYTY_SYSV_ABI AjmBatchJobRunBufferRa(void* buffer, uint32_t instance, uint64_t flags,
                                           const void* data_input, size_t data_input_size,
                                           void* data_output, size_t data_output_size,
                                           void* sideband_output, size_t sideband_output_size,
                                           const void* return_address) {
	PRINT_NAME();
	using namespace Ps4Batch;
	if (buffer == nullptr) {
		return nullptr;
	}

	flags &= RUN_FLAGS_MASK;
	auto* job = static_cast<uint8_t*>(buffer);
	auto* p   = job + SMALL_CHUNK_SIZE;
	if (return_address != nullptr) {
		p = WriteBuffer(p, IDENT_RETURN_ADDRESS_BUF, return_address, 0);
	}
	p = WriteBuffer(p, IDENT_INPUT_RUN_BUF, data_input, data_input_size);
	p = WriteFlags(p, IDENT_RUN_FLAGS, flags);
	p = WriteBuffer(p, IDENT_OUTPUT_RUN_BUF, data_output, data_output_size);
	p = WriteBuffer(p, IDENT_OUTPUT_CONTROL_BUF, sideband_output, sideband_output_size);

	LOGF("\t instance = 0x%08" PRIx32 ", flags = 0x%016" PRIx64 ", input_size = 0x%016" PRIx64
	     ", output_size = 0x%016" PRIx64 "\n",
	     instance, flags, static_cast<uint64_t>(data_input_size),
	     static_cast<uint64_t>(data_output_size));
	return FinishJob(job, instance, p);
}

void* KYTY_SYSV_ABI AjmBatchJobRunSplitBufferRa(void* buffer, uint32_t instance, uint64_t flags,
                                                const AjmBuffer* input_buffers, size_t input_buffers_num,
                                                const AjmBuffer* output_buffers,
                                                size_t output_buffers_num, void* sideband_output,
                                                size_t sideband_output_size, const void* return_address) {
	PRINT_NAME();
	using namespace Ps4Batch;
	if (buffer == nullptr) {
		return nullptr;
	}

	flags &= RUN_FLAGS_MASK;
	auto* job = static_cast<uint8_t*>(buffer);
	auto* p   = job + SMALL_CHUNK_SIZE;
	if (return_address != nullptr) {
		p = WriteBuffer(p, IDENT_RETURN_ADDRESS_BUF, return_address, 0);
	}
	for (size_t i = 0; i < input_buffers_num && input_buffers != nullptr; i++) {
		p = WriteBuffer(p, IDENT_INPUT_RUN_BUF, input_buffers[i].address, input_buffers[i].size);
	}
	p = WriteFlags(p, IDENT_RUN_FLAGS, flags);
	for (size_t i = 0; i < output_buffers_num && output_buffers != nullptr; i++) {
		p = WriteBuffer(p, IDENT_OUTPUT_RUN_BUF, output_buffers[i].address, output_buffers[i].size);
	}
	p = WriteBuffer(p, IDENT_OUTPUT_CONTROL_BUF, sideband_output, sideband_output_size);

	LOGF("\t instance = 0x%08" PRIx32 ", flags = 0x%016" PRIx64 ", inputs = %" PRIu64
	     ", outputs = %" PRIu64 "\n",
	     instance, flags, static_cast<uint64_t>(input_buffers_num),
	     static_cast<uint64_t>(output_buffers_num));
	return FinishJob(job, instance, p);
}

// Runs the jobs synchronously, so the batch is complete when it returns and sceAjmBatchWait
// succeeds at once, as for sceAjmBatchStart.
int KYTY_SYSV_ABI AjmBatchStartBuffer(uint32_t context, const void* batch_buffer, uint32_t batch_size,
                                      int priority, AjmBatchError* error, uint32_t* batch) {
	PRINT_NAME();
	using namespace Ps4Batch;

	LOGF("\t context = %" PRIu32 ", buffer = 0x%016" PRIx64 ", size = 0x%08" PRIx32
	     ", priority = %d\n",
	     context, reinterpret_cast<uint64_t>(batch_buffer), batch_size, priority);

	if (batch == nullptr) {
		return AJM_ERROR_INVALID_PARAMETER;
	}
	*batch = 0xffffffffu;
	if (error != nullptr) {
		std::memset(error, 0, sizeof(AjmBatchError));
	}
	if (batch_buffer == nullptr || batch_size == 0) {
		return AJM_ERROR_INVALID_PARAMETER;
	}

	const auto* begin = static_cast<const uint8_t*>(batch_buffer);
	const auto* end   = begin + batch_size;
	const auto* p     = begin;
	while (p < end) {
		uint32_t       words[2] {};
		const uint8_t* bad = p;
		bool           ok  = ReadWords(p, end, SMALL_CHUNK_SIZE, words);
		const auto     body_size = words[1];
		const auto*    body      = p + SMALL_CHUNK_SIZE;
		ok = ok && static_cast<size_t>(end - body) >= body_size;
		if (ok && (words[0] & 0x3fu) == IDENT_INLINE_BUF) {
			p = body + body_size;
			continue;
		}
		Job job {};
		job.instance = (words[0] >> 6u) & 0xfffffu;
		ok = ok && (words[0] & 0x3fu) == IDENT_JOB && ParseJob(body, body + body_size, &job, &bad);
		if (!ok) {
			LOGF("\t malformed batch at offset 0x%" PRIx64 "\n", static_cast<uint64_t>(bad - begin));
			if (error != nullptr) {
				error->error_code = AJM_ERROR_MALFORMED_BATCH;
				error->job_addr   = p;
				error->cmd_offset = static_cast<uint32_t>(bad - p);
			}
			return AJM_ERROR_MALFORMED_BATCH;
		}
		RunJob(job);
		p = body + body_size;
	}

	*batch = g_ajm_next_batch.fetch_add(1, std::memory_order_relaxed);
	return OK;
}

const char* KYTY_SYSV_ABI AjmStrError(int error) {
	PRINT_NAME();
	LOGF("\t error = %d\n", error);
	return "AJM";
}

} // namespace Libs::Audio::Ajm
