// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
// SPDX-License-Identifier: GPL-2.0-only

#include "common/abi.h"
#include "common/logging/log.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/symbolDatabase.h"

#include <atomic>
#include <cinttypes>

namespace Libs {

LIB_VERSION("TextToSpeech2", 1, "TextToSpeech2", 1, 1);

namespace TextToSpeech2 {

// The firmware signatures are not public: every entry point accepts the call, returns OK and
// writes no guest memory. A title that speaks polls GetSpeechStatus until the speech ends, so
// after a Speak that call reports a finished speech.
constexpr int TEXT_TO_SPEECH2_SPEECH_FINISHED = 1;

static std::atomic<uint32_t> g_speak_requests {0};

static int KYTY_SYSV_ABI TextToSpeech2Initialize() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2InitializeInt() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2Terminate() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2Open() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2OpenInt() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2Close() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2Speak() {
	PRINT_NAME();

	const auto request = g_speak_requests.fetch_add(1, std::memory_order_relaxed) + 1;
	LOGF("\t request = %" PRIu32 "\n", request);

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2GetSpeechStatus() {
	PRINT_NAME();

	return g_speak_requests.load(std::memory_order_relaxed) == 0 ? OK
	                                                              : TEXT_TO_SPEECH2_SPEECH_FINISHED;
}

static int KYTY_SYSV_ABI TextToSpeech2GetSystemStatus() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2Cancel() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2RegisterTextConversionItem() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2GetAudioInt() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2ConvertTextInt() {
	PRINT_NAME();

	return OK;
}

static int KYTY_SYSV_ABI TextToSpeech2SynthesizeInt() {
	PRINT_NAME();

	return OK;
}

} // namespace TextToSpeech2

LIB_DEFINE(InitTextToSpeech2_1) {
	LIB_FUNC("UOjiprYwVNw", TextToSpeech2::TextToSpeech2Initialize);
	LIB_FUNC("QvASuIwj4XE", TextToSpeech2::TextToSpeech2InitializeInt);
	LIB_FUNC("SoWHuVW0gpU", TextToSpeech2::TextToSpeech2Terminate);
	LIB_FUNC("X0HZNbSiqyg", TextToSpeech2::TextToSpeech2Open);
	LIB_FUNC("cQqkxb2WPGA", TextToSpeech2::TextToSpeech2OpenInt);
	LIB_FUNC("t4e879M-cSw", TextToSpeech2::TextToSpeech2Close);
	LIB_FUNC("8ntsRd07EQA", TextToSpeech2::TextToSpeech2Speak);
	LIB_FUNC("08JSg9p6bgQ", TextToSpeech2::TextToSpeech2GetSpeechStatus);
	LIB_FUNC("+352WTlGCQI", TextToSpeech2::TextToSpeech2GetSystemStatus);
	LIB_FUNC("2jiIxUmcsGo", TextToSpeech2::TextToSpeech2Cancel);
	LIB_FUNC("LazJT1ZrQys", TextToSpeech2::TextToSpeech2RegisterTextConversionItem);
	LIB_FUNC("V7bIEgLJyXA", TextToSpeech2::TextToSpeech2GetAudioInt);
	LIB_FUNC("Vsf5spUQbC4", TextToSpeech2::TextToSpeech2ConvertTextInt);
	LIB_FUNC("jXPyR8BAzBQ", TextToSpeech2::TextToSpeech2SynthesizeInt);
}

} // namespace Libs
