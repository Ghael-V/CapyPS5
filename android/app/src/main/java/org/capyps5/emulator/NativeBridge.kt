// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator

import android.util.Log
import android.view.Surface

object NativeBridge {
    private const val TAG = "CapyPS5-Native"

    init {
        try {
            System.loadLibrary("c++_shared")
            System.loadLibrary("capyps5")
            Log.i(TAG, "Native libraries loaded successfully")
        } catch (e: UnsatisfiedLinkError) {
            Log.e(TAG, "Failed to load CapyPS5 native library", e)
        }
    }

    external fun nativeInit(filesDir: String, cacheDir: String)
    external fun nativeSetSurface(surface: Surface)
    external fun nativeDestroySurface()
    external fun nativeStartGame(gamePath: String, elfPath: String): Boolean
    external fun nativeStopGame()
    /** Copies `member` of a game archive (.zar) to `dest`; false when it cannot be read. */
    external fun nativeArchiveExtract(archive: String, member: String, dest: String): Boolean
    /** Sets a core option (a debug.capy.* name) for this session; call before nativeStartGame. */
    external fun nativeSetOption(name: String, value: Long)

    /** A text option such as the post-processing chain; it may change while the game runs. */
    external fun nativeSetTextOption(name: String, value: String)
    /** Vulkan driver for this session; an empty library keeps the system driver. Call before nativeStartGame. */
    external fun nativeSetGpuDriver(nativeLibraryDir: String, driverDir: String, library: String)
    external fun nativeSendControllerInput(
        buttons: Int,
        lx: Float,
        ly: Float,
        rx: Float,
        ry: Float,
        l2: Float,
        r2: Float
    )
    external fun nativeGetVersion(): String
    /** On-screen touchpad: [finger] 0 or 1, [x]/[y] normalized to the pad (0..1). */
    external fun nativeSendTouch(finger: Int, down: Boolean, x: Float, y: Float)
    /** Touchpad click, merged into whatever the controllers send. */
    external fun nativeSetTouchpadClick(down: Boolean)

    /** System overlay (IME keyboard / system dialogs): true while a dialog is on screen. */
    external fun nativeOverlayActive(): Boolean
    /** Current IME dialog text; empty when no IME dialog is open. */
    external fun nativeOverlayText(): String
    /** Current IME dialog title; empty when none. */
    external fun nativeOverlayTitle(): String
    /** Touch on the game surface, in surface pixels; [down] = finger pressed. */
    external fun nativeOverlayMouse(x: Float, y: Float, down: Boolean)
    /** Replaces the IME dialog text (live sync from the frontend text field). */
    external fun nativeOverlaySetText(text: String)
    /** Confirms (Enter) the visible dialog. */
    external fun nativeOverlayAccept()
    /** Cancels the visible dialog. */
    external fun nativeOverlayCancel()

    /** Render passes of the last frame, 5 longs each; see LayersPanel. */
    external fun nativeGetPasses(): LongArray
    external fun nativeSetPassSkipped(pixelShader: Long, skipped: Boolean)
    external fun nativeClearSkippedPasses()

    /** Cumulative counters; layout matches nativeGetStats() in capyps5_jni.cpp. */
    external fun nativeGetStats(): LongArray

    /** Progress of a package extraction; returning false cancels it. */
    fun interface PkgProgress {
        fun onProgress(done: Long, total: Long): Boolean
    }

    /** Path of the Kraken helper program that decodes PS5 package blocks (a separate GPL-3.0 executable). */
    external fun nativeSetKrakenHelper(path: String)

    /** Fake/debug PS5 package at [path]: "titleId	contentId	totalBytes", or "!reason	message". */
    external fun nativePs5PkgInfo(path: String): String

    /** Writes the package's files into [outDir]: "" on success, or "!reason	message". */
    external fun nativePs5PkgExtract(path: String, outDir: String, listener: PkgProgress): String

    const val STAT_GAME_FRAMES = 0
    const val STAT_HOST_PRESENTS = 1
    const val STAT_MAX_FRAME_NS = 2 // reset to 0 on every read
    const val STAT_WAIT_TIMEOUTS = 3
    const val STAT_WAIT_UNMAPPED = 4
    const val STAT_NULL_BUFFERS = 5
    const val STAT_RUNNING = 6
    const val STAT_GENERATED_FRAMES = 7 // CapyPS5 Framegen presents

    // Button bitmasks corresponding to PS5 DualSense
    const val BTN_SELECT = 1 shl 0
    const val BTN_L3 = 1 shl 1
    const val BTN_R3 = 1 shl 2
    const val BTN_START = 1 shl 3
    const val BTN_UP = 1 shl 4
    const val BTN_RIGHT = 1 shl 5
    const val BTN_DOWN = 1 shl 6
    const val BTN_LEFT = 1 shl 7
    const val BTN_L2 = 1 shl 8
    const val BTN_R2 = 1 shl 9
    const val BTN_L1 = 1 shl 10
    const val BTN_R1 = 1 shl 11
    const val BTN_TRIANGLE = 1 shl 12
    const val BTN_CIRCLE = 1 shl 13
    const val BTN_CROSS = 1 shl 14
    const val BTN_SQUARE = 1 shl 15
    const val BTN_TOUCHPAD = 1 shl 16
}
