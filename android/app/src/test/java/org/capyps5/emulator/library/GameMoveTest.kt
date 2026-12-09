// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.library

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class GameMoveTest {
    @get:Rule val temp = TemporaryFolder()

    private fun makeGame(dir: File): File = dir.apply {
        File(this, "sce_sys").mkdirs()
        File(this, "eboot.bin").writeBytes(ByteArray(3_000_000) { it.toByte() })
        File(this, "sce_sys/param.sfo").writeBytes(ByteArray(20) { 7 })
    }

    @Test
    fun renameOnTheSameVolume() {
        val game = makeGame(File(temp.newFolder("a"), "CUSA00000"))
        val target = temp.newFolder("b")
        val dest = GameMove.move(game, 3_000_020, target)
        assertEquals(File(target, "CUSA00000").canonicalPath, dest.canonicalPath)
        assertFalse(game.exists())
        assertEquals(20, File(dest, "sce_sys/param.sfo").length())
    }

    @Test
    fun copyAcrossVolumesKeepsEveryByteAndReportsProgress() {
        val game = makeGame(File(temp.newFolder("a"), "CUSA00000"))
        val original = File(game, "eboot.bin").readBytes()
        val target = temp.newFolder("b")
        var last = 0L
        val dest = GameMove.move(game, 3_000_020, target, onProgress = { done, _ -> last = done }, allowRename = false)
        assertArrayEquals(original, File(dest, "eboot.bin").readBytes())
        assertEquals(3_000_020L, last)
        assertFalse(game.exists())
        assertFalse(File(target, ".CUSA00000.moving").exists())
    }

    @Test
    fun cancelLeavesTheGameAndNoStaging() {
        val game = makeGame(File(temp.newFolder("a"), "CUSA00000"))
        val target = temp.newFolder("b")
        var reads = 0
        try {
            GameMove.move(game, 3_000_020, target, cancelled = { ++reads > 2 }, allowRename = false)
            fail("expected a cancellation")
        } catch (e: GameMove.MoveException) {
            assertEquals(GameMove.Reason.Cancelled, e.reason)
        }
        assertTrue(File(game, "eboot.bin").isFile)
        assertFalse(File(target, "CUSA00000").exists())
        assertFalse(File(target, ".CUSA00000.moving").exists())
    }

    @Test
    fun existingDestinationIsRefused() {
        val game = makeGame(File(temp.newFolder("a"), "CUSA00000"))
        val target = temp.newFolder("b")
        File(target, "CUSA00000").mkdirs()
        try {
            GameMove.move(game, 3_000_020, target)
            fail("expected a refusal")
        } catch (e: GameMove.MoveException) {
            assertEquals(GameMove.Reason.Exists, e.reason)
        }
        assertTrue(File(game, "eboot.bin").isFile)
    }

    @Test
    fun sameFolderIsRefused() {
        val root = temp.newFolder("a")
        val game = makeGame(File(root, "CUSA00000"))
        try {
            GameMove.move(game, 3_000_020, root)
            fail("expected a refusal")
        } catch (e: GameMove.MoveException) {
            assertEquals(GameMove.Reason.SameFolder, e.reason)
        }
    }
}
