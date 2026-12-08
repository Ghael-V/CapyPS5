// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.library

import org.capyps5.emulator.model.GameItem
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class GameRemovalTest {
    @get:Rule val temp = TemporaryFolder()

    private fun game(dir: File) = GameItem("CUSA00000", "Test", dir.path, File(dir, "eboot.bin").path)

    private fun makeGame(dir: File): File = dir.apply {
        File(this, "sce_sys").mkdirs()
        File(this, "eboot.bin").writeBytes(ByteArray(100))
        File(this, "sce_sys/param.sfo").writeBytes(ByteArray(20))
    }

    @Test
    fun gameInsideLibraryIsRemovedWithItsSize() {
        val root = temp.newFolder("lib")
        val dir = makeGame(File(root, "CUSA00000"))
        val other = makeGame(File(root, "CUSA11111"))
        val check = GameRemoval.check(game(dir), listOf(root.path))
        check as GameRemoval.Check.Removable
        assertEquals(120L, check.bytes)
        assertTrue(GameRemoval.delete(check.directory).isSuccess)
        assertFalse(dir.exists())
        assertTrue(root.isDirectory && other.isDirectory)
    }

    @Test
    fun libraryRootIsRefused() {
        val root = makeGame(temp.newFolder("lib"))
        val check = GameRemoval.check(game(root), listOf(root.path))
        assertEquals(GameRemoval.Reason.LibraryRoot, (check as GameRemoval.Check.Refused).reason)
        assertTrue(File(root, "eboot.bin").isFile)
    }

    @Test
    fun folderOutsideTheLibraryIsRefused() {
        val root = temp.newFolder("lib")
        val dir = makeGame(temp.newFolder("Download"))
        val check = GameRemoval.check(game(dir), listOf(root.path))
        assertEquals(GameRemoval.Reason.OutsideLibrary, (check as GameRemoval.Check.Refused).reason)
    }

    @Test
    fun siblingFolderWithTheSamePrefixIsOutside() {
        val root = temp.newFolder("lib")
        val dir = makeGame(temp.newFolder("lib2"))
        val check = GameRemoval.check(game(dir), listOf(root.path))
        assertEquals(GameRemoval.Reason.OutsideLibrary, (check as GameRemoval.Check.Refused).reason)
    }

    @Test
    fun folderHoldingASecondGameIsRefused() {
        val root = temp.newFolder("lib")
        val dir = makeGame(File(root, "Collection"))
        makeGame(File(dir, "Bonus"))
        val check = GameRemoval.check(game(dir), listOf(root.path))
        assertEquals(GameRemoval.Reason.SeveralGames, (check as GameRemoval.Check.Refused).reason)
    }

    @Test
    fun missingFolderIsReported() {
        val root = temp.newFolder("lib")
        val check = GameRemoval.check(game(File(root, "gone")), listOf(root.path))
        assertEquals(GameRemoval.Reason.Missing, (check as GameRemoval.Check.Refused).reason)
    }
}
