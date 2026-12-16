// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.library

import org.capyps5.emulator.model.GameItem
import java.io.File
import java.io.IOException
import java.nio.file.FileVisitResult
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.SimpleFileVisitor
import java.nio.file.attribute.BasicFileAttributes

/**
 * Uninstalling a game deletes its folder, and only when that folder is plainly one game inside a
 * library folder: never a library folder itself, nothing outside them, and never a folder that
 * holds a second game. Saves, trophies and per-game settings live elsewhere and are kept.
 */
object GameRemoval {
    sealed interface Check {
        data class Removable(val directory: File, val bytes: Long) : Check
        /** Why the folder is not deleted; the user can remove it by hand. */
        data class Refused(val reason: Reason, val directory: String) : Check
    }

    enum class Reason { OutsideLibrary, LibraryRoot, SeveralGames, Missing }

    /** Walks the folder once (size and game count), so call it off the main thread. */
    fun check(game: GameItem, libraryPaths: List<String>): Check {
        val directory = File(game.directoryPath)
        // A game archive (.zar) is one file inside a library folder.
        if (game.isArchive) {
            if (!directory.isFile) return Check.Refused(Reason.Missing, game.directoryPath)
            val file = directory.canonicalFile
            val inside = libraryPaths.any { file.path.startsWith(File(it).canonicalFile.path + File.separator) }
            return if (inside) Check.Removable(file, file.length()) else Check.Refused(Reason.OutsideLibrary, file.path)
        }
        if (!directory.isDirectory) return Check.Refused(Reason.Missing, game.directoryPath)
        val dir = directory.canonicalFile
        val roots = libraryPaths.map { File(it).canonicalFile }
        if (roots.any { it == dir }) return Check.Refused(Reason.LibraryRoot, dir.path)
        if (roots.none { dir.path.startsWith(it.path + File.separator) }) {
            return Check.Refused(Reason.OutsideLibrary, dir.path)
        }
        if (!File(game.elfPath).canonicalFile.path.startsWith(dir.path + File.separator)) {
            return Check.Refused(Reason.OutsideLibrary, dir.path)
        }
        var bytes = 0L
        var eboots = 0
        walk(dir.toPath()) { file, attrs ->
            bytes += attrs.size()
            if (file.fileName.toString().equals("eboot.bin", ignoreCase = true)) eboots++
        }
        if (eboots > 1) return Check.Refused(Reason.SeveralGames, dir.path)
        return Check.Removable(dir, bytes)
    }

    /**
     * Deletes [directory] (a [Check.Removable] result, or a game archive file); links are removed,
     * never followed.
     */
    fun delete(directory: File): Result<Unit> = runCatching {
        Files.walkFileTree(directory.toPath(), object : SimpleFileVisitor<Path>() {
            override fun visitFile(file: Path, attrs: BasicFileAttributes): FileVisitResult {
                Files.delete(file)
                return FileVisitResult.CONTINUE
            }

            override fun postVisitDirectory(dir: Path, exc: IOException?): FileVisitResult {
                if (exc != null) throw exc
                Files.delete(dir)
                return FileVisitResult.CONTINUE
            }
        })
    }

    private fun walk(root: Path, onFile: (Path, BasicFileAttributes) -> Unit) {
        Files.walkFileTree(root, object : SimpleFileVisitor<Path>() {
            override fun visitFile(file: Path, attrs: BasicFileAttributes): FileVisitResult {
                onFile(file, attrs)
                return FileVisitResult.CONTINUE
            }

            override fun visitFileFailed(file: Path, exc: IOException): FileVisitResult = FileVisitResult.CONTINUE
        })
    }
}
