// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.library

import java.io.File
import java.io.IOException
import java.nio.file.FileVisitResult
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.SimpleFileVisitor
import java.nio.file.StandardCopyOption
import java.nio.file.attribute.BasicFileAttributes

/**
 * Moves one game folder (a [GameRemoval.Check.Removable] directory) into another library folder.
 * On the same volume it is a rename. Across volumes (internal storage to SD card) it copies into a
 * hidden staging folder, renames that into place once complete, and only then deletes the source, so
 * a cancelled or failed move leaves the game where it was and nothing half-copied behind.
 */
object GameMove {
    enum class Reason { SameFolder, Exists, NoSpace, Cancelled }

    class MoveException(val reason: Reason, message: String) : IOException(message)

    /** Space kept free on the destination beyond the game itself. */
    private const val SPACE_MARGIN = 64L shl 20
    private const val BUFFER = 1 shl 20

    /**
     * Moves [source] (holding [bytes]) into [targetRoot]; returns the new folder. [onProgress] gets
     * copied and total bytes; [cancelled] is polled between buffers.
     */
    fun move(
        source: File,
        bytes: Long,
        targetRoot: File,
        onProgress: (Long, Long) -> Unit = { _, _ -> },
        cancelled: () -> Boolean = { false },
        // Tests turn it off to exercise the cross-volume copy on one disk.
        allowRename: Boolean = true,
    ): File {
        val from = source.canonicalFile
        val root = targetRoot.canonicalFile
        if (from.parentFile == root) throw MoveException(Reason.SameFolder, root.path)
        val dest = File(root, from.name)
        if (dest.exists()) throw MoveException(Reason.Exists, dest.path)
        if (!root.isDirectory && !root.mkdirs()) throw IOException("cannot create ${root.path}")

        // Same volume: a rename, instant and atomic.
        if (allowRename && from.renameTo(dest)) {
            onProgress(bytes, bytes)
            return dest
        }

        val free = root.usableSpace
        if (free < bytes + SPACE_MARGIN) throw MoveException(Reason.NoSpace, (bytes + SPACE_MARGIN - free).toString())

        val staging = File(root, ".${from.name}.moving")
        if (staging.exists()) GameRemoval.delete(staging).getOrThrow()
        try {
            copyTree(from.toPath(), staging.toPath(), bytes, onProgress, cancelled)
            if (cancelled()) throw MoveException(Reason.Cancelled, from.path)
            Files.move(staging.toPath(), dest.toPath(), StandardCopyOption.ATOMIC_MOVE)
        } catch (error: Throwable) {
            GameRemoval.delete(staging)
            throw error
        }
        // The copy is complete and in place; a source that cannot be removed only wastes space.
        GameRemoval.delete(from)
        return dest
    }

    private fun copyTree(
        from: Path,
        to: Path,
        total: Long,
        onProgress: (Long, Long) -> Unit,
        cancelled: () -> Boolean,
    ) {
        var done = 0L
        val buffer = ByteArray(BUFFER)
        onProgress(0, total)
        Files.walkFileTree(from, object : SimpleFileVisitor<Path>() {
            override fun preVisitDirectory(dir: Path, attrs: BasicFileAttributes): FileVisitResult {
                Files.createDirectories(to.resolve(from.relativize(dir).toString()))
                return FileVisitResult.CONTINUE
            }

            override fun visitFile(file: Path, attrs: BasicFileAttributes): FileVisitResult {
                if (!attrs.isRegularFile) return FileVisitResult.CONTINUE
                val target = to.resolve(from.relativize(file).toString())
                Files.newInputStream(file).use { input ->
                    Files.newOutputStream(target).use { output ->
                        while (true) {
                            if (cancelled()) throw MoveException(Reason.Cancelled, file.toString())
                            val n = input.read(buffer)
                            if (n < 0) break
                            output.write(buffer, 0, n)
                            done += n
                            onProgress(done, total)
                        }
                    }
                }
                if (Files.size(target) != attrs.size()) throw IOException("short copy of $file")
                return FileVisitResult.CONTINUE
            }
        })
    }
}
