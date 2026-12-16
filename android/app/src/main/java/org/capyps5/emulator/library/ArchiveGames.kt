// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.library

import org.capyps5.emulator.NativeBridge
import java.io.File
import java.util.concurrent.ConcurrentHashMap

/**
 * Games packed as a ZArchive (`.zar`, made with the ZArchive tool from a dumped game folder). The
 * core reads them directly; the library extracts only their metadata (param files, icons and the
 * trophy package) to a cache folder laid out like a game folder, so everything that reads
 * `sce_sys` keeps working.
 */
object ArchiveGames {
    private val metadataDirs = ConcurrentHashMap<String, File>()

    /** Members copied out of the archive, relative to its root. */
    private val METADATA = listOf(
        "sce_sys/param.json", "sce_sys/param.sfo", "sce_sys/icon0.png", "sce_sys/pic0.png",
        "sce_sys/pic1.png", "ue4commandline.txt", "uecommandline.txt",
    ) + (0..3).map { "sce_sys/trophy2/trophy%02d.ucp".format(it) }

    fun isArchive(file: File): Boolean = file.isFile && file.extension.equals("zar", ignoreCase = true)

    fun isArchivePath(path: String): Boolean = path.endsWith(".zar", ignoreCase = true)

    /**
     * The cache folder holding the metadata of [archive], extracted once per archive version (its
     * size and modification time), or null when the archive has no eboot.bin.
     */
    fun metadataDir(archive: File, cacheRoot: File): File? {
        val dir = File(cacheRoot, "zar/%s-%x-%x".format(
            archive.nameWithoutExtension.replace(Regex("[^A-Za-z0-9._-]"), "_"),
            archive.length(), archive.lastModified(),
        ))
        val done = File(dir, ".complete")
        if (!done.isFile) {
            dir.deleteRecursively()
            File(dir, "sce_sys/trophy2").mkdirs()
            val path = archive.absolutePath
            // Without a param file it is not a game archive.
            if (!NativeBridge.nativeArchiveExtract(path, "sce_sys/param.json", File(dir, "sce_sys/param.json").path) &&
                !NativeBridge.nativeArchiveExtract(path, "sce_sys/param.sfo", File(dir, "sce_sys/param.sfo").path)
            ) {
                dir.deleteRecursively()
                return null
            }
            for (member in METADATA) {
                val target = File(dir, member)
                if (!target.exists()) NativeBridge.nativeArchiveExtract(path, member, target.path)
            }
            done.writeText(path)
        }
        metadataDirs[archive.absolutePath] = dir
        return dir
    }

    /**
     * The folder whose `sce_sys` describes the game at [gamePath]: the game folder itself, or the
     * metadata cache of an archive scanned earlier.
     */
    fun metadataPath(gamePath: String): String =
        if (isArchivePath(gamePath)) metadataDirs[gamePath]?.path ?: gamePath else gamePath
}
