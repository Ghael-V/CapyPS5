// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

package org.capyps5.emulator.pkg

import android.content.Context
import android.net.Uri
import java.io.File

/**
 * Package keys the user supplies from their own console: one per line, a content id
 * (UP0000-CUSA00000_00-XXXXXXXXXXXXXXXX) or title id (CUSA00000), then its 32-byte EKPFS in hex.
 * Separators may be spaces, '=', ':' or ','; lines starting with '#' or ';' are comments.
 */
object PkgKeys {
    private fun file(context: Context) = File(context.filesDir, "pkg_keys.txt")

    private val HEX64 = Regex("^[0-9a-fA-F]{64}$")
    private val ID = Regex("^[A-Z0-9]{6}-[A-Z]{4}\\d{5}_\\d{2}-[A-Z0-9]{16}$|^[A-Z]{4}\\d{5}$")

    internal fun parse(text: String): Map<String, String> {
        val keys = linkedMapOf<String, String>()
        for (raw in text.lineSequence()) {
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith("#") || line.startsWith(";")) continue
            val parts = line.split(Regex("[\\s=:,]+")).filter { it.isNotEmpty() }
            val id = parts.firstOrNull { ID.matches(it.uppercase()) }?.uppercase() ?: continue
            val key = parts.firstOrNull { HEX64.matches(it) }?.lowercase() ?: continue
            keys[id] = key
        }
        return keys
    }

    private fun load(context: Context): Map<String, String> =
        runCatching { parse(file(context).readText()) }.getOrDefault(emptyMap())

    /** Adds the keys of a picked file to the stored ones; returns how many were read. */
    fun import(context: Context, uri: Uri): Int {
        val text = context.contentResolver.openInputStream(uri)?.use { it.reader().readText() } ?: return 0
        val added = parse(text)
        if (added.isEmpty()) return 0
        val merged = LinkedHashMap(load(context)).apply { putAll(added) }
        file(context).writeText(merged.entries.joinToString("\n", postfix = "\n") { "${it.key} = ${it.value}" })
        return added.size
    }

    fun count(context: Context): Int = load(context).size

    /** The user's EKPFS for this package: by content id first, then by title id. */
    fun ekpfsFor(context: Context, contentId: String, titleId: String): ByteArray? {
        val keys = load(context)
        val hex = keys[contentId.uppercase()] ?: keys[titleId.uppercase()] ?: return null
        return ByteArray(32) { i -> hex.substring(i * 2, i * 2 + 2).toInt(16).toByte() }
    }
}
