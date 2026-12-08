// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-or-later

// PS4 package reader. The header layout, key derivation and PFSC handling follow shadPS4's PKG
// reader (core/file_format/pkg.cpp, before be22674f8c); the file system is walked from the
// superroot through its inodes instead of scanning blocks for directory entries.

package org.capyps5.emulator.pkg

import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.Inflater

/** Positional reads from a package file. */
interface PkgSource {
    val size: Long
    fun readFully(position: Long, buf: ByteArray, offset: Int, length: Int)
}

class PkgException(val reason: Reason, message: String) : Exception(message) {
    enum class Reason { NotPkg, Ps5Retail, NeedsKey, AddOn, DeltaPatch, Corrupt, Unsupported, NoSpace, Installed, Cancelled }
}

/** One entry of the package's file table (sce_sys files and keys). */
internal class PkgEntry(val id: Int, val flags1: Int, val flags2: Int, val offset: Long, val size: Int, val raw: ByteArray) {
    val encrypted get() = flags1 and 0x80000000.toInt() != 0
    val keyIndex get() = (flags2 ushr 12) and 0xF
}

class Ps4Pkg private constructor(private val source: PkgSource, header: ByteArray) {
    private val h = ByteBuffer.wrap(header).order(ByteOrder.BIG_ENDIAN)

    val contentId: String = String(header, 0x40, 0x24, Charsets.US_ASCII).trimEnd('\u0000')
    /** NPXS-style id inside the content id ("UP0000-CUSA00000_00-..."). */
    val titleId: String = contentId.substring(7, 16)
    val contentType: Int = h.getInt(0x74)
    val contentFlags: Int = h.getInt(0x78)
    private val pfsImageOffset: Long = h.getLong(0x410)
    private val pfsImageSize: Long = h.getLong(0x418)

    internal val entries: List<PkgEntry> = readEntries()

    val isAddOn get() = contentType == CONTENT_AC || contentType == CONTENT_AL
    val isPatch get() = contentFlags and (FLAG_FIRST_PATCH or FLAG_SUBSEQUENT_PATCH or FLAG_CUMULATIVE_PATCH) != 0
    val isDeltaPatch get() = contentFlags and FLAG_DELTA_PATCH == FLAG_DELTA_PATCH

    private fun readEntries(): List<PkgEntry> {
        val count = h.getInt(0x10)
        val tableOffset = h.getInt(0x18).toLong() and 0xFFFFFFFFL
        if (count !in 0..0x10000 || tableOffset + count * 32L > source.size) {
            throw PkgException(PkgException.Reason.Corrupt, "bad entry table")
        }
        val table = ByteArray(count * 32)
        source.readFully(tableOffset, table, 0, table.size)
        val b = ByteBuffer.wrap(table).order(ByteOrder.BIG_ENDIAN)
        return (0 until count).map { i ->
            val at = i * 32
            PkgEntry(
                id = b.getInt(at), flags1 = b.getInt(at + 8), flags2 = b.getInt(at + 12),
                offset = b.getInt(at + 16).toLong() and 0xFFFFFFFFL, size = b.getInt(at + 20),
                raw = table.copyOfRange(at, at + 32),
            )
        }
    }

    private fun entryData(entry: PkgEntry): ByteArray {
        if (entry.size < 0 || entry.offset + entry.size > source.size) {
            throw PkgException(PkgException.Reason.Corrupt, "entry 0x%x out of range".format(entry.id))
        }
        return ByteArray(entry.size).also { source.readFully(entry.offset, it, 0, it.size) }
    }

    private val dk3: ByteArray by lazy {
        val keys = entries.firstOrNull { it.id == ENTRY_KEYS }
            ?: throw PkgException(PkgException.Reason.Corrupt, "no entry keys")
        // seed digest (32), 7 digests (32 each), then 7 RSA-encrypted keys (256 each); key 3 is DK3.
        val key3 = ByteArray(256)
        source.readFully(keys.offset + 32 + 7 * 32 + 3 * 256, key3, 0, 256)
        PkgCrypto.decryptDk3(key3)
    }

    /** EKPFS of a fake-signed package, or null when the image key does not open with the fake keyset. */
    fun fakeEkpfs(): ByteArray? = runCatching {
        val imageKey = entries.first { it.id == ENTRY_IMAGE_KEY }
        PkgCrypto.decryptFakeEkpfs(PkgCrypto.decryptEntry(imageKey.raw, dk3, entryData(imageKey)))
    }.getOrNull()

    /** sce_sys files of the entry table, decrypted where needed; ids without a known name are skipped. */
    internal fun sceSysFiles(): List<Pair<String, ByteArray>> = entries.mapNotNull { entry ->
        if (entry.id < 0x400) return@mapNotNull null // keys, digests and the name table
        val name = PkgTables.entryNames[entry.id] ?: return@mapNotNull null
        val data = entryData(entry)
        when {
            !entry.encrypted -> name to data
            entry.keyIndex == 3 -> runCatching { name to PkgCrypto.decryptEntry(entry.raw, dk3, data) }.getOrNull()
            else -> null
        }
    }

    /** Opens the game file system with [ekpfs]; null when the key does not decrypt it. */
    fun openFileSystem(ekpfs: ByteArray): PfsImage? {
        val header = ByteArray(0x380)
        source.readFully(pfsImageOffset, header, 0, header.size)
        val outer = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
        val encrypted = outer.getShort(0x1C).toInt() and PFS_ENCRYPTED != 0
        val seed = header.copyOfRange(0x370, 0x380)
        val (dataKey, tweakKey) = PkgCrypto.pfsKeys(ekpfs, seed)
        val image = OuterImage(source, pfsImageOffset, pfsImageSize, if (encrypted) XtsDecryptor(dataKey, tweakKey) else null)
        val pfscOffset = image.findPfsc() ?: return null
        return PfsImage(InnerImage.open(image, pfscOffset))
    }

    companion object {
        const val MAGIC_PS4 = 0x7F434E54
        private const val ENTRY_KEYS = 0x10
        private const val ENTRY_IMAGE_KEY = 0x20
        private const val CONTENT_AC = 0x1B
        private const val CONTENT_AL = 0x1C
        private const val FLAG_FIRST_PATCH = 0x100000
        private const val FLAG_SUBSEQUENT_PATCH = 0x40000000
        private const val FLAG_DELTA_PATCH = 0x41000000
        private const val FLAG_CUMULATIVE_PATCH = 0x60000000
        private const val PFS_ENCRYPTED = 0x4

        fun open(source: PkgSource): Ps4Pkg {
            if (source.size < 0x1000) throw PkgException(PkgException.Reason.NotPkg, "file too small")
            val header = ByteArray(0x1000)
            source.readFully(0, header, 0, header.size)
            val magic = ByteBuffer.wrap(header).order(ByteOrder.BIG_ENDIAN).getInt(0)
            if (magic != MAGIC_PS4) {
                throw PkgException(PkgException.Reason.NotPkg, "not a package")
            }
            val pkg = Ps4Pkg(source, header)
            if (pkg.pfsImageOffset <= 0 || pkg.pfsImageOffset + pkg.pfsImageSize > source.size) {
                throw PkgException(PkgException.Reason.Corrupt, "PFS image out of range")
            }
            return pkg
        }

        /** First four bytes of a PS5 package ("\x7FFIH"). */
        const val MAGIC_PS5 = 0x7F464948

        /** Whether [head] starts like a PS5 package. */
        fun isPs5(head: ByteArray): Boolean =
            head.size >= 4 && ByteBuffer.wrap(head).order(ByteOrder.BIG_ENDIAN).getInt(0) == MAGIC_PS5

        /** Whether [head] (the file's first bytes) looks like a PS4 or PS5 package. */
        fun looksLikePackage(head: ByteArray): Boolean {
            if (head.size < 4) return false
            val magic = ByteBuffer.wrap(head).order(ByteOrder.BIG_ENDIAN).getInt(0)
            return magic == MAGIC_PS4 || magic == MAGIC_PS5
        }
    }
}

/** The outer (encrypted) PFS image; only the compressed inner image inside it is read. */
internal class OuterImage(
    private val source: PkgSource,
    private val base: Long,
    private val size: Long,
    private val xts: XtsDecryptor?,
) {
    private var buf = ByteArray(0)

    /** Reads [length] decrypted bytes at [offset]; returns the buffer and where they start in it. */
    fun read(offset: Long, length: Int): Pair<ByteArray, Int> {
        if (offset < 0 || length < 0 || offset + length > size) {
            throw PkgException(PkgException.Reason.Corrupt, "read past the PFS image")
        }
        val sector = XtsDecryptor.SECTOR.toLong()
        val start = offset / sector * sector
        val end = minOf(size, (offset + length + sector - 1) / sector * sector)
        val span = (end - start).toInt()
        if (buf.size < span) buf = ByteArray(maxOf(span, 0x11000))
        source.readFully(base + start, buf, 0, span)
        xts?.decrypt(buf, 0, span - span % XtsDecryptor.SECTOR, start / sector)
        return buf to (offset - start).toInt()
    }

    /** The PFSC (compressed inner image) sits on a 64 KiB boundary past the outer metadata. */
    fun findPfsc(): Long? {
        // Packagers put it right after the outer image's metadata; a wrong key never finds it,
        // so the search stops well before the end of a large image.
        var at = 0x20000L
        val limit = minOf(size, PFSC_SEARCH_LIMIT)
        while (at + 0x30 <= limit) {
            val (b, o) = read(at, 4)
            if (ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).getInt(o) == PFSC_MAGIC) return at
            at += 0x10000
        }
        return null
    }

    companion object {
        const val PFSC_MAGIC = 0x43534650 // "PFSC"
        const val PFSC_SEARCH_LIMIT = 512L * 1024 * 1024
    }
}

/** The inner PFS image, stored as zlib-compressed (or raw) blocks inside the PFSC file. */
internal class InnerImage private constructor(
    private val outer: OuterImage,
    private val pfscOffset: Long,
    private val blockSize: Int,
    private val blockMap: LongArray,
    val length: Long,
) {
    private val inflater = Inflater()
    private var cachedIndex = -1
    private val cached = ByteArray(blockSize)

    private fun block(index: Int): ByteArray {
        if (index == cachedIndex) return cached
        if (index !in 0 until blockMap.size - 1) throw PkgException(PkgException.Reason.Corrupt, "block $index out of range")
        val start = blockMap[index]
        val stored = (blockMap[index + 1] - start).toInt()
        when {
            stored == 0 -> cached.fill(0)
            stored >= blockSize -> {
                val (b, o) = outer.read(pfscOffset + start, blockSize)
                System.arraycopy(b, o, cached, 0, blockSize)
            }
            else -> {
                val (b, o) = outer.read(pfscOffset + start, stored)
                inflater.reset()
                inflater.setInput(b, o, stored)
                var produced = 0
                while (produced < blockSize && !inflater.finished()) {
                    val n = inflater.inflate(cached, produced, blockSize - produced)
                    if (n == 0 && (inflater.needsInput() || inflater.needsDictionary())) break
                    produced += n
                }
                if (produced < blockSize) cached.fill(0, produced, blockSize)
            }
        }
        cachedIndex = index
        return cached
    }

    fun read(position: Long, out: ByteArray, offset: Int, length: Int) {
        var pos = position
        var at = offset
        var left = length
        while (left > 0) {
            val index = (pos / blockSize).toInt()
            val inBlock = (pos % blockSize).toInt()
            val n = minOf(left, blockSize - inBlock)
            System.arraycopy(block(index), inBlock, out, at, n)
            pos += n
            at += n
            left -= n
        }
    }

    companion object {
        fun open(outer: OuterImage, pfscOffset: Long): InnerImage {
            val (b, o) = outer.read(pfscOffset, 0x30)
            val hdr = ByteBuffer.wrap(b, o, 0x30).order(ByteOrder.LITTLE_ENDIAN)
            val blockSize = hdr.getLong(o + 0x10)
            val mapOffset = hdr.getLong(o + 0x18)
            val dataLength = hdr.getLong(o + 0x28)
            if (blockSize !in 0x1000L..0x100000L || dataLength <= 0) {
                throw PkgException(PkgException.Reason.Corrupt, "bad PFSC header")
            }
            val blocks = ((dataLength + blockSize - 1) / blockSize).toInt()
            val map = LongArray(blocks + 1)
            var done = 0
            while (done < map.size) {
                val chunk = minOf(map.size - done, 0x8000)
                val (mb, mo) = outer.read(pfscOffset + mapOffset + done * 8L, chunk * 8)
                val mbuf = ByteBuffer.wrap(mb).order(ByteOrder.LITTLE_ENDIAN)
                for (i in 0 until chunk) map[done + i] = mbuf.getLong(mo + i * 8)
                done += chunk
            }
            return InnerImage(outer, pfscOffset, blockSize.toInt(), map, dataLength)
        }
    }
}

/** One regular file of the game's file system. */
class PfsFile internal constructor(val path: String, val size: Long, internal val start: Long)

/** The game's PFS: superroot -> uroot (app0). */
class PfsImage internal constructor(private val image: InnerImage) {
    private val blockSize: Int
    private val inodeSize: Int
    private val superroot: Int
    private val is64: Boolean

    init {
        val hdr = ByteArray(0x50)
        image.read(0, hdr, 0, hdr.size)
        val b = ByteBuffer.wrap(hdr).order(ByteOrder.LITTLE_ENDIAN)
        val mode = b.getShort(0x1C).toInt()
        blockSize = b.getInt(0x20)
        superroot = b.getLong(0x48).toInt()
        is64 = mode and 0x2 != 0
        inodeSize = if (mode and 0x1 != 0) 0x2C8 else 0xA8
        if (blockSize !in 0x1000..0x100000) throw PkgException(PkgException.Reason.Corrupt, "bad PFS block size")
        if (is64) throw PkgException(PkgException.Reason.Unsupported, "64-bit PFS layout")
    }

    private class Inode(val mode: Int, val size: Long, val blocks: Long, val loc: Long)

    private fun inode(number: Int): Inode {
        val perBlock = blockSize / inodeSize
        val pos = (1L + number / perBlock) * blockSize + (number % perBlock).toLong() * inodeSize
        val raw = ByteArray(inodeSize)
        image.read(pos, raw, 0, raw.size)
        val b = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        val locAt = if (inodeSize == 0xA8) 0x64 else 0x84 // signed inodes: 32-byte signature, then the block
        return Inode(
            mode = b.getShort(0).toInt() and 0xFFFF,
            size = b.getLong(8),
            blocks = b.getInt(0x60).toLong() and 0xFFFFFFFFL,
            loc = b.getInt(locAt).toLong() and 0xFFFFFFFFL,
        )
    }

    private class Dirent(val ino: Int, val type: Int, val name: String)

    private fun list(dir: Inode): List<Dirent> {
        val result = mutableListOf<Dirent>()
        val bytes = minOf(dir.size, dir.blocks * blockSize)
        if (bytes <= 0 || bytes > 64L * 1024 * 1024) return result
        val data = ByteArray(bytes.toInt())
        image.read(dir.loc * blockSize, data, 0, data.size)
        val b = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        var blockStart = 0
        while (blockStart < data.size) {
            val blockEnd = minOf(data.size, blockStart + blockSize)
            var at = blockStart
            while (at + 16 <= blockEnd) {
                val ino = b.getInt(at)
                val type = b.getInt(at + 4)
                val nameLen = b.getInt(at + 8)
                val entSize = b.getInt(at + 12)
                if (entSize < 16 || at + entSize > blockEnd || nameLen !in 0..(entSize - 16)) break
                if (ino != 0) result += Dirent(ino, type, String(data, at + 16, nameLen, Charsets.UTF_8))
                at += entSize
            }
            blockStart += blockSize
        }
        return result
    }

    /** Every regular file under uroot, in on-disk order. */
    fun files(): List<PfsFile> {
        val uroot = list(inode(superroot)).firstOrNull { it.type == TYPE_DIR && it.name == "uroot" }
            ?: throw PkgException(PkgException.Reason.Corrupt, "no uroot in the PFS")
        val files = mutableListOf<PfsFile>()
        val seen = HashSet<Int>()
        fun walk(ino: Int, prefix: String) {
            if (!seen.add(ino) || seen.size > 1_000_000) return
            for (entry in list(inode(ino))) {
                if (entry.name.isEmpty() || entry.name == "." || entry.name == ".." || '/' in entry.name || '\\' in entry.name) continue
                val path = if (prefix.isEmpty()) entry.name else "$prefix/${entry.name}"
                when (entry.type) {
                    TYPE_FILE -> {
                        val node = inode(entry.ino)
                        if (node.size > node.blocks * blockSize) {
                            throw PkgException(PkgException.Reason.Corrupt, "file larger than its blocks: $path")
                        }
                        files += PfsFile(path, node.size, node.loc * blockSize)
                    }
                    TYPE_DIR -> walk(entry.ino, path)
                }
            }
        }
        walk(uroot.ino, "")
        return files.sortedBy { it.start }
    }

    /** Copies [file] to [target]; [onBytes] gets each written chunk's size and may throw to cancel. */
    fun extract(file: PfsFile, target: File, onBytes: (Int) -> Unit) {
        target.parentFile?.mkdirs()
        val chunk = ByteArray(blockSize)
        FileOutputStream(target).use { out ->
            var done = 0L
            while (done < file.size) {
                val n = minOf(chunk.size.toLong(), file.size - done).toInt()
                image.read(file.start + done, chunk, 0, n)
                out.write(chunk, 0, n)
                done += n
                onBytes(n)
            }
        }
    }

    private companion object {
        const val TYPE_FILE = 2
        const val TYPE_DIR = 3
    }
}
