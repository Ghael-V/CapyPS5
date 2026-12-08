// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-or-later

// Key derivation follows shadPS4's PKG reader (core/crypto/crypto.cpp, before be22674f8c);
// the AES-XTS sector decryption is batched so the platform's hardware AES does the bulk work.

package org.capyps5.emulator.pkg

import java.math.BigInteger
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.KeyFactory
import java.security.MessageDigest
import java.security.PrivateKey
import java.security.spec.RSAPrivateCrtKeySpec
import javax.crypto.Cipher
import javax.crypto.Mac
import javax.crypto.spec.IvParameterSpec
import javax.crypto.spec.SecretKeySpec

internal object PkgCrypto {
    private fun hex(s: String) = BigInteger(s, 16)

    private fun privateKey(k: RsaKeyHex): PrivateKey = KeyFactory.getInstance("RSA").generatePrivate(
        RSAPrivateCrtKeySpec(
            hex(k.modulus), hex(k.publicExponent), hex(k.privateExponent), hex(k.prime1), hex(k.prime2),
            hex(k.exponent1), hex(k.exponent2), hex(k.coefficient),
        )
    )

    /** RSA-2048 PKCS#1 v1.5 decryption; the first 32 bytes of the message are the key. */
    private fun rsaDecrypt32(key: RsaKeyHex, cipherText: ByteArray): ByteArray {
        val cipher = Cipher.getInstance("RSA/ECB/PKCS1Padding")
        cipher.init(Cipher.DECRYPT_MODE, privateKey(key))
        val plain = cipher.doFinal(cipherText)
        require(plain.size >= 32) { "short RSA message" }
        return plain.copyOf(32)
    }

    /** Derived key 3, from the fourth key of the ENTRY_KEYS entry. */
    fun decryptDk3(key3: ByteArray): ByteArray = rsaDecrypt32(PkgTables.derivedKey3, key3)

    /** EKPFS of a fake-signed package, from the decrypted IMAGE_KEY entry. */
    fun decryptFakeEkpfs(imageKey: ByteArray): ByteArray = rsaDecrypt32(PkgTables.fakeKeyset, imageKey)

    /**
     * Decrypts an encrypted table entry (key index 3): SHA-256 over the raw 32-byte table entry and
     * DK3 gives the IV (first half) and AES-128-CBC key (second half).
     */
    fun decryptEntry(rawEntry: ByteArray, dk3: ByteArray, data: ByteArray): ByteArray {
        val sha = MessageDigest.getInstance("SHA-256")
        sha.update(rawEntry)
        sha.update(dk3)
        val ivKey = sha.digest()
        val cipher = Cipher.getInstance("AES/CBC/NoPadding")
        cipher.init(
            Cipher.DECRYPT_MODE, SecretKeySpec(ivKey, 16, 16, "AES"), IvParameterSpec(ivKey, 0, 16),
        )
        val length = data.size and 15.inv()
        val out = data.copyOf()
        if (length > 0) cipher.doFinal(data, 0, length, out, 0)
        return out
    }

    /** Data and tweak keys of the PFS image: HMAC-SHA256(EKPFS, 1 || seed). */
    fun pfsKeys(ekpfs: ByteArray, seed: ByteArray): Pair<ByteArray, ByteArray> {
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(ekpfs, "HmacSHA256"))
        mac.update(byteArrayOf(1, 0, 0, 0))
        mac.update(seed)
        val digest = mac.doFinal()
        val tweakKey = digest.copyOfRange(0, 16)
        val dataKey = digest.copyOfRange(16, 32)
        return dataKey to tweakKey
    }
}

/** AES-128-XTS decryption of 0x1000-byte sectors, numbered from the start of the PFS image. */
internal class XtsDecryptor(dataKey: ByteArray, tweakKey: ByteArray) {
    private val data = Cipher.getInstance("AES/ECB/NoPadding").apply {
        init(Cipher.DECRYPT_MODE, SecretKeySpec(dataKey, "AES"))
    }
    private val tweak = Cipher.getInstance("AES/ECB/NoPadding").apply {
        init(Cipher.ENCRYPT_MODE, SecretKeySpec(tweakKey, "AES"))
    }
    private var tweaks = ByteArray(0)
    private var sectorTweaks = ByteArray(0)

    /** Decrypts [length] bytes (whole sectors) of [buf] at [offset] in place; [firstSector] is the first one's index. */
    fun decrypt(buf: ByteArray, offset: Int, length: Int, firstSector: Long) {
        require(length % SECTOR == 0)
        val sectors = length / SECTOR
        if (sectors == 0) return
        // One encryption for the initial tweak of every sector.
        if (sectorTweaks.size < sectors * 16) sectorTweaks = ByteArray(sectors * 16)
        val sectorBuf = ByteBuffer.wrap(sectorTweaks).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until sectors) {
            sectorBuf.putLong(i * 16, firstSector + i)
            sectorBuf.putLong(i * 16 + 8, 0)
        }
        tweak.doFinal(sectorTweaks, 0, sectors * 16, sectorTweaks, 0)
        // Expand to one tweak per 16-byte block (multiplication by x in GF(2^128)).
        if (tweaks.size < length) tweaks = ByteArray(length)
        val t = ByteBuffer.wrap(tweaks).order(ByteOrder.LITTLE_ENDIAN)
        for (s in 0 until sectors) {
            var lo = sectorBuf.getLong(s * 16)
            var hi = sectorBuf.getLong(s * 16 + 8)
            val base = s * SECTOR
            var b = 0
            while (b < SECTOR) {
                t.putLong(base + b, lo)
                t.putLong(base + b + 8, hi)
                val carry = hi ushr 63
                hi = (hi shl 1) or (lo ushr 63)
                lo = (lo shl 1) xor (0x87L * carry)
                b += 16
            }
        }
        val d = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
        xor(d, offset, t, length)
        data.doFinal(buf, offset, length, buf, offset)
        xor(d, offset, t, length)
    }

    private fun xor(d: ByteBuffer, offset: Int, t: ByteBuffer, length: Int) {
        var i = 0
        while (i < length) {
            d.putLong(offset + i, d.getLong(offset + i) xor t.getLong(i))
            i += 8
        }
    }

    companion object {
        const val SECTOR = 0x1000
    }
}
