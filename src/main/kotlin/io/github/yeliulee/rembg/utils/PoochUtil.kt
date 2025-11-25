package io.github.yeliulee.rembg.utils

import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.HexFormat

class PoochUtil private constructor() {

    private val client: HttpClient =
        HttpClient.newBuilder()
            .followRedirects(HttpClient.Redirect.ALWAYS)
            .build()

    /**
     * Download file and save to target path.
     */
    @Throws(Exception::class)
    fun fetch(
        url: String,
        target: Path,
        expectedHash: String? = null,
        algorithm: String = "SHA-256"
    ): Path {
        // Ensure parent directory exists
        Files.createDirectories(target.parent)

        // Download only if file doesn't exist
        if (!Files.exists(target)) {

            val request = HttpRequest.newBuilder()
                .uri(URI.create(url))
                .build()

            val response = client.send(request, HttpResponse.BodyHandlers.ofInputStream())

            response.body().use { input ->
                Files.copy(input, target, StandardCopyOption.REPLACE_EXISTING)
            }
        }

        // Verify hash (optional)
        if (expectedHash != null) {
            val actual = hashOf(target, algorithm)
            if (!actual.equals(expectedHash, ignoreCase = true)) {
                throw IllegalStateException("Hash mismatch! expected=$expectedHash actual=$actual")
            }
        }

        return target
    }

    private fun hashOf(path: Path, algorithm: String): String {
        val digest = MessageDigest.getInstance(algorithm)
        Files.newInputStream(path).use { input ->
            val buf = ByteArray(8192)
            while (true) {
                val len = input.read(buf)
                if (len <= 0) break
                digest.update(buf, 0, len)
            }
        }
        return HexFormat.of().formatHex(digest.digest())
    }

    companion object {
        /** Global lazy-loaded instance */
        val instance: PoochUtil by lazy { PoochUtil() }
    }
}
