package com.enterprise.ragcache;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Base64;
import java.util.HexFormat;

public final class Utils {

    // Centralized source of truth matching Redis Index and Postgres
    // container specifications
    public static final int VECTOR_TARGET_DIMENSIONS = 1024;

    // To avoid creating new encoder without padding instances for
    // every invocation.
    private static final Base64.Encoder BASE64_URL_ENCODER_NO_PAD =
        Base64.getUrlEncoder().withoutPadding();

    // Prevent direct instantiation of this utility class
    private Utils() {}

    /**
     * Defensively forces any raw float array to perfectly align with the
     * system's 1024-dimension rules.
     * Handles zero-padding for smaller vectors and throws an exception to
     * prevent data corruption for larger ones.
     *
     * @param rawEmbedding The unaligned vector array returned by the embedding
     * model registry.
     * @return A validated float array precisely 1,024 elements long.
     */
    public static float[] alignVector(float[] rawEmbedding) {
        if (rawEmbedding == null) {
            throw new IllegalArgumentException(
                "Critical Error: Cannot process a null vector embedding array.");
        }

        if (rawEmbedding.length == VECTOR_TARGET_DIMENSIONS) {
            // Perfectly matched, bypass allocation overhead entirely
            return rawEmbedding;
        }

        if (rawEmbedding.length < VECTOR_TARGET_DIMENSIONS) {
            // Safe, lossless zero-padding to satisfy system constraints
            float[] paddedEmbedding = new float[VECTOR_TARGET_DIMENSIONS];
            System.arraycopy(rawEmbedding, 0, paddedEmbedding, 0,
                rawEmbedding.length);
            return paddedEmbedding;
        }

        // DO NOT TRUNCATE: Treat larger vectors as a system misconfiguration
        // to protect index accuracy
        throw new IllegalArgumentException("""
            Critical Dimension Mismatch: The model generated a vector with
            %d dimensions, but the system configuration strictly limits bounds
            to %d. Truncating will destroy search accuracy. Please verify
            model settings or system infrastructure inputs.""".formatted(
                rawEmbedding.length, VECTOR_TARGET_DIMENSIONS));
    }

    public static String getStringHash(String s) {
       try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            byte[] hash = digest.digest(s.getBytes(StandardCharsets.UTF_8));
            return BASE64_URL_ENCODER_NO_PAD.encodeToString(hash);
        } catch(NoSuchAlgorithmException ex) {
            throw new IllegalStateException(ex);
        }
    }
}
