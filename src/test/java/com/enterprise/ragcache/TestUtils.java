package com.enterprise.ragcache;

import redis.clients.jedis.RedisClient;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.net.InetSocketAddress;
import java.net.Socket;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.util.Collections;
import java.util.List;
import java.util.Set;
import java.util.HashSet;

public final class TestUtils {

    public static final String TEST_DOC_PREFIX = "it-test:";

    private static final boolean enforceOrderedTags =
        SystemConfig.getBoolean("CACHE_ENFORCE_ORDERED_TAGS", true);

    private TestUtils() {
        // Utility class
    }

    /**
     * Checks whether a local service (Redis, Postgres, AI container, Ollama) is accepting TCP connections.
     */
    public static boolean isPortOpen(String host, int port) {
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress(host, port), 500);
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * Clears all cached prompt hashes and response payloads from Redis
     * WITHOUT dropping the RediSearch index (semantic_cache_idx).
     */
    public static void cleanupRedisCacheEntries() {
        String host = SystemConfig.getString("REDIS_HOST", "localhost");
        int port = SystemConfig.getInt("REDIS_PORT", 6379);

        try (RedisClient jedis =
                RedisClient.builder().hostAndPort(host, port).build()) {
            deleteKeysByPattern(jedis, "cache:*");
            deleteKeysByPattern(jedis, "ai:response:*");
        }
    }

    /**
     * Removes only promoted or fallback "cache:*" entries created during a test run,
     * leaving golden seed entries and their referenced "ai:response:*" payloads intact.
     */
    public static void cleanupNonSeedCacheEntries(Set<String> seedKeys) {
        Set<String> safeSeeds = (seedKeys == null) ? Collections.emptySet() : seedKeys;
        String host = SystemConfig.getString("REDIS_HOST", "localhost");
        int port = SystemConfig.getInt("REDIS_PORT", 6379);

        try (RedisClient jedis =
                RedisClient.builder().hostAndPort(host, port).build()) {
            Set<String> keys = jedis.keys("cache:*");
            if (keys != null && !keys.isEmpty()) {
                List<String> nonSeedKeys = keys.stream()
                        .filter(key -> !safeSeeds.contains(key))
                        .toList();
                if (!nonSeedKeys.isEmpty()) {
                    jedis.del(nonSeedKeys.toArray(new String[0]));
                }
            }
        }
    }

    public static void cleanupPostgresTestDocs(String titlePrefix)
        throws Exception {
        String url = SystemConfig.getString(
                "POSTGRES_URL", "jdbc:postgresql://localhost:5432/knowledge_base");
        String user = SystemConfig.getString("POSTGRES_USER", "postgres");
        String password = SystemConfig.getString("POSTGRES_PASSWORD", "password");

        try (Connection conn = DriverManager.getConnection(url, user, password);
             PreparedStatement stmt = conn.prepareStatement(
                "DELETE FROM enterprise_documents WHERE document_title LIKE ? " +
                "OR document_title LIKE ?")) {
            stmt.setString(1, titlePrefix + "%");
            // Source: prefix is used by DocumentManager.ingestJsonDocuments()
            stmt.setString(2, "Source: " + titlePrefix + "%");
            stmt.executeUpdate();
        }
    }

    /**
     * Removes only rows inserted by integration tests (prefixed with "Source: it-test:"),
     * leaving pre-ingested knowledge base documents intact.
     */
    public static void cleanupPostgresTestDocs() throws Exception {
        cleanupPostgresTestDocs(TEST_DOC_PREFIX);
    }

    /**
     * Convenience helper to reset both Redis cache entries and Postgres
     * test documents.
     */
    public static void resetTestState() throws Exception {
        cleanupRedisCacheEntries();
        cleanupPostgresTestDocs();
    }

    public static void verifyInfrastructure() {
        assumeTrue(TestUtils.isPortOpen("127.0.0.1", 6379),
            "Redis Stack (6379) is not running");
        assumeTrue(TestUtils.isPortOpen("127.0.0.1", 5432),
            "PostgreSQL pgvector (5432) is not running");
        assumeTrue(TestUtils.isPortOpen("127.0.0.1", 8002),
            "Local Embedding/Reranker API (8002) is not running");
    }

    public static void assertTagsEqual(List<String> expected,
        List<String> actual) {
        if (enforceOrderedTags) {
            assertEquals(expected, actual);
        } else {
            assertEquals(new HashSet<String>(expected),
                new HashSet<String>(actual));
        }
    }

    private static void deleteKeysByPattern(RedisClient jedis, String pattern) {
        Set<String> keys = jedis.keys(pattern);
        if (keys != null && !keys.isEmpty()) {
            jedis.del(keys.toArray(new String[0]));
        }
    }

}
