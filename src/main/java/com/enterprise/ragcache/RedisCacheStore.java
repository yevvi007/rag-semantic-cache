package com.enterprise.ragcache;

import redis.clients.jedis.Pipeline;
import redis.clients.jedis.RedisClient;
import redis.clients.jedis.args.SortingOrder;
import redis.clients.jedis.search.SearchResult;
import redis.clients.jedis.util.SafeEncoder;
import redis.clients.jedis.params.SetParams;
import redis.clients.jedis.search.FTSearchParams;
import redis.clients.jedis.search.Document;
import redis.clients.jedis.search.RediSearchUtil;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.*;

public class RedisCacheStore implements AutoCloseable {
    private final RedisClient client;
    private static final String INDEX_NAME = "semantic_cache_idx";
    private static final String CACHE_PREFIX = "cache:";
    private static final String RESPONSE_PREFIX = "ai:response:";
    // Tag separator used in Redis search index, see database/redis-schema.redis
    private static final String TAG_SEPARATOR = "|";
    private static final String TAG_SEPARATOR_REGEX = "\\|";

    // For unit tests.
    RedisCacheStore(RedisClient client) {
        this.client = client;
    }

    public RedisCacheStore() {
        String host = SystemConfig.getString("REDIS_HOST", "localhost");
        int port = SystemConfig.getInt("REDIS_PORT", 6379);
        this.client = RedisClient.builder().hostAndPort(host, port).build();
    }

    public String getPromptKey(String normalizedQuery) {
        return CACHE_PREFIX + Utils.getStringHash(normalizedQuery);
    }

    /**
     * Get response, if exists, based on normalized prompt key.
     */
    public String getResponseByKey(String key) {
        String responseKey = client.hget(key, "response_key");
        if (responseKey == null) {
            return null;
        }
        return client.get(responseKey);
    }

    /**
     * Public facing API for standard Cache Miss executions.
     * Writes both raw payload text and indexing hash tags down the wire.
     */
    public void putCache(String key, String prompt, String response,
        float[] vector, List<String> tags, long ttlSeconds) {
        String responseKey = RESPONSE_PREFIX + Utils.getStringHash(response);
        putCacheInternal(key, prompt, responseKey, response, vector, tags,
            ttlSeconds);
    }

    /**
     * Public facing API for Asynchronous Promotion actions.
     * Safely updates indexing vector lookups without rewriting the underlying
     * text block.
     */
    public void promotePhrasing(String prompt, String responseKey,
        float[] vector, List<String> tags, long remainingTtlSeconds) {
        // We pass for payload since it won't be written
        putCacheInternal(getPromptKey(prompt),prompt, responseKey, null,
            vector, tags, remainingTtlSeconds);
    }

    public List<SearchResultCandidate> findNearestMatches(float[] vector,
        List<String> tags, int numMatches) {
        assert numMatches > 0;
        StringBuilder queryBuilder = new StringBuilder();

        if (tags != null && !tags.isEmpty()) {
            queryBuilder.append("@extracted_tags:{");
            for (int i = 0; i < tags.size(); i++) {
                queryBuilder.append(RediSearchUtil.escape(
                    escapeTagSeparator(tags.get(i))));
                if (i < tags.size() - 1) {
                    // we require at least one tag to be present in query
                    // results
                    queryBuilder.append(" | ");
                }
            }
            queryBuilder.append("}");
        }

        String searchTemplate = queryBuilder.toString();
        String queryStr = String.format(
            "(%s)=>[KNN $num_matches @prompt_embedding $query_vector AS vector_score]",
            searchTemplate.isEmpty() ? "*" : searchTemplate);
        FTSearchParams searchParams = FTSearchParams.searchParams()
            .addParam("num_matches", numMatches)
            .addParam("query_vector",
                floatArrayToByteArray(Utils.alignVector(vector)))
            .sortBy("vector_score", SortingOrder.ASC)
            .dialect(2)
            .limit(0, numMatches);
        SearchResult result = client.ftSearch(INDEX_NAME, queryStr,
            searchParams);
        if (result.getTotalResults() == 0)
            return Collections.emptyList();
        
        List<SearchResultCandidate> res = new ArrayList<>();

        for(Document doc: result.getDocuments()) {
            // Extracting the comma-separated tag string from the Redis Document
            // fields
            String rawTags = doc.getString("extracted_tags");
            List<String> extractedTags = new ArrayList<>();

            if (rawTags != null && !rawTags.strip().isEmpty()) {
                // Split by comma, trim whitespace, and map directly to your candidate object
                extractedTags = Arrays.stream(
                    rawTags.split(TAG_SEPARATOR_REGEX))
                    .map(String::strip)
                    .filter(tag -> !tag.isEmpty())
                    .toList();
            }

            String responseKey = doc.getString("response_key");
            // Fail fast: Enforce that all entries must adhere to the pointer
            // contract
            if (responseKey == null ||
                !responseKey.startsWith(RESPONSE_PREFIX)) {
                throw new IllegalStateException(
                    "[DATA CORRUPTION] Cache entry violates strict " +
                    "pointer contract: " + responseKey);
            }

            String cachedResponse = client.get(responseKey);
            if (cachedResponse == null) {
                // Response expired right before/during KNN search,
                // skip stale entry
                continue;
            }

            double similarityScore = 1.0 - Double.parseDouble(
                doc.getString("vector_score"));

            res.add(new SearchResultCandidate(
                doc.getString("normalized_prompt"),
                responseKey,
                cachedResponse,
                extractedTags,
                similarityScore
            ));
        }

        return res;
    }

    public long getRemainingTTL(String responseKey) {
        return client.ttl(responseKey);
    }

    /**
     * Escapes the Redis tag separator for safe storage/querying in
     * Redis Search.
     */
    private String escapeTagSeparator(String tag) {
        assert tag != null;
        return tag.replace(TAG_SEPARATOR, "__");
    }

    private List<String> escapeTagSeparator(List<String> tags) {
        return tags.stream().map(this::escapeTagSeparator).toList();
    }

    private byte[] floatArrayToByteArray(float[] input) {
        ByteBuffer buffer = ByteBuffer.allocate(input.length * 4)
            .order(ByteOrder.LITTLE_ENDIAN);
        for (float f : input)
            buffer.putFloat(f);
        return buffer.array();
    }

    private Map<byte[], byte[]> fieldsToByteMap(Map<String, Object> input) {
        Map<byte[], byte[]> byteMap = new HashMap<>();
        for (Map.Entry<String, Object> entry : input.entrySet()) {
            byte[] v = (entry.getValue() instanceof byte[]) ?
                (byte[]) entry.getValue() :
                SafeEncoder.encode(entry.getValue().toString());
            byteMap.put(SafeEncoder.encode(entry.getKey()), v);
        }
        return byteMap;
    }

    /**
     * Encapsulated Core Pipeline Workspace Worker.
     * Safely handles complex Jedis network frames without duplicating I/O
     * logic blocks.
     */
    private void putCacheInternal(String key, String prompt, String responseKey,
        String response, float[] vector, List<String> tags, long ttlSeconds) {
    
        Map<String, Object> fields = new HashMap<>();
        fields.put("normalized_prompt", prompt);
        fields.put("response_key", responseKey);
        fields.put("extracted_tags", String.join(TAG_SEPARATOR,
            escapeTagSeparator(tags)));
        fields.put("prompt_embedding", floatArrayToByteArray(
            Utils.alignVector(vector)));

        try (Pipeline pipeline = client.pipelined()) {
            // Enforce structural order prioritization rules cleanly
            if (response != null && !response.isEmpty()) {
                pipeline.set(responseKey, response,
                    SetParams.setParams().ex(ttlSeconds));
            }
            
            pipeline.hset(SafeEncoder.encode(key), fieldsToByteMap(fields));
            pipeline.expire(key, ttlSeconds);
            pipeline.sync();
        } catch (Exception ex) {
            System.err.println(
                "[REDIS INTERNAL ERROR] Pipelined operation failed: " +
                ex.getMessage());
            throw ex;
        }
    }

    @Override
    public void close() {
        if (client != null) client.close();
    }

    public record SearchResultCandidate(String normalizedPrompt,
        String responseKey, String cachedResponse,
        List<String> extractedTags, double similarityScore) {}
}
