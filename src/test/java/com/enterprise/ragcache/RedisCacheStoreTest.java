package com.enterprise.ragcache;

import com.enterprise.ragcache.RedisCacheStore.SearchResultCandidate;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import redis.clients.jedis.RedisClient;
import redis.clients.jedis.search.Document;
import redis.clients.jedis.search.FTSearchParams;
import redis.clients.jedis.search.SearchResult;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class RedisCacheStoreTest {

    @Mock
    private RedisClient redisClient;

    private RedisCacheStore cacheStore;

    @BeforeEach
    void setUp() {
        cacheStore = new RedisCacheStore(redisClient);
    }

    @Test
    void findNearestMatches_skipsCandidateWhenResponseKeyExpiredInRedis() {
        Document staleDoc = new Document("cache:1", Map.of(
                "normalized_prompt", "expired prompt",
                "response_key", "ai:response:dead",
                "extracted_tags", "aws|ec2",
                "vector_score", "0.05"
        ), 1.0);
        Document liveDoc = new Document("cache:2", Map.of(
                "normalized_prompt", "live prompt",
                "response_key", "ai:response:live",
                "extracted_tags", "aws|ec2",
                "vector_score", "0.08"
        ), 1.0);

        SearchResult searchResult = mock(SearchResult.class);
        when(searchResult.getTotalResults()).thenReturn(2L);
        when(searchResult.getDocuments()).thenReturn(List.of(staleDoc, liveDoc));

        when(redisClient.ftSearch(eq("semantic_cache_idx"), anyString(), any(FTSearchParams.class)))
                .thenReturn(searchResult);
        when(redisClient.get("ai:response:dead")).thenReturn(null);
        when(redisClient.get("ai:response:live")).thenReturn("Live cached answer");

        List<SearchResultCandidate> results = cacheStore.findNearestMatches(
                new float[]{0.1f, 0.2f}, List.of("aws", "ec2"), 3);

        assertEquals(1, results.size());
        assertEquals("ai:response:live", results.get(0).responseKey());
        assertEquals("Live cached answer", results.get(0).cachedResponse());
        assertEquals(0.92, results.get(0).similarityScore(), 1e-6);
    }

    @Test
    void findNearestMatches_escapesPipeSeparatorInTagsAndUsesWildcardWhenTagless() {
        SearchResult emptyResult = mock(SearchResult.class);
        when(emptyResult.getTotalResults()).thenReturn(0L);
        when(redisClient.ftSearch(eq("semantic_cache_idx"), anyString(), any(FTSearchParams.class)))
                .thenReturn(emptyResult);

        // 1. Tag containing '|' separator is escaped to '__'
        cacheStore.findNearestMatches(new float[]{0.1f}, List.of("foo|bar", "aws"), 3);
        // 2. Empty tags produces wildcard (*) KNN query
        cacheStore.findNearestMatches(new float[]{0.1f}, List.of(), 3);

        ArgumentCaptor<String> queryCaptor = ArgumentCaptor.forClass(String.class);
        verify(redisClient, times(2)).ftSearch(eq("semantic_cache_idx"), queryCaptor.capture(), any());

        List<String> queries = queryCaptor.getAllValues();
        assertTrue(queries.get(0).startsWith("(@extracted_tags:{foo__bar | aws})=>[KNN"));
        assertTrue(queries.get(1).startsWith("(*)=>[KNN"));
    }

    @Test
    void findNearestMatches_throwsOnCorruptedOrMissingResponseKey() {
        Document badDoc = new Document("cache:bad", Map.of(
                "normalized_prompt", "corrupted entry",
                "response_key", "invalid_prefix:123",
                "extracted_tags", "",
                "vector_score", "0.02"
        ), 1.0);

        SearchResult searchResult = mock(SearchResult.class);
        when(searchResult.getTotalResults()).thenReturn(1L);
        when(searchResult.getDocuments()).thenReturn(List.of(badDoc));
        when(redisClient.ftSearch(anyString(), anyString(), any())).thenReturn(searchResult);

        assertThrows(IllegalStateException.class, () ->
                cacheStore.findNearestMatches(new float[]{0.1f}, List.of(), 3));
    }
}

