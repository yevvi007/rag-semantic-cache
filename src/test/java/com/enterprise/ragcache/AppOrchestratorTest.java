package com.enterprise.ragcache;

import com.enterprise.ragcache.CacheValidator.ScoredCandidate;
import com.enterprise.ragcache.PostgresDocStore.KnowledgeBlock;
import com.enterprise.ragcache.RedisCacheStore.SearchResultCandidate;
import com.google.gson.Gson;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class AppOrchestratorTest {

    @Mock
    private PostgresDocStore docStore;
    @Mock
    private RedisCacheStore cacheStore;
    @Mock
    private ModelRegistry modelRegistry;
    @Mock
    private CacheValidator cacheValidator;

    private AppOrchestrator orchestrator;

    @BeforeEach
    void setUp() {
        TagExtractor tagExtractor = new TagExtractor();
        SemanticPromptNormalizer normalizer = new SemanticPromptNormalizer(tagExtractor);
        PromptPreprocessor preprocessor = new PromptPreprocessor(tagExtractor, normalizer);
        orchestrator = new AppOrchestrator(
                docStore, cacheStore, modelRegistry, preprocessor, cacheValidator, new Gson()
        );
    }

    @Test
    void laneA_returnsCachedResponseWithoutCallingEmbeddingOrDb() {
        when(cacheStore.getPromptKey("what is Apollo 11")).thenReturn("cache:hash1");
        when(cacheStore.getResponseByKey("cache:hash1")).thenReturn("Apollo 11 landed in 1969.");

        String result = orchestrator.executeQueryPipeline("Please, what is Apollo 11?");

        assertEquals("Apollo 11 landed in 1969.", result);
        verify(modelRegistry, never()).generateEmbedding(anyString());
        verify(docStore, never()).queryPostgresVectorStore(any(), anyString());
    }

    @Test
    void laneB_returnsHitAndPromotesNormalizedQueryAsynchronously() {
        float[] vec = new float[]{0.1f, 0.2f};
        SearchResultCandidate candidate = new SearchResultCandidate(
                "apollo 11 moon landing", "ai:response:abc", "Cached Apollo answer",
                List.of("11", "apollo", "moon"), 0.94
        );
        ScoredCandidate scored = new ScoredCandidate(candidate, true, 0.96);

        when(cacheStore.getPromptKey("Apollo 11 Moon landing date")).thenReturn("cache:newkey");
        when(cacheStore.getResponseByKey("cache:newkey")).thenReturn(null);
        when(modelRegistry.generateEmbedding("Apollo 11 Moon landing date")).thenReturn(vec);
        when(cacheStore.findNearestMatches(eq(vec), anyList(), anyInt())).thenReturn(List.of(candidate));
        when(cacheValidator.scoreEligibleCandidates(anyList(), eq("Apollo 11 Moon landing date"), anyList()))
                .thenReturn(List.of(scored));
        when(cacheValidator.checkLaneBHit(List.of(scored))).thenReturn(candidate);
        when(cacheStore.getRemainingTTL("ai:response:abc")).thenReturn(3600L);

        String result = orchestrator.executeQueryPipeline("Apollo 11 Moon landing date?");

        assertEquals("Cached Apollo answer", result);
        // Verify async promotion runs and uses normalizedQuery
        verify(cacheStore, timeout(1000)).promotePhrasing(
                eq("Apollo 11 Moon landing date"),
                eq("ai:response:abc"),
                eq(vec),
                anyList(),
                eq(3600L)
        );
        verify(cacheValidator, never()).checkLaneCHit(anyList(), anyString());
    }

    @Test
    void cacheMiss_fallsBackToPostgresWithRawPromptAndStoresNormalizedInRedis() {
        float[] vec = new float[]{0.3f, 0.4f};
        String rawPrompt = "Hey, how fast does Saturn V fly???";
        String normalizedPrompt = "how fast does Saturn V fly";

        when(cacheStore.getPromptKey(normalizedPrompt)).thenReturn("cache:misskey");
        when(cacheStore.getResponseByKey("cache:misskey")).thenReturn(null);
        when(modelRegistry.generateEmbedding(normalizedPrompt)).thenReturn(vec);
        when(cacheStore.findNearestMatches(eq(vec), anyList(), anyInt())).thenReturn(List.of());
        when(docStore.queryPostgresVectorStore(vec, rawPrompt))
                .thenReturn(List.of(new KnowledgeBlock("Source: Saturn V", "Speed is 2.7 km/s")));
        when(modelRegistry.invokeHeavyModel(anyString())).thenReturn("""
                {
                  "isAnswerable": true,
                  "isAuthoritative": true,
                  "answer": "Saturn V reaches 2.7 km/s.",
                  "suggestedTtlSeconds": 2592000
                }
                """);

        String result = orchestrator.executeQueryPipeline(rawPrompt);

        assertEquals("Saturn V reaches 2.7 km/s.", result);
        verify(docStore).queryPostgresVectorStore(vec, rawPrompt);
        verify(cacheStore).putCache(
                eq("cache:misskey"),
                eq(normalizedPrompt),
                eq("Saturn V reaches 2.7 km/s."),
                eq(vec),
                anyList(),
                eq(2592000L)
        );
    }

    @Test
    void emptyOrBlankPrompt_returnsErrorWithoutTouchingInfrastructure() {
        assertEquals("Error: Empty prompt.", orchestrator.executeQueryPipeline(null));
        assertEquals("Error: Empty prompt.", orchestrator.executeQueryPipeline("   "));
        verifyNoInteractions(cacheStore, modelRegistry, docStore);
    }

    @Test
    void laneC_returnsHitAndHandlesPersistentTtlDuringPromotion() {
        float[] vec = new float[]{0.1f, 0.2f};
        SearchResultCandidate candidate = new SearchResultCandidate(
                "deploy AWS EC2 Ubuntu", "ai:response:ec2", "EC2 guide",
                List.of("aws", "ec2", "ubuntu"), 0.88
        );
        ScoredCandidate scored = new ScoredCandidate(candidate, false, 0.78);

        when(cacheStore.getPromptKey("deploy AWS EC2")).thenReturn("cache:laneC");
        when(cacheStore.getResponseByKey("cache:laneC")).thenReturn(null);
        when(modelRegistry.generateEmbedding("deploy AWS EC2")).thenReturn(vec);
        when(cacheStore.findNearestMatches(eq(vec), anyList(), anyInt())).thenReturn(List.of(candidate));
        when(cacheValidator.scoreEligibleCandidates(anyList(), eq("deploy AWS EC2"), anyList()))
                .thenReturn(List.of(scored));
        when(cacheValidator.checkLaneBHit(List.of(scored))).thenReturn(null);
        when(cacheValidator.checkLaneCHit(List.of(scored), "deploy AWS EC2")).thenReturn(candidate);
        when(cacheStore.getRemainingTTL("ai:response:ec2")).thenReturn(-1L);

        String result = orchestrator.executeQueryPipeline("Please deploy AWS EC2?");

        assertEquals("EC2 guide", result);
        verify(cacheStore, timeout(1000)).promotePhrasing(
                eq("deploy AWS EC2"),
                eq("ai:response:ec2"),
                eq(vec),
                anyList(),
                eq(2592000L)
        );
    }

    @Test
    void promotion_skipsWriteWhenResponseKeyAlreadyExpired() {
        float[] vec = new float[]{0.1f};
        SearchResultCandidate candidate = new SearchResultCandidate(
                "cached prompt", "ai:response:expired", "Cached answer", List.of(), 0.95
        );
        ScoredCandidate scored = new ScoredCandidate(candidate, true, 0.98);

        when(cacheStore.getPromptKey(anyString())).thenReturn("cache:k1");
        when(cacheStore.getResponseByKey("cache:k1")).thenReturn(null);
        when(modelRegistry.generateEmbedding(anyString())).thenReturn(vec);
        when(cacheStore.findNearestMatches(any(), anyList(), anyInt())).thenReturn(List.of(candidate));
        when(cacheValidator.scoreEligibleCandidates(anyList(), anyString(), anyList())).thenReturn(List.of(scored));
        when(cacheValidator.checkLaneBHit(List.of(scored))).thenReturn(candidate);
        when(cacheStore.getRemainingTTL("ai:response:expired")).thenReturn(-2L);

        assertEquals("Cached answer", orchestrator.executeQueryPipeline("new phrasing"));
        verify(cacheStore, timeout(1000)).getRemainingTTL("ai:response:expired");
        verify(cacheStore, never()).promotePhrasing(anyString(), anyString(), any(), anyList(), anyLong());
    }

    @Test
    void cacheMiss_applies600sTtlForNonAuthoritativeAndSkipsUnanswerableOrMalformedJson() {
        float[] vec = new float[]{0.5f};
        when(cacheStore.getPromptKey(anyString())).thenReturn("cache:k1", "cache:k2", "cache:k3");
        when(cacheStore.getResponseByKey(anyString())).thenReturn(null);
        when(modelRegistry.generateEmbedding(anyString())).thenReturn(vec);
        when(cacheStore.findNearestMatches(any(), anyList(), anyInt())).thenReturn(List.of());
        when(docStore.queryPostgresVectorStore(any(), anyString())).thenReturn(List.of());

        // 1. Non-authoritative -> overrides suggestedTtlSeconds to 600
        when(modelRegistry.invokeHeavyModel(anyString())).thenReturn("""
                {"isAnswerable": true, "isAuthoritative": false, "answer": "Best-effort answer", "suggestedTtlSeconds": 86400}
                """);
        assertEquals("Best-effort answer", orchestrator.executeQueryPipeline("General concept"));
        verify(cacheStore).putCache(eq("cache:k1"), anyString(), eq("Best-effort answer"), eq(vec), anyList(), eq(600L));

        // 2. Unanswerable -> ttl = 0 -> not cached
        when(modelRegistry.invokeHeavyModel(anyString())).thenReturn("""
                {"isAnswerable": false, "isAuthoritative": false, "answer": "Out of scope", "suggestedTtlSeconds": 86400}
                """);
        assertEquals("Out of scope", orchestrator.executeQueryPipeline("random gibberish"));

        // 3. Malformed JSON -> returns raw string without caching
        when(modelRegistry.invokeHeavyModel(anyString())).thenReturn("Not valid JSON payload");
        assertEquals("Not valid JSON payload", orchestrator.executeQueryPipeline("broken json test"));

        verify(cacheStore, times(1)).putCache(anyString(), anyString(), anyString(), any(), anyList(), anyLong());
    }

}

