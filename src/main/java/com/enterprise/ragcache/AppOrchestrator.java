package com.enterprise.ragcache;

import com.enterprise.ragcache.RedisCacheStore.SearchResultCandidate;
import com.enterprise.ragcache.CacheValidator.ScoredCandidate;
import com.enterprise.ragcache.PromptPreprocessor.PreprocessedPrompt;
import com.enterprise.ragcache.PostgresDocStore.KnowledgeBlock;
import com.google.gson.Gson;
import java.util.List;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class AppOrchestrator {

    private final PostgresDocStore docStore;
    private final RedisCacheStore cacheStore;
    private final ModelRegistry modelRegistry;
    private final PromptPreprocessor promptPreprocessor;
    private final CacheValidator cacheValidator;
    private final Gson gson;
    private final int maxCachedResults;

    private static final int MAX_CACHED_RESULTS_DEFAULT = 3;

    private static final Logger logger =
        LoggerFactory.getLogger(AppOrchestrator.class);

    public AppOrchestrator(PostgresDocStore docStore, 
                           RedisCacheStore cacheStore, 
                           ModelRegistry modelRegistry, 
                           PromptPreprocessor promptPreprocessor,
                           CacheValidator cacheValidator, 
                           Gson gson) {
        this.docStore = docStore;
        this.cacheStore = cacheStore;
        this.modelRegistry = modelRegistry;
        this.promptPreprocessor = promptPreprocessor;
        this.cacheValidator = cacheValidator;
        this.gson = gson;
        this.maxCachedResults = SystemConfig.getInt("MAX_CACHED_RESULTS",
            MAX_CACHED_RESULTS_DEFAULT);
    }

    public String executeQueryPipeline(String prompt) {
        if (prompt == null || prompt.strip().isEmpty()) {
            return "Error: Empty prompt.";
        }

        PreprocessedPrompt pp = promptPreprocessor.process(prompt);
        logger.debug("""
            Preprocessed prompt, received:
            Normalized prompt: {}
            Normalized tags: {}""", pp.normalizedQuery(),
            pp.normalizedTags());
            
        String key = cacheStore.getPromptKey(pp.normalizedQuery());
        // Lane A: check if response already exists based on normalized prompt.
        String response = cacheStore.getResponseByKey(key);
        if (response != null) {
            logger.info("[LANE A HIT] Exact normalized prompt match.");
            return response;
        }

        float[] vectorCoordinates = modelRegistry.generateEmbedding(
            pp.normalizedQuery());

        // Read through high speed vector cache
        List<SearchResultCandidate> cacheHits =
            cacheStore.findNearestMatches(vectorCoordinates,
                pp.normalizedTags(), maxCachedResults);

        if (!cacheHits.isEmpty()) {
            List<ScoredCandidate> scoredCandidates =
                cacheValidator.scoreEligibleCandidates(cacheHits,
                pp.normalizedQuery(), pp.normalizedTags());
            SearchResultCandidate laneBHit = cacheValidator.checkLaneBHit(
                scoredCandidates);
            SearchResultCandidate laneCHit = laneBHit == null ?
                cacheValidator.checkLaneCHit(scoredCandidates,
                    pp.normalizedQuery()) : null;
            SearchResultCandidate cacheHit = laneBHit != null ?
                laneBHit : laneCHit;

            if (cacheHit != null) {
                logger.info("[LANE {} HIT] Semantic match found.",
                    laneBHit != null ? "B" : "C");
                // Expand cache index surface area for future calls.
                // Do it synchronously for the console application to keep
                // output and user prompt clean. This should be done
                // asynchronously in a production back-end application. E.g.:
                // CompletableFuture.runAsync(() -> promoteNewPhrasing(...));
                promoteNewPhrasing(pp.normalizedQuery(),
                    cacheHit.responseKey(), vectorCoordinates,
                    pp.normalizedTags());

                return cacheHit.cachedResponse();
            }
        }

        // 3. Fall back to Postgres Hybrid RAG pipeline if cache misses
        return executeRagFallbackPipeline(key, prompt,
            pp.normalizedQuery(), vectorCoordinates, pp.normalizedTags());
    }

    private String executeRagFallbackPipeline(String key, String rawPrompt,
        String normalizedPrompt, float[] vectorCoordinates,
        List<String> promptTags) {
        logger.info(
            "[CACHE MISS] Executing strict Postgres hybrid search...");
        
        List<KnowledgeBlock> blocks = docStore.queryPostgresVectorStore(
            vectorCoordinates, rawPrompt);

        // Build structural prompt using dedicated prompt isolation layer
        String structuralPrompt = PromptFabricator.buildSupplementalRagPrompt(
            rawPrompt, blocks);
        
        logger.info("Invoking primary LLM context synthesis...");
        String rawJsonResponse =
            modelRegistry.invokeHeavyModel(structuralPrompt);
        
        try {
            LlmGenerationResult result = gson.fromJson(rawJsonResponse,
                LlmGenerationResult.class);
            
            // Apply native Java hardcoded override fallback to protect
            // cache lifecycle
            long ttlToApply = result.isAnswerable() ?
                (result.isAuthoritative() ?
                    result.suggestedTtlSeconds() : 600) :
                0;
            
            logger.debug("""
                Got LLM response, isAnswerable={}, isAuthoritative={}, \
                ttlToApply={} s""", result.isAnswerable(),
                result.isAuthoritative(), ttlToApply);
            if (ttlToApply > 0) {
                cacheStore.putCache(key, normalizedPrompt, result.answer(),
                    vectorCoordinates, promptTags, ttlToApply);
            }
            
            return result.answer();
        } catch (Exception e) {
            logger.warn("""
                JSON layout schema parsing failed. Returning raw \
                payload response string.""");
            return rawJsonResponse;
        }
    }

    private void promoteNewPhrasing(String prompt, String responseKey,
        float[] vector, List<String> tags) {
        try {
            // Query the remaining lifespan of the true payload data source
            long remainingTtlSec = cacheStore.getRemainingTTL(responseKey);

            // Edge Case: If the key is already dead (-2) or persistent (-1),
            // handle safely
            if (remainingTtlSec <= 0) {
                if (remainingTtlSec == -2) {
                    logger.info(
                        "[PROMOTION SKIPPED] Target payload already expired.");
                    return;
                }
                // Fallback for persistent tokens (-1), keep a safe enterprise
                // window
                remainingTtlSec = 2592000; // 30 Days
            }

            // Save only the new index hash, tracking the exact remaining
            // time slice
            cacheStore.promotePhrasing(prompt, responseKey, vector, tags,
                remainingTtlSec);
            logger.info(
                "[PROMOTION SUCCESS] Linked new phrasing to {} for remaining {} s",
                responseKey, remainingTtlSec);
            
        } catch (Exception e) {
            logger.warn("Asynchronous promotion step failed", e);
        }
    }

    private record LlmGenerationResult(boolean isAnswerable,
        boolean isAuthoritative, String answer, long suggestedTtlSeconds) {}
}
