package com.enterprise.ragcache;

import com.enterprise.ragcache.PostgresDocStore.KnowledgeBlock;
import com.enterprise.ragcache.RedisCacheStore.SearchResultCandidate;
import com.google.gson.Gson;
import org.junit.jupiter.api.*;

import java.util.List;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import static com.enterprise.ragcache.TestUtils.*;

/**
 * Integration tests verifying real RediSearch KNN + TAG filtering,
 * PostgreSQL pgvector + FTS hybrid search, and multi-lane cache hits
 * against local Docker Compose services.
 *
 * Run as:
 * mvn test -Dgroups=integration -Dexcluded.groups=none -Dtest=PipelineIntegrationTest
 */
@Tag("integration")
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class PipelineIntegrationTest {

    private static RedisCacheStore cacheStore;
    private static PostgresDocStore docStore;
    private static ModelRegistry modelRegistry;
    private static PromptPreprocessor preprocessor;
    private static CacheValidator cacheValidator;
    private static AppOrchestrator orchestrator;

    @BeforeAll
    static void setUpCluster() {
        verifyInfrastructure();

        cacheStore = new RedisCacheStore();
        docStore = new PostgresDocStore();
        modelRegistry = new ModelRegistry();

        TagExtractor tagExtractor = new TagExtractor();
        SemanticPromptNormalizer normalizer = new SemanticPromptNormalizer(tagExtractor);
        preprocessor = new PromptPreprocessor(tagExtractor, normalizer);
        cacheValidator = new CacheValidator(modelRegistry);
        orchestrator = new AppOrchestrator(
                docStore, cacheStore, modelRegistry, preprocessor, cacheValidator, new Gson()
        );
    }

    @AfterAll
    static void tearDownCluster() {
        if (cacheStore != null) {
            cacheStore.close();
        }
        if (docStore != null) {
            docStore.close();
        }
    }

    @BeforeEach
    void beforeEach() throws Exception {
        resetTestState();
    }

    @AfterEach
    void afterEach() throws Exception {
        resetTestState();
    }

    @Test
    @Order(1)
    void redisCacheStore_persistsAndRetrievesByExactNormalizedKeyAndVectorKnn() {
        String uniqueToken = "TestEntity_" + UUID.randomUUID().toString().substring(0, 8);
        String rawQuery = "Please explain how " + uniqueToken + " configures TLS 1.3?";

        PromptPreprocessor.PreprocessedPrompt processed = preprocessor.process(rawQuery);
        String promptKey = cacheStore.getPromptKey(processed.normalizedQuery());
        float[] vector = modelRegistry.generateEmbedding(processed.normalizedQuery());

        String expectedAnswer = uniqueToken + " enforces TLS 1.3 using ECDHE-RSA-AES256-GCM-SHA384.";

        cacheStore.putCache(
                promptKey,
                processed.normalizedQuery(),
                expectedAnswer,
                vector,
                processed.normalizedTags(),
                300L
        );

        // 1. Verify Lane A exact lookup
        assertEquals(expectedAnswer, cacheStore.getResponseByKey(promptKey));

        // 2. Verify RediSearch HNSW KNN + Tag filter retrieval
        List<SearchResultCandidate> matches = cacheStore.findNearestMatches(
                vector, processed.normalizedTags(), 5
        );
        assertFalse(matches.isEmpty(), "RediSearch should return the newly cached entry");
        assertEquals(expectedAnswer, matches.get(0).cachedResponse());
        assertTrue(matches.get(0).similarityScore() > 0.99);
    }

    @Test
    @Order(2)
    void postgresDocStore_insertsAndRetrievesViaHybridVectorAndFtsSearch()
        throws Exception {
        String uniqueCode = "ProjectHelios_" + UUID.randomUUID().toString().substring(0, 8);
        String title = "Architecture Spec: " + uniqueCode;
        String chunk = uniqueCode +
            " routes telemetry packets over port 9443 with zero packet loss.";

        float[] docVec = modelRegistry.generateEmbedding("search_document: " + chunk);
        docStore.insertDocumentChunk(title, chunk, docVec);

        String query = "Which port does " + uniqueCode + " use for telemetry?";
        float[] queryVec = modelRegistry.generateEmbedding(query);

        List<KnowledgeBlock> blocks = docStore.queryPostgresVectorStore(queryVec, query);
        assertFalse(blocks.isEmpty(),
            "Hybrid RRF search should retrieve the inserted chunk");
        assertTrue(blocks.stream().anyMatch(b -> b.content().contains("9443")));
    }

    @Test
    @Order(3)
    void endToEndPipeline_servesLaneAHitOnEquivalentSurfaceVariation() {
        String uniqueFeature = "QuantumVault_" + UUID.randomUUID().toString().substring(0, 8);
        String firstRaw = "What is the default retention period for " + uniqueFeature + "?";
        String firstNorm = preprocessor.process(firstRaw).normalizedQuery();
        String key = cacheStore.getPromptKey(firstNorm);

        String answer = uniqueFeature + " retains encrypted snapshots for 90 days.";
        float[] vec = modelRegistry.generateEmbedding(firstNorm);
        cacheStore.putCache(key, firstNorm, answer, vec,
            preprocessor.process(firstRaw).normalizedTags(), 300L);

        // Different filler words + punctuation -> identical normalizedQuery -> instant Lane A hit
        String variationRaw = "Hey, could you please tell me what is the default retention period for " + uniqueFeature + "!!!";
        String result = orchestrator.executeQueryPipeline(variationRaw);

        assertEquals(answer, result);
    }

    @Test
    @Order(4)
    void endToEndPipeline_servesLaneBHitOnParaphraseWithIdenticalTagsAndPromotesToLaneA()
        throws InterruptedException {
        String uniqueSystem = "NebulaRouter_" +
            UUID.randomUUID().toString().substring(0, 8);
        String seedRaw = "How do I restart " + uniqueSystem + " on port 8443?";
        String answer = "Run 'systemctl restart " + uniqueSystem +
            "' to rebind port 8443.";

        // Seed directly into Redis cache
        PromptPreprocessor.PreprocessedPrompt seedProcessed =
            preprocessor.process(seedRaw);
        assertTagsEqual(List.of(uniqueSystem.toLowerCase(), "8443"),
            seedProcessed.normalizedTags());
        float[] seedVec = modelRegistry.generateEmbedding(seedProcessed.normalizedQuery());
        cacheStore.putCache(
                cacheStore.getPromptKey(seedProcessed.normalizedQuery()),
                seedProcessed.normalizedQuery(),
                answer,
                seedVec,
                seedProcessed.normalizedTags(),
                300L
        );

        // Paraphrase with different wording, same tags: [nebularouter_..., 8443]
        String paraphraseRaw = "What are the steps to restart " +
            uniqueSystem + " on port 8443?";
        PromptPreprocessor.PreprocessedPrompt paraProcessed =
            preprocessor.process(paraphraseRaw);
        assertTagsEqual(seedProcessed.normalizedTags(),
            paraProcessed.normalizedTags());
        String promotedKey = cacheStore.getPromptKey(paraProcessed.normalizedQuery());

        // Ensure Lane A misses initially
        assertNull(cacheStore.getResponseByKey(promotedKey));

        // Execute pipeline -> should hit Lane B (vector KNN + cross-encoder reranker)
        String result = orchestrator.executeQueryPipeline(paraphraseRaw);
        assertEquals(answer, result);

        // Wait briefly for async promotion, then verify Lane A now has the promoted key
        Thread.sleep(250);
        assertEquals(answer, cacheStore.getResponseByKey(promotedKey),
                "Lane B hit should asynchronously promote the new phrasing to Lane A");
    }

    @Test
    @Order(5)
    void endToEndPipeline_evaluatesLaneCWithJaccardCushionWhenMicroJudgeConfigured()
            throws InterruptedException {
        assumeTrue(modelRegistry.hasMicroJudge(),
                "Skipping Lane C integration test because JUDGE_MODEL_NAME is not configured");

        String uniqueApp = "PostgreSQL_" +
            UUID.randomUUID().toString().substring(0, 8);
        String seedRaw = "How do I back up " + uniqueApp +
            " v16 running on AWS?";

        String answer = "Install " + uniqueApp +
            " v16 on AWS Linux using the official RPM package.";

        PromptPreprocessor.PreprocessedPrompt seedProcessed =
            preprocessor.process(seedRaw);
        assertTagsEqual(List.of(uniqueApp.toLowerCase(), "v16", "aws"),
            seedProcessed.normalizedTags());

        float[] seedVec = modelRegistry.generateEmbedding(seedProcessed.normalizedQuery());
        cacheStore.putCache(
                cacheStore.getPromptKey(seedProcessed.normalizedQuery()),
                seedProcessed.normalizedQuery(),
                answer,
                seedVec,
                seedProcessed.normalizedTags(),
                300L
        );

        // Extra tag "Cloud". Jaccard should be 3/4.
        String laneCQuery = "Steps to back up " + uniqueApp +
            " v16 running on AWS Cloud.";
        String result = orchestrator.executeQueryPipeline(laneCQuery);

        assertEquals(answer, result);

        // Verify async promotion also promotes Lane C hits to Lane A
        String promotedKey = cacheStore.getPromptKey(preprocessor.process(laneCQuery).normalizedQuery());
        Thread.sleep(250);
        assertEquals(answer, cacheStore.getResponseByKey(promotedKey));
    }

    @Test
    void fullCacheMiss_queriesPostgresAndHeavyLlm_thenPopulatesCache()
        throws Exception {
        String uniqueTitle = "Source: " + TEST_DOC_PREFIX +
            "Apollo11Telemetry";
        String docContent = """
            Project Horizon-99 uses a dual-redundant telemetry link on \
            frequency 2287.5 MHz.""";
        float[] docVector = modelRegistry.generateEmbedding(
            "search_document: " + docContent);

        // 1. Seed a unique fact in Postgres so the LLM must retrieve it from pgvector
        docStore.insertDocumentChunk(uniqueTitle, docContent, docVector);

        String query =
            "What frequency does Project Horizon-99 use for its telemetry link?";

        // 2. First call: guaranteed cache miss -> Postgres RRF -> Heavy LLM ->
        // Redis putCache
        String firstResponse = orchestrator.executeQueryPipeline(query);
        assertNotNull(firstResponse);
        assertTrue(firstResponse.contains("2287.5"),
            "Expected heavy LLM to synthesize the frequency from Postgres " +
            "context, got: " + firstResponse);

        // 3. Verify the normalized prompt was written into Redis with a positive TTL
        String normalizedQuery = preprocessor.process(query).normalizedQuery();
        String cacheKey = cacheStore.getPromptKey(normalizedQuery);
        assertNotNull(cacheStore.getResponseByKey(cacheKey),
            "Expected cache miss path to populate Redis under normalized key");
        assertTrue(cacheStore.getRemainingTTL(cacheKey) > 0,
            "Expected positive TTL on cached LLM response");

        // 4. Second call: guaranteed Lane A cache hit returning identical answer
        String secondResponse = orchestrator.executeQueryPipeline(query);
        assertEquals(firstResponse, secondResponse);
    }

}
