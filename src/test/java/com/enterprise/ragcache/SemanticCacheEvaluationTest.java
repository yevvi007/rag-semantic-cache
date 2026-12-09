package com.enterprise.ragcache;

import com.google.gson.Gson;
import org.junit.jupiter.api.*;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Data-Driven Semantic Cache Evaluation Suite.
 * Loads golden seed entries and hit/miss test cases from
 * src/test/resources/cache_eval_dataset.json, executes each case as an isolated
 * parameterized JUnit test across Lane A, Lane B, Lane C, and Cache Miss paths,
 * verifies Lane A promotion, cleans up non-seed entries after each case,
 * and prints a Precision/Recall/F1 scorecard in @AfterAll.
 *
 * Run as:
 * mvn test -Dgroups=integration -Dexcluded.groups=none -Dtest=SemanticCacheEvaluationTest
 */
@Tag("integration")
class SemanticCacheEvaluationTest {

    private static final String DATASET_PATH = "/cache_eval_dataset.json";
    private static final String NS = "Eval_" + UUID.randomUUID().toString().substring(0, 6);

    private static RedisCacheStore cacheStore;
    private static CountingDocStore countingDocStore;
    private static CountingModelRegistry countingModelRegistry;
    private static PromptPreprocessor preprocessor;
    private static AppOrchestrator orchestrator;

    private static EvalDataset dataset;
    private static final Set<String> seedRedisKeys = new HashSet<>();
    private static final Map<String, String> expectedAnswersById = new HashMap<>();

    private static final AtomicInteger tp = new AtomicInteger(0);
    private static final AtomicInteger tn = new AtomicInteger(0);
    private static final AtomicInteger fp = new AtomicInteger(0);
    private static final AtomicInteger fn = new AtomicInteger(0);
    private static final AtomicInteger laneAHits = new AtomicInteger(0);
    private static final AtomicInteger laneBHits = new AtomicInteger(0);
    private static final AtomicInteger laneCHits = new AtomicInteger(0);
    private static final AtomicInteger skippedLaneC = new AtomicInteger(0);

    enum CacheLane {
        LANE_A,
        LANE_B,
        LANE_C,
        MISS
    }

    record EvalDataset(List<SeedEntry> seeds, List<EvalCase> testCases) {}
    record SeedEntry(String id, String prompt, String answer) {}
    record EvalCase(
            String name,
            String category,
            String query,
            CacheLane expectedLane,
            String expectedSeedId,
            boolean verifyPromotion
    ) {
        @Override
        public String toString() {
            return name;
        }
    }

    @BeforeAll
    static void setUp() {
        TestUtils.verifyInfrastructure();
        TestUtils.cleanupRedisCacheEntries();

        boolean enforceOrderedTags =
            SystemConfig.getBoolean("CACHE_ENFORCE_ORDERED_TAGS", true);

        cacheStore = new RedisCacheStore();
        countingDocStore = new CountingDocStore();
        countingModelRegistry = new CountingModelRegistry();

        TagExtractor tagExtractor = new TagExtractor(enforceOrderedTags);
        SemanticPromptNormalizer normalizer = new SemanticPromptNormalizer(tagExtractor);
        preprocessor = new PromptPreprocessor(tagExtractor, normalizer);
        CacheValidator validator = new CacheValidator(countingModelRegistry,
            enforceOrderedTags);

        orchestrator = new AppOrchestrator(
            countingDocStore, cacheStore, countingModelRegistry, preprocessor, validator, new Gson()
        );

        dataset = loadDataset();
        assertNotNull(dataset, "Failed to load " + DATASET_PATH);
        assertFalse(dataset.seeds().isEmpty(), "Dataset must contain at least one seed entry");
        assertFalse(dataset.testCases().isEmpty(), "Dataset must contain at least one test case");

        for (SeedEntry seed : dataset.seeds()) {
            String prompt = applyNamespace(seed.prompt());
            String answer = applyNamespace(seed.answer());
            expectedAnswersById.put(seed.id(), answer);

            PromptPreprocessor.PreprocessedPrompt p = preprocessor.process(prompt);
            String key = cacheStore.getPromptKey(p.normalizedQuery());
            seedRedisKeys.add(key);

            float[] vec = countingModelRegistry.generateEmbedding(p.normalizedQuery());
            cacheStore.putCache(key, p.normalizedQuery(), answer, vec,
                p.normalizedTags(), 600L);
        }
    }

    static Stream<EvalCase> provideEvalCases() {
        return dataset.testCases().stream();
    }

    @AfterEach
    void afterEach() {
        TestUtils.cleanupNonSeedCacheEntries(seedRedisKeys);
    }

    @AfterAll
    static void tearDown() {
        double precision = (tp.get() + fp.get()) == 0
                ? 1.0
                : (double) tp.get() / (tp.get() + fp.get());
        double recall = (tp.get() + fn.get()) == 0
                ? 1.0
                : (double) tp.get() / (tp.get() + fn.get());
        double f1 = (precision + recall) == 0
                ? 0.0
                : 2 * (precision * recall) / (precision + recall);

        int totalCases = dataset != null ? dataset.testCases().size() : 0;
        int totalSeeds = dataset != null ? dataset.seeds().size() : 0;

        System.out.printf("""
                
                ================ SEMANTIC CACHE EVALUATION SCORECARD ================
                Total Cases : %d  (Seeds: %d | Skipped Lane C: %d)
                True Positives (TP) : %d  (Lane A: %d | Lane B: %d | Lane C: %d)
                True Negatives (TN) : %d
                False Positives (FP): %d  <-- False Hits (Target: 0)
                False Negatives (FN): %d  <-- False Misses
                ---------------------------------------------------------------------
                Precision : %.2f%%
                Recall    : %.2f%%
                F1 Score  : %.2f%%
                =====================================================================
                %n""",
                totalCases, totalSeeds, skippedLaneC.get(),
                tp.get(), laneAHits.get(), laneBHits.get(), laneCHits.get(),
                tn.get(), fp.get(), fn.get(),
                precision * 100, recall * 100, f1 * 100
        );

        TestUtils.cleanupRedisCacheEntries();

        if (cacheStore != null) {
            cacheStore.close();
        }
        if (countingDocStore != null) {
            countingDocStore.close();
        }
    }
    @ParameterizedTest(name = "[{index}] {0}")
    @MethodSource("provideEvalCases")
    void evaluateCase(EvalCase tc) throws Exception {
        assertNotNull(tc.expectedLane(), "Missing expectedLane in case: " + tc.name());

        if (tc.expectedLane() == CacheLane.LANE_C && !countingModelRegistry.hasMicroJudge()) {
            skippedLaneC.incrementAndGet();
            System.out.println("[SKIPPED LANE_C] " + tc.name() + " (JUDGE_MODEL_NAME not configured)");
            Assumptions.abort("JUDGE_MODEL_NAME not configured");
        }

        countingDocStore.reset();
        countingModelRegistry.reset();

        String query = applyNamespace(tc.query());
        String actualResponse = orchestrator.executeQueryPipeline(query);

        CacheLane actualLane = detectActualLane();
        boolean expectedHit = (tc.expectedLane() != CacheLane.MISS);
        boolean actualHit = (actualLane != CacheLane.MISS);

        if (expectedHit) {
            String expectedAnswer = expectedAnswersById.get(tc.expectedSeedId());
            assertNotNull(expectedAnswer,
                    "Unknown expectedSeedId '" + tc.expectedSeedId() + "' in case: " + tc.name());

            if (actualHit && expectedAnswer.equals(actualResponse)) {
                tp.incrementAndGet();
                switch (actualLane) {
                    case LANE_A -> laneAHits.incrementAndGet();
                    case LANE_B -> laneBHits.incrementAndGet();
                    case LANE_C -> laneCHits.incrementAndGet();
                    default -> {}
                }

                assertEquals(tc.expectedLane(), actualLane,
                        String.format("[LANE MISMATCH] %s (category=%s) -> expected %s, but hit %s",
                                tc.name(), tc.category(), tc.expectedLane(), actualLane));

                if (tc.verifyPromotion() && actualLane != CacheLane.LANE_A) {
                    Thread.sleep(250);
                    countingDocStore.reset();
                    countingModelRegistry.reset();

                    String repeatResponse = orchestrator.executeQueryPipeline(query);
                    CacheLane repeatLane = detectActualLane();
                    assertTrue(expectedAnswer.equals(repeatResponse) && repeatLane == CacheLane.LANE_A,
                            String.format("[PROMOTION FAILED] %s -> repeat query hit %s instead of LANE_A",
                                    tc.name(), repeatLane));
                }
            } else if (actualHit) {
                fp.incrementAndGet();
                fail("[WRONG CACHE ENTRY] " + tc.name() + " (lane=" + actualLane + ")"
                        + "\n   Expected: " + expectedAnswer
                        + "\n   Actual:   " + actualResponse);
            } else {
                fn.incrementAndGet();
                fail("[FALSE MISS] " + tc.name()
                        + " (category=" + tc.category() + ", expected=" + tc.expectedLane() + ")");
            }
        } else {
            if (!actualHit) {
                tn.incrementAndGet();
            } else {
                fp.incrementAndGet();
                fail("[FALSE HIT] " + tc.name()
                        + " (category=" + tc.category() + ", actualLane=" + actualLane + ")"
                        + "\n   Query:         " + query
                        + "\n   Leaked Answer: " + actualResponse);
            }
        }
    }

    private CacheLane detectActualLane() {
        if (countingDocStore.dbSearchCalls.get() > 0 ||
            countingModelRegistry.heavyLlmCalls.get() > 0) {
            return CacheLane.MISS;
        }
        if (countingModelRegistry.microJudgeCalls.get() > 0) {
            return CacheLane.LANE_C;
        }
        if (countingModelRegistry.rerankCalls.get() > 0) {
            return CacheLane.LANE_B;
        } else {
            return CacheLane.LANE_A;
        }
    }

    private static EvalDataset loadDataset() {
        InputStream is = SemanticCacheEvaluationTest.class.getResourceAsStream(DATASET_PATH);
        assertNotNull(is,
            "Missing dataset file at src/test/resources" + DATASET_PATH);
        return new Gson().fromJson(
            new InputStreamReader(is, StandardCharsets.UTF_8),
            EvalDataset.class);
    }

    private static String applyNamespace(String text) {
        return text.replace("{{NS}}", NS);
    }

    static class CountingDocStore extends PostgresDocStore {
        final AtomicInteger dbSearchCalls = new AtomicInteger(0);

        @Override
        public List<KnowledgeBlock> queryPostgresVectorStore(
            float[] queryVector, String rawQuery) {
            dbSearchCalls.incrementAndGet();
            return List.of(new KnowledgeBlock("Synthetic Fallback Doc",
                "Freshly retrieved fallback context."));
        }

        void reset() {
            dbSearchCalls.set(0);
        }
    }

    static class CountingModelRegistry extends ModelRegistry {
        final AtomicInteger embeddingCalls = new AtomicInteger(0);
        final AtomicInteger rerankCalls = new AtomicInteger(0);
        final AtomicInteger microJudgeCalls = new AtomicInteger(0);
        final AtomicInteger heavyLlmCalls = new AtomicInteger(0);

        @Override
        public float[] generateEmbedding(String text) {
            embeddingCalls.incrementAndGet();
            return super.generateEmbedding(text);
        }

        @Override
        public List<Double> rerank(String query, List<String> candidates) {
            rerankCalls.incrementAndGet();
            return super.rerank(query, candidates);
        }

        @Override
        public String invokeMicroJudge(String prompt) {
            microJudgeCalls.incrementAndGet();
            return super.invokeMicroJudge(prompt);
        }

        @Override
        public String invokeHeavyModel(String prompt) {
            heavyLlmCalls.incrementAndGet();
            return """
            {
            "isAnswerable": true,
            "isAuthoritative": true,
            "answer": "Freshly generated fallback response.",
            "suggestedTtlSeconds": 3600
            }
            """;
        }

        void reset() {
            embeddingCalls.set(0);
            rerankCalls.set(0);
            microJudgeCalls.set(0);
            heavyLlmCalls.set(0);
        }
    }
}
