package com.enterprise.ragcache;

import com.enterprise.ragcache.PostgresDocStore.KnowledgeBlock;
import com.google.gson.Gson;
import org.junit.jupiter.api.*;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Data-Driven RAG Retrieval & Grounding Evaluation Suite:
 * 1. Ingests golden chunks into real PostgreSQL (pgvector + FTS hybrid search).
 * 2. Verifies Retrieval Recall@K (top-K blocks contain the target document).
 * 3. Inspects the fabricated prompt passed to the heavy LLM to ensure retrieved
 *    document chunks and exact facts are properly grounded in context.
 * 4. Verifies cache-poisoning guardrails (isAnswerable=false is NOT stored in Redis).
 *
 * Run as:
 * mvn test -Dgroups=integration -Dexcluded.groups=none -Dtest=RagRetrievalEvaluationTest
 */
@Tag("integration")
class RagRetrievalEvaluationTest {

    private static final String DATASET_PATH = "/rag_eval_dataset.json";
    private static final String NS = TestUtils.TEST_DOC_PREFIX +
        UUID.randomUUID().toString().substring(0, 6);

    private static RedisCacheStore cacheStore;
    private static PostgresDocStore docStore;
    private static CapturingModelRegistry capturingModelRegistry;
    private static PromptPreprocessor preprocessor;
    private static AppOrchestrator orchestrator;

    // --- JSON Schema Records ---
    record RagDataset(List<DocEntry> documents, List<RagCase> testCases) {}
    record DocEntry(String id, String title, String content) {}
    record MockLlmPayload(boolean isAnswerable, boolean isAuthoritative,
        String answer, long suggestedTtlSeconds) {}
    record RagCase(
            String name,
            String query,
            String expectedDocId,
            List<String> expectedPromptSnippets,
            MockLlmPayload mockLlmResponse,
            boolean expectCached
    ) {}

    @BeforeAll
    static void setUp() {
        TestUtils.verifyInfrastructure();

        cacheStore = new RedisCacheStore();
        docStore = new PostgresDocStore();
        capturingModelRegistry = new CapturingModelRegistry();

        TagExtractor tagExtractor = new TagExtractor();
        SemanticPromptNormalizer normalizer = new SemanticPromptNormalizer(tagExtractor);
        preprocessor = new PromptPreprocessor(tagExtractor, normalizer);
        CacheValidator validator = new CacheValidator(capturingModelRegistry);

        orchestrator = new AppOrchestrator(
            docStore, cacheStore, capturingModelRegistry, preprocessor,
            validator, new Gson());
    }

    @AfterAll
    static void tearDown() {
        if (cacheStore != null) {
            cacheStore.close();
        }
        if (docStore != null) {
            docStore.close();
        }
    }

    @BeforeEach
    void beforeEach() throws Exception {
        TestUtils.resetTestState();
    }

    @AfterEach
    void afterEach() throws Exception {
        TestUtils.resetTestState();
    }

    @Test
    void evaluateRagRetrievalAndPromptGrounding() throws Exception {
        RagDataset dataset = loadDataset();
        assertNotNull(dataset, "Failed to load " + DATASET_PATH);

        // 1. Ingest golden documents into PostgreSQL with "search_document: " prefix
        Map<String, String> docTitlesById = new HashMap<>();
        for (DocEntry doc : dataset.documents()) {
            String title = applyNamespace(doc.title());
            String content = applyNamespace(doc.content());
            docTitlesById.put(doc.id(), title);

            float[] docVec = capturingModelRegistry.generateEmbedding("search_document: " + content);
            docStore.insertDocumentChunk(title, content, docVec);
        }

        int retrievalHits = 0;
        int retrievalTotal = 0;
        List<String> failures = new ArrayList<>();

        // 2. Execute each RAG query and inspect both retrieved blocks and fabricated LLM prompt
        for (RagCase tc : dataset.testCases()) {
            String query = applyNamespace(tc.query());
            String normalizedQuery = preprocessor.process(query).normalizedQuery();
            String promptKey = cacheStore.getPromptKey(normalizedQuery);

            // Configure deterministic mock LLM JSON response for this test case
            capturingModelRegistry.nextMockResponseJson.set(
                new Gson().toJson(tc.mockLlmResponse()));
            capturingModelRegistry.lastCapturedPrompt.set(null);

            // Check direct Postgres hybrid retrieval Recall@K
            if (tc.expectedDocId() != null) {
                retrievalTotal++;
                String expectedTitle = docTitlesById.get(tc.expectedDocId());
                assertNotNull(expectedTitle,
                    "Unknown expectedDocId: " + tc.expectedDocId());

                float[] queryVec = capturingModelRegistry.generateEmbedding(normalizedQuery);
                List<KnowledgeBlock> retrievedBlocks =
                    docStore.queryPostgresVectorStore(queryVec, query);

                boolean foundInTopK = retrievedBlocks.stream()
                    .anyMatch(b -> b.title().contains(expectedTitle));
                if (foundInTopK) {
                    retrievalHits++;
                } else {
                    failures.add("[RETRIEVAL MISS] " + tc.name()
                            + "\n   Expected doc title: " + expectedTitle
                            + "\n   Retrieved titles:   " + retrievedBlocks.stream().map(KnowledgeBlock::title).toList());
                }
            }

            // Run full AppOrchestrator pipeline (cache miss -> Postgres RAG -> PromptFabricator -> LLM)
            String finalAnswer = orchestrator.executeQueryPipeline(query);
            String capturedPrompt = capturingModelRegistry.lastCapturedPrompt.get();

            if (capturedPrompt == null) {
                failures.add("[LLM NOT INVOKED] " + tc.name() +
                    " -> expected cache miss to reach heavy LLM");
                continue;
            }

            // Verify every expected document snippet was actually injected into
            // the LLM prompt
            for (String snippet : tc.expectedPromptSnippets()) {
                String namespacedSnippet = applyNamespace(snippet);
                if (!capturedPrompt.contains(namespacedSnippet)) {
                    failures.add("[MISSING CONTEXT IN PROMPT] " + tc.name() +
                        "\n   Missing snippet: " + namespacedSnippet);
                }
            }

            assertEquals(tc.mockLlmResponse().answer(), finalAnswer);

            // Verify cache-poisoning guardrail (answerable -> cached; unanswerable -> NOT cached)
            String cachedEntry = cacheStore.getResponseByKey(promptKey);
            if (tc.expectCached() && cachedEntry == null) {
                failures.add("[CACHE STORE FAILED] " + tc.name() + " -> authoritative answer was not saved to Redis");
            } else if (!tc.expectCached() && cachedEntry != null) {
                failures.add("[CACHE POISONED] " + tc.name() + " -> non-authoritative answer leaked into Redis!");
            }
        }

        double recallAtK = retrievalTotal == 0 ? 100.0 : (100.0 * retrievalHits / retrievalTotal);
        System.out.printf("""
                
                ================ RAG RETRIEVAL & GROUNDING SCORECARD ================
                Total RAG Cases     : %d  (Corpus Docs: %d)
                Retrieval Recall@K  : %.2f%% (%d/%d)
                Prompt Grounding    : %s
                =====================================================================
                %n""",
                dataset.testCases().size(), dataset.documents().size(),
                recallAtK, retrievalHits, retrievalTotal,
                failures.isEmpty() ? "PASS" : "FAIL (" + failures.size() + " issue(s))"
        );

        assertTrue(failures.isEmpty(),
                "RAG evaluation failed on " + failures.size() + " case(s):\n - "
                        + String.join("\n - ", failures));
    }

    private RagDataset loadDataset() {
        InputStream is = getClass().getResourceAsStream(DATASET_PATH);
        assertNotNull(is, "Missing dataset file at src/test/resources" + DATASET_PATH);
        return new Gson().fromJson(new InputStreamReader(is, StandardCharsets.UTF_8), RagDataset.class);
    }

    private static String applyNamespace(String text) {
        return text.replace("{{NS}}", NS);
    }

    static class CapturingModelRegistry extends ModelRegistry {
        final AtomicReference<String> lastCapturedPrompt = new AtomicReference<>();
        final AtomicReference<String> nextMockResponseJson = new AtomicReference<>();

        @Override
        public String invokeHeavyModel(String prompt) {
            lastCapturedPrompt.set(prompt);
            return nextMockResponseJson.get();
        }
    }
}

