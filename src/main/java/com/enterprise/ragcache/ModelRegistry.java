package com.enterprise.ragcache;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.model.openai.OpenAiEmbeddingModel;
import dev.langchain4j.model.chat.request.ResponseFormat;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.scoring.ScoringModel;
import java.time.Duration;
import java.util.List;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class ModelRegistry {

    private static final String DEFAULT_HEAVY_ENDPOINT =
        "https://groq.com";
    private static final String DEFAULT_JUDGE_ENDPOINT =
        DEFAULT_HEAVY_ENDPOINT;
    private static final String DEFAULT_EMBEDDING_ENDPOINT =
        "http://localhost:8002/v1/embeddings";
    private static final String DEFAULT_SCORING_ENDPOINT =
        "http://localhost:8002/v1/";

    private static final Logger logger =
        LoggerFactory.getLogger(ModelRegistry.class);

    private final ChatModel heavyModel;
    private final ChatModel microJudge;
    private final EmbeddingModel embeddingModel;
    private final ScoringModel scoringModel;

    public ModelRegistry() {
        logger.info(
            "Initializing fully unified OpenAI-Spec Model Registry...");
        
        // --- 1. Heavy Production RAG Configuration
        // (e.g., Groq / Cloud OpenAI) ---
        String heavyName = SystemConfig.getRequiredString("HEAVY_MODEL_NAME");
        String heavyApiKey = SystemConfig.getString("HEAVY_MODEL_API_KEY", "none");
        String heavyEndpoint = SystemConfig.getString("HEAVY_MODEL_ENDPOINT",
            DEFAULT_HEAVY_ENDPOINT);

        this.heavyModel = createUnifiedModel(heavyName, heavyApiKey,
            heavyEndpoint, 0.2, true);

        // --- 2. MicroLLM Judge Cache Validator Configuration, optional
        String judgeName = SystemConfig.getString("JUDGE_MODEL_NAME", null);
        if (judgeName != null) {
            String judgeApiKey = SystemConfig.getString(
                "JUDGE_MODEL_API_KEY", "none");
            String judgeEndpoint = SystemConfig.getString(
                "JUDGE_MODEL_ENDPOINT", DEFAULT_JUDGE_ENDPOINT);

            // temperature = 0 (zero variation for evaluation logic)
            this.microJudge = createUnifiedModel(judgeName, judgeApiKey,
                judgeEndpoint, 0.0, false);
        } else {
            microJudge = null;
        }

        // --- 3. Unified Embedding Model Configuration ---
        String embeddingModelName = SystemConfig.getString(
            "EMBEDDING_MODEL_NAME", "all-minilm");
        String embeddingApiKey = SystemConfig.getString(
            "EMBEDDING_MODEL_API_KEY", "none");
        String embeddingEndpoint = SystemConfig.getString(
            "EMBEDDING_MODEL_ENDPOINT", DEFAULT_EMBEDDING_ENDPOINT);

        this.embeddingModel = OpenAiEmbeddingModel.builder()
            .baseUrl(embeddingEndpoint)
            .apiKey(embeddingApiKey)
            .modelName(embeddingModelName)
            .timeout(Duration.ofSeconds(300))
            .build();

        // Local scoring endpoint
        String scoringEndpoint = SystemConfig.getString(
            "RERANKER_MODEL_ENDPOINT", DEFAULT_SCORING_ENDPOINT);
        this.scoringModel = new LocalContainerScoringModel(scoringEndpoint);
    }

    private ChatModel createUnifiedModel(String modelName, String apiKey,
        String endpoint, double temperature, boolean forceJsonFormat) {
        OpenAiChatModel.OpenAiChatModelBuilder builder =
            OpenAiChatModel.builder()
                .modelName(modelName)
                .apiKey(apiKey)
                .baseUrl(endpoint)
                .temperature(temperature)
                .timeout(Duration.ofSeconds(30));

        if (forceJsonFormat) {
            // Native OpenAI schema forcing—supported by Groq and Ollama alike
            builder.responseFormat(ResponseFormat.JSON);
        }

        return builder.build();
    }

    public String invokeHeavyModel(String prompt) {
        // LangChain4j 1.19+ .chat() interface unified standard
        return this.heavyModel.chat(prompt);
    }

    public boolean hasMicroJudge() {
        return microJudge != null;
    }

    public String invokeMicroJudge(String prompt) {
        assert microJudge != null;
        return this.microJudge.chat(prompt);
    }

    /**
     * Unified vector generation layer using LangChain4j 1.19+ specification
     */
    public float[] generateEmbedding(String text) {
        return this.embeddingModel.embed(text).content().vector();
    }

    public List<Double> rerank(String query, List<String> candidates) {
        return scoringModel.scoreAll(candidates.stream()
            .map(elem -> TextSegment.from(elem)).toList(), query).content();
    }

}
