package com.enterprise.ragcache;

import java.util.Collections;
import java.util.List;

/**
 * Single entry point for the semantic cache pipeline.
 * Runs TagExtractor once and feeds the raw tags into both
 * SemanticPromptNormalizer and tag formatting so embedding text and metadata
 * tags stay strictly aligned.
 */
public class PromptPreprocessor {

    private final TagExtractor tagExtractor;
    private final SemanticPromptNormalizer promptNormalizer;

    public PromptPreprocessor(TagExtractor tagExtractor,
        SemanticPromptNormalizer promptNormalizer) {
        this.tagExtractor = tagExtractor;
        this.promptNormalizer = promptNormalizer;
    }

    public PreprocessedPrompt process(String rawPrompt) {
        if (rawPrompt == null || rawPrompt.isBlank()) {
            return new PreprocessedPrompt("", Collections.emptyList());
        }

        // 1. Extract raw tags once
        List<String> rawTags = tagExtractor.extractRawTags(rawPrompt);

        // 2. Normalize prompt using those exact raw tags
        String normalizedQuery = promptNormalizer.normalize(rawPrompt, rawTags);

        // 3. Convert those exact raw tags into Redis-ready tags
        List<String> normalizedTags = tagExtractor.toNormalizedTags(rawTags);

        return new PreprocessedPrompt(normalizedQuery, normalizedTags);
    }

    /**
     * Immutable result combining the canonicalized prompt (for embedding
     * generation) and the formatted, sorted tag list (for Redis Search
     * storage and filtering).
     */
    public record PreprocessedPrompt(
        String normalizedQuery,
        List<String> normalizedTags
    ) {}

}
