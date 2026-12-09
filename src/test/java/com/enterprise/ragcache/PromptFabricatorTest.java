package com.enterprise.ragcache;

import com.enterprise.ragcache.PostgresDocStore.KnowledgeBlock;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class PromptFabricatorTest {

    @Test
    void buildSupplementalRagPrompt_includesCriticalWarningWhenBlocksEmptyOrNull() {
        String emptyPrompt = PromptFabricator.buildSupplementalRagPrompt(
            "What is Project X?", List.of());
        String nullPrompt = PromptFabricator.buildSupplementalRagPrompt(
            "What is Project X?", null);

        assertTrue(emptyPrompt.contains(
            "[CRITICAL WARNING: NO REFERENCE DOCUMENTATION CHUNKS FOUND"));
        assertTrue(emptyPrompt.contains("User Prompt: \"What is Project X?\""));
        assertTrue(nullPrompt.contains(
            "[CRITICAL WARNING: NO REFERENCE DOCUMENTATION CHUNKS FOUND"));
    }

    @Test
    void buildSupplementalRagPrompt_formatsKnowledgeBlocksAndOmitsEmptyWarning() {
        List<KnowledgeBlock> blocks = List.of(
            new KnowledgeBlock("Source: Apollo 11 Mission Log",
                "Eagle landed at Tranquility Base."),
            new KnowledgeBlock("Source: NASA Archive",
                "Date was July 20, 1969.")
        );

        String prompt = PromptFabricator.buildSupplementalRagPrompt(
            "Where did Apollo 11 land?", blocks);

        assertFalse(prompt.contains("[CRITICAL WARNING:"));
        assertTrue(prompt.contains(
            "Source Document Title: [Source: Apollo 11 Mission Log]"));
        assertTrue(prompt.contains("Text: Eagle landed at Tranquility Base."));
        assertTrue(prompt.contains("Source Document Title: [Source: NASA Archive]"));
        assertTrue(prompt.contains("User Prompt: \"Where did Apollo 11 land?\""));
    }
}

