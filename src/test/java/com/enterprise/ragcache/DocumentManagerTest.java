package com.enterprise.ragcache;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import com.google.gson.Gson;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class DocumentManagerTest {

    @Mock
    private PostgresDocStore docStore;

    @Mock
    private ModelRegistry modelRegistry;

    private DocumentManager documentManager;

    @TempDir
    Path tempDir;

    @BeforeEach
    void setUp() {
        documentManager = new DocumentManager(docStore, modelRegistry,
            new Gson());
    }

    @Test
    void ingestFromDirectory_chunksTextAndPrependsSearchDocumentPrefix()
        throws Exception {
        // Build text > 800 chars across multiple sentences to trigger overlapping chunks
        String sentence = "Apollo 11 launched from Kennedy Space Center on July 16, 1969. ";
        String longBody = sentence.repeat(18); // ~1,134 chars -> 2 chunks

        String json = """
            {
                "title": "Apollo Mission",
                "text": "%s"
            }
            """.formatted(longBody);

        Files.writeString(tempDir.resolve("apollo.json"), json);

        float[] dummyVec = new float[]{0.1f, 0.2f};
        when(modelRegistry.generateEmbedding(startsWith("search_document: "))).thenReturn(dummyVec);

        documentManager.ingestJsonDocuments(tempDir.toString());

        verify(modelRegistry, atLeast(2)).generateEmbedding(
            startsWith("search_document: "));
        verify(docStore, atLeast(2)).insertDocumentChunk(
                eq("Source: Apollo Mission"),
                argThat(chunk -> chunk.contains("Apollo 11 launched")),
                eq(dummyVec)
        );
    }

    @Test
    void ingestFromDirectory_skipsMalformedJsonWithoutAbortingBatch()
        throws Exception {
        Files.writeString(tempDir.resolve("01_broken.json"), "{ invalid json ");
        Files.writeString(tempDir.resolve("02_valid.json"), """
                {
                  "title": "Valid Doc",
                  "text": "Short clean content."
                }
                """);

        float[] dummyVec = new float[]{0.5f};
        when(modelRegistry.generateEmbedding("search_document: Short clean content.")).thenReturn(dummyVec);

        assertDoesNotThrow(
            () -> documentManager.ingestJsonDocuments(tempDir.toString()));

        verify(docStore, times(1)).insertDocumentChunk("Source: Valid Doc",
            "Short clean content.", dummyVec);
    }
}
