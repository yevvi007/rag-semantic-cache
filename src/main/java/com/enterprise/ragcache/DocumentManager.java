package com.enterprise.ragcache;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.segment.TextSegment;

import java.io.File;
import java.io.FileReader;
import java.util.List;

public class DocumentManager {

    private final PostgresDocStore docStore;
    private final ModelRegistry modelRegistry;
    private final Gson gson;
    private final DocumentSplitter splitter;

    private static final int MAX_CHUNK_SIZE = 1000;
    private static final int MAX_OVERLAP_SIZE = 200;

    /**
     * Dependencies are passed directly via the bootstrapper pipeline.
     */
    public DocumentManager(PostgresDocStore docStore,
        ModelRegistry modelRegistry, Gson gson) {
        this.docStore = docStore;
        this.modelRegistry = modelRegistry;
        this.gson = gson;
        // Identical chunk allocation strategy matching your desired semantic density
        this.splitter = DocumentSplitters.recursive(MAX_CHUNK_SIZE,
            MAX_OVERLAP_SIZE);
    }

    /**
     * Scans a target directory path and ingestion loops all valid JSON
     * documents.
     */
    public void ingestJsonDocuments(String directoryPath) {
        File docsDir = new File(directoryPath);
        File[] files = docsDir.listFiles(
            (dir, name) -> name.endsWith(".json"));

        if (files == null || files.length == 0) {
            System.out.println(
                "No raw JSON files found in location: " + directoryPath);
            return;
        }

        System.out.println("Found " + files.length +
            " source repository files. Extracting frames...");

        for (File file : files) {
            try (FileReader reader = new FileReader(file)) {
                JsonObject docJson = gson.fromJson(reader, JsonObject.class);
                String title = docJson.get("title").getAsString();
                String text = docJson.get("text").getAsString();

                System.out.println("Processing: \"" + title + "\"");

                // Execute the multi-layered paragraph and sentence protection split
                Document rawDocument = Document.from(text,
                    Metadata.from("title", title));
                List<TextSegment> segments = splitter.split(rawDocument);

                for (TextSegment segment : segments) {
                    String chunkText = segment.text();

                    // Compute text-embedding coordinates with proper doc
                    // prefix headers
                    float[] embedding =
                        modelRegistry.generateEmbedding("search_document: " +
                            chunkText);
                    
                    // Human-descriptive title formatting without artificial
                    // chunk number clutter
                    String structuredTitle = "Source: " + title;

                    // Push cleanly down to the durable PostgreSQL data layer
                    docStore.insertDocumentChunk(structuredTitle, chunkText,
                        embedding);
                }
            } catch (Exception ex) {
                System.err.println("Failed to process individual file [" +
                    file.getName() + "]: " + ex.getMessage());
                // Continue to the next file rather than crashing the whole
                // batch ingestion run
            }
        }
    }

    /**
     * Prototype hook for future cleanup routines or administrative
     * REST API endpoints.
     */
    public void deleteDocumentByTitle(String title) throws Exception {
        System.out.println("Purging document metadata matches for: \"" +
            title + "\"");
        // docStore.deleteByTitle(title);
    }
}
