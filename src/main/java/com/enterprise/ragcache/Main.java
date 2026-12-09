package com.enterprise.ragcache;

import com.google.gson.Gson;
import java.util.Scanner;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;


public class Main {

    private static final Logger logger = LoggerFactory.getLogger(Main.class);
    
    public static void main(String[] args) {
        logger.info("Bootstrapping Modular Hybrid RAG Architecture...");

        // Declare AutoCloseable resources outside to ensure visibility in
        // the finally block
        Gson gson = null;
        PostgresDocStore docStore = null;
        RedisCacheStore cacheStore = null;
        AppOrchestrator orchestrator = null;
        ModelRegistry modelRegistry = null;
        TagExtractor tagExtractor = null;
        SemanticPromptNormalizer promptNormalizer = null;
        PromptPreprocessor promptPreprocessor = null;
        CacheValidator cacheValidator = null;

        // PHASE 1: Bootstrapping & Lifecycle Initialization
        try {
            // Static configuration is verified implicitly on class load
            gson = new Gson();
            modelRegistry = new ModelRegistry();

            // Infrastructure components instantiate their own pools
            // internally via SystemConfig static calls
            docStore = new PostgresDocStore();
            cacheStore = new RedisCacheStore();

            boolean enforceOrderedTags = SystemConfig.getBoolean(
                "CACHE_ENFORCE_ORDERED_TAGS", true);

            tagExtractor = new TagExtractor(enforceOrderedTags);
            promptNormalizer = new SemanticPromptNormalizer(tagExtractor);
            promptPreprocessor = new PromptPreprocessor(tagExtractor,
                promptNormalizer);
            cacheValidator = new CacheValidator(modelRegistry,
                enforceOrderedTags);

            orchestrator = new AppOrchestrator(
                docStore, 
                cacheStore, 
                modelRegistry, 
                promptPreprocessor, 
                cacheValidator, 
                gson
            );

            logger.info(
                "Pipeline fully assembled. Transitioning to runtime lifecycle.");

        } catch (Exception ex) {
            System.err.println("Startup failed: " + ex.getMessage());
            logger.error("""
                Fatal initialization error: Architecture bootstrap failed.
                """, ex);
            
            // Clean up any partially initialized resources before exiting
            closeResources(docStore, cacheStore);
            System.exit(1);
        }

        // Check if the user initiated the ingest automation flag via
        // CLI arguments
        if (args.length > 0 && args[0].equalsIgnoreCase("--ingest")) {
            System.out.println("Ingest Mode Activated.");
            // Initialize the specialized standalone document lifecycle manager
            DocumentManager documentManager = new DocumentManager(docStore,
                modelRegistry, gson);
            String directoryPath = (args.length > 1 && !args[1].isBlank()) ?
                args[1].strip() : "data/sample-docs";
            try {
                documentManager.ingestJsonDocuments(directoryPath);
                System.out.println(
                    "Ingestion execution completed successfully.");
            } catch (Exception ex) {
                System.err.println("Failure during ingestion: " +
                    ex.getMessage());
                logger.error("Critical failure during manager pipeline run: ",
                    ex);
            } finally {
                closeResources(docStore, cacheStore);
            }
            return; // Terminate early; don't start console loop
        }

        // PHASE 2: Interactive Execution Loop
        try (Scanner scanner = new Scanner(System.in)) {
            System.out.println("""
                "Type your queries below (Type 'exit' to cleanly \
                terminate):""");

            while (true) {
                System.out.print("\nUser: ");
                String input = scanner.nextLine().trim();
                
                if (input.equalsIgnoreCase("exit")) {
                    System.out.println("Goodbye.");
                    logger.info("Shutting down active framework threads.");
                    break;
                }
                if (input.isEmpty()) {
                    continue;
                }

                try {
                    // Process query via deterministic fallback tiers
                    String output = orchestrator.executeQueryPipeline(input);
                    System.out.println("\nAssistant:\n" + output);
                } catch (Exception ex) {
                    logger.error("\n Internal pipeline error encountered: ", ex);
                    System.out.println("""
                        The system failed to complete your request. You can \
                        try again or check logs.""");
                }
            }
        } finally {
            // PHASE 3: Graceful Teardown & Resource Disposal
            closeResources(docStore, cacheStore);
        }
    }

    /**
     * Helper method to cleanly close infrastructure connections without spilling boilerplates.
     */
    private static void closeResources(PostgresDocStore docStore,
        RedisCacheStore cacheStore) {
        logger.info("""

            Finalizing runtime execution. Disposing active pool \
            allocations...""");
        
        if (docStore != null) {
            try {
                docStore.close();
                logger.info("  Postgres pool closed cleanly.");
            } catch (Exception ex) {
                logger.error("Error closing PostgresDocStore: ", ex);
            }
        }
        if (cacheStore != null) {
            try {
                cacheStore.close();
                logger.info("  Redis client closed cleanly.");
            } catch (Exception ex) {
                logger.error("Error closing RedisCacheStore: ", ex);
            }
        }
    }
}
