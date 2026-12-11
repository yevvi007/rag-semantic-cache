package com.enterprise.ragcache;

import org.junit.jupiter.api.*;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

/**
 * End-to-end CLI smoke test invoking Main.main(...) directly against live
 * Docker Compose services to verify CLI argument routing (--ingest),
 * interactive stdin/stdout loop, RAG synthesis, caching, and clean teardown.
 *
 * Run as:
 * mvn test -Dgroups=integration -Dexcluded.groups=none -Dtest=MainCliSmokeTest
 */
@Tag("integration")
class MainCliSmokeTest {

    private InputStream originalIn;
    private PrintStream originalOut;

    @BeforeAll
    static void checkInfrastructure() {
        TestUtils.verifyInfrastructure();
    }

    @BeforeEach
    void setUp() throws Exception {
        TestUtils.resetTestState();
        originalIn = System.in;
        originalOut = System.out;
    }

    @AfterEach
    void tearDown() throws Exception {
        System.setIn(originalIn);
        System.setOut(originalOut);
        TestUtils.resetTestState();
    }

    @Test
    void mainCli_ingestsDirectoryThenAnswersQueryAndExitsCleanly(
        @TempDir Path tempDir) throws Exception {
        String ns = TestUtils.TEST_DOC_PREFIX + UUID.randomUUID().toString().substring(0, 8);
        String uniqueFact = "4291.8 MHz";

        // 1. Create a temporary JSON document matching DocumentManager's expected schema
        String jsonDoc = """
                {
                  "title": "%s Telemetry Spec",
                  "text": "The %s orbital relay operates exclusively on frequency %s."
                }
                """.formatted(ns, ns, uniqueFact);
        Files.writeString(tempDir.resolve("smoke_doc.json"), jsonDoc, StandardCharsets.UTF_8);

        // 2. Run Main in --ingest mode against the temp directory
        ByteArrayOutputStream ingestOut = new ByteArrayOutputStream();
        System.setOut(new PrintStream(ingestOut, true, StandardCharsets.UTF_8));

        Main.main(new String[]{"--ingest", tempDir.toString()});

        String ingestLogs = ingestOut.toString(StandardCharsets.UTF_8);
        assertTrue(ingestLogs.contains("Ingestion execution completed successfully."),
                "Expected successful ingestion output, got:\n" + ingestLogs);

        // 3. Run Main in interactive CLI mode: ask the question twice (Miss -> Cache Hit), then exit
        String query = "What frequency does the " + ns + " orbital relay operate on?";
        String simulatedUserInput = query + "\n" + query + "\nexit\n";

        System.setIn(new ByteArrayInputStream(simulatedUserInput.getBytes(StandardCharsets.UTF_8)));
        ByteArrayOutputStream cliOut = new ByteArrayOutputStream();
        System.setOut(new PrintStream(cliOut, true, StandardCharsets.UTF_8));

        Main.main(new String[]{});

        String cliLogs = cliOut.toString(StandardCharsets.UTF_8);

        String[] parts = cliLogs.split("\\RAssistant:\\R");
        // parts[0]: Startup banner and the first "User: " prompt
        // parts[1]: First answer + "\nUser: "
        // parts[2]: Second answer + "\nUser: Goodbye.\n"
        assertEquals(3, parts.length,
            "Expected two Assistant responses, got:\n" + cliLogs);
        assertTrue(parts[1].contains("User:"),
            "Expected 3 \"User:\" prompts, got " + cliLogs);
        assertTrue(parts[2].contains("User:"),
            "Expected 3 \"User:\" prompts, got " + cliLogs);

        // Verify the 2 responses are identical
        String firstAnswer = parts[1]
            .substring(0, parts[1].lastIndexOf("User:")).trim();
        String secondAnswer = parts[2]
            .substring(0, parts[2].lastIndexOf("User:")).trim();

        assertTrue(firstAnswer.contains("4291.8"),
            "Expected synthesized answer containing ingested fact, got:\n" + firstAnswer);
        assertEquals(firstAnswer, secondAnswer,
            "Expected second identical query to return cached response");
        assertTrue(cliLogs.contains("Goodbye."),
            "Expected clean CLI termination on 'exit', got:\n" + cliLogs);
    }
}
