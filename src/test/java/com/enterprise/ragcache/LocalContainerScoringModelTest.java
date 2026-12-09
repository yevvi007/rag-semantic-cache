package com.enterprise.ragcache;

import com.sun.net.httpserver.HttpServer;

import dev.langchain4j.data.segment.TextSegment;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class LocalContainerScoringModelTest {

    private HttpServer mockServer;
    private String baseUrl;

    @BeforeEach
    void setUp() throws IOException {
        mockServer = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        mockServer.start();
        baseUrl = "http://127.0.0.1:" + mockServer.getAddress().getPort();
    }

    @AfterEach
    void tearDown() {
        if (mockServer != null) {
            mockServer.stop(0);
        }
    }

    @Test
    void scoreAll_parsesScoresOnHttp200() {
        mockServer.createContext("/rerank", exchange -> {
            String body = new String(exchange.getRequestBody().readAllBytes(), StandardCharsets.UTF_8);
            assertTrue(body.contains("\"query\":\"deploy AWS\""));

            byte[] responseBytes =
                "{\"data\":[{\"relevance_score\":0.94}, {\"relevance_score\":0.21}]}"
                .getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, responseBytes.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(responseBytes);
            }
        });

        LocalContainerScoringModel model = new LocalContainerScoringModel(
            baseUrl);
        List<Double> scores = model.scoreAll(List.of(
            TextSegment.from("candidate 1"), TextSegment.from("candidate 2")),
            "deploy AWS").content();

        assertEquals(List.of(0.94, 0.21), scores);
    }

    @Test
    void scoreAll_throwsRuntimeExceptionOnNon200Status() {
        mockServer.createContext("/rerank", exchange -> {
            byte[] err = "{\"detail\":\"Model unavailable\"}".getBytes(StandardCharsets.UTF_8);
            exchange.sendResponseHeaders(503, err.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(err);
            }
        });

        LocalContainerScoringModel model = new LocalContainerScoringModel(
            baseUrl);

        RuntimeException ex = assertThrows(RuntimeException.class,
            () -> model.scoreAll(List.of(TextSegment.from("candidate")),
            "query"));
        assertTrue(ex.getMessage().contains("503"));
    }

    @Test
    void scoreAll_throwsRuntimeExceptionOnMissingResult() {
        mockServer.createContext("/rerank", exchange -> {
            byte[] responseBytes = "null".getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, responseBytes.length);
            try (OutputStream os = exchange.getResponseBody()) {
                os.write(responseBytes);
            }
        });

        LocalContainerScoringModel model = new LocalContainerScoringModel(
            baseUrl);
        RuntimeException ex = assertThrows(RuntimeException.class,
            () -> model.scoreAll(List.of(TextSegment.from("candidate")),
            "query"));
        assertTrue(ex.getMessage().toLowerCase().contains("missing"));
    }
}
