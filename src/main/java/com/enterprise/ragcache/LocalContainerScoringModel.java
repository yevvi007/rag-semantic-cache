package com.enterprise.ragcache;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.model.scoring.ScoringModel;
import java.util.List;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

import com.google.gson.Gson;
import com.google.gson.JsonParseException;

/**
 * Class that fulfills LangChain4j's ScoringModel contract 
 * by executing a raw HTTP call to the /v1/rerank endpoint.
 */
public class LocalContainerScoringModel implements ScoringModel {

    private final String url;
    private final HttpClient httpClient = HttpClient.newHttpClient();
    private final Gson gson = new Gson();

    public LocalContainerScoringModel(String baseUrl) {
        this.url = baseUrl.replaceAll("/+$", "") + "/rerank";
    }

    @Override
    public Response<List<Double>> scoreAll(List<TextSegment> segments,
        String query) {
        List<String> candidates = segments.stream().map(TextSegment::text)
            .toList();

        RerankRequest requestBody = new RerankRequest(query, candidates);
        String jsonPayload = gson.toJson(requestBody);

        try {
            HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(url))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(jsonPayload))
                .build();

            HttpResponse<String> response = httpClient.send(request,
                HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IOException(
                    "Container responded with HTTP status code " +
                    response.statusCode());
            }

            RerankResponse responseData = gson.fromJson(response.body(),
                RerankResponse.class);

            if (responseData == null || responseData.data == null) {
                throw new JsonParseException(
                    "Missing result in container response");
            }
            List<Double> scores = responseData.data.stream()
                .map(scoreObj -> scoreObj.relevance_score).toList();

            return Response.from(scores);
        } catch (Exception ex) {
            throw new RuntimeException(
                "Failed to fetch scores from container: " + ex.getMessage(),
                ex);
        }
    }

    private static class RerankRequest {
        @SuppressWarnings("unused")
        final String query;
        @SuppressWarnings("unused")
        final List<String> documents;
        @SuppressWarnings("unused")
        final String model;

        RerankRequest(String query, List<String> documents) {
            this.query = query;
            this.documents = documents;
            this.model = "local-cross-encoder";
        }
    }

    // The below classes only include the fields we are interested in.
    private static class RerankResponse {
        List<ScoreResult> data;
    }

    private static class ScoreResult {
        Double relevance_score;
    }
}
