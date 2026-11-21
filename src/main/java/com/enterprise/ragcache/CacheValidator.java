package com.enterprise.ragcache;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.enterprise.ragcache.RedisCacheStore.SearchResultCandidate;

public class CacheValidator {
    
    private static final double SIMILARITY_THRESHOLD_DEFAULT = 0.75;
    private static final double CACHE_RERANKER_THRESHOLD_DEFAULT = 0.90;
    private static final double MG_RERANKER_THRESHOLD_DEFAULT = 0.65;
    private static final double JACCARD_CUSHION_LIMIT = 0.75;
    
    private static final Logger logger =
        LoggerFactory.getLogger(CacheValidator.class);

    private final ModelRegistry modelRegistry;
    private final double similarityThreshold;
    private final double cacheRerankerThreshold;
    private final double microJudgeRerankerThreshold;

    public CacheValidator(ModelRegistry modelRegistry) {
        this.modelRegistry = modelRegistry;
        similarityThreshold = SystemConfig.getDouble(
            "CACHE_SIMILARITY_THRESHOLD", SIMILARITY_THRESHOLD_DEFAULT);
        cacheRerankerThreshold = SystemConfig.getDouble(
            "CACHE_RERANKER_THRESHOLD", CACHE_RERANKER_THRESHOLD_DEFAULT);
        microJudgeRerankerThreshold = SystemConfig.getDouble(
            "MICRO_JUDGE_RERANKER_THRESHOLD", MG_RERANKER_THRESHOLD_DEFAULT);
    }

    /**
     * Filters candidates by vector similarity and tag/Jaccard rules, then
     * executes a single batched cross-encoder rerank call over the eligible
     * subset.
     */
    public List<ScoredCandidate> scoreEligibleCandidates(
        List<SearchResultCandidate> cachedResults, String normalizedPrompt,
        List<String> promptTags) {

        List<SearchResultCandidate> eligible = new ArrayList<>();
        List<Boolean> exactFlags = new ArrayList<>();
        boolean hasMicroJudge = modelRegistry.hasMicroJudge();

        for (SearchResultCandidate candidate : cachedResults) {
            logger.debug("Candidate \"{}\" vector similarity: {}",
                candidate.normalizedPrompt(), candidate.similarityScore());

            // Results from Redis KNN are sorted descending by similarity score
            if (candidate.similarityScore() < similarityThreshold) {
                break;
            }

            boolean exactTags = allTagsMatch(promptTags,
                candidate.extractedTags());
            // Skip Jaccard computation if exactTags already matched or
            // Lane C is disabled
            boolean jaccardMatch = exactTags || (hasMicroJudge &&
                passesJaccardCushion(promptTags, candidate.extractedTags()));

            logger.debug("Candidate \"{}\": exactTags={}, jaccardMatch={}",
                candidate.normalizedPrompt(), exactTags, jaccardMatch);

            if (jaccardMatch) {
                eligible.add(candidate);
                exactFlags.add(exactTags);
            }
        }

        if (eligible.isEmpty()) {
            return List.of();
        }

        List<Double> scores = modelRegistry.rerank(normalizedPrompt,
            eligible.stream().map(SearchResultCandidate::normalizedPrompt)
            .toList());

        List<ScoredCandidate> scoredCandidates =
            new ArrayList<>(eligible.size());
        for (int i = 0; i < eligible.size(); i++) {
            double score = scores.get(i);
            logger.debug("Candidate \"{}\" rerank score: {}",
                eligible.get(i).normalizedPrompt(), score);

            scoredCandidates.add(new ScoredCandidate(
                eligible.get(i),
                exactFlags.get(i),
                score
            ));
        }

        return scoredCandidates;
    }

    /**
     * Lane B Verification: choose candidates above specified similarity
     * threshold, reranker score threshold and having matching tag set.
     * Return the candidate with highest score if such candidates exist,
     * otherwise return null.
     */
    public SearchResultCandidate checkLaneBHit(
        List<ScoredCandidate> scoredCandidates) {        
        // Find index of max score for eligible candidates.
        int maxIdx = -1;
        double maxScore = 0;

        for (int i = 0; i < scoredCandidates.size(); i++) {
            ScoredCandidate scoredCandidate = scoredCandidates.get(i);
            if (!scoredCandidate.exactTagsMatch() ||
                scoredCandidate.rerankScore() < cacheRerankerThreshold) {
                continue;
            }
            if (scoredCandidate.rerankScore() > maxScore) {
                maxIdx = i;
                maxScore = scoredCandidate.rerankScore;
            }
        }

        return maxIdx != -1 ? scoredCandidates.get(maxIdx).candidate() : null;
    }

    /**
     * Lane C Verification: Runs a local CPU Jaccard check across the group.
     * If anyone qualifies,
     * the entire group is formatted into a flat list and evaluated by a
     * multi-choice Micro-Judge.
     */
    public SearchResultCandidate checkLaneCHit(
        List<ScoredCandidate> scoredCandidates, String incomingPrompt) {
        
        // Lane C is in effect only if microjudge is configured.
        if (!modelRegistry.hasMicroJudge()) {
            return null;
        }

        // 1. Gather all candidates that clear the raw Lane B vector similarity
        // threshold
        List<SearchResultCandidate> vectorMatches = new ArrayList<>();

        for (ScoredCandidate scoredCandidate : scoredCandidates) {
            if (scoredCandidate.rerankScore() >= microJudgeRerankerThreshold) {
                vectorMatches.add(scoredCandidate.candidate());                
            }
        }

        if (vectorMatches.isEmpty()) {
            return null;
        }

        return evaluateWithMicroJudge(vectorMatches, incomingPrompt);
    }

    private boolean allTagsMatch(List<String> promptTags,
        List<String> cachedTags) {
        // We check for strict equality between sets. Note that TagExtractor
        // already removed duplicates from the passed lists
        return promptTags.size() == cachedTags.size() &&
            new HashSet<>(promptTags).containsAll(cachedTags);
    }

    private boolean passesJaccardCushion(List<String> promptTags,
        List<String> cachedTags) {
        return calculateJaccardSimilarity(promptTags, cachedTags) >=
            JACCARD_CUSHION_LIMIT;
    }

    private double calculateJaccardSimilarity(List<String> listA,
        List<String> listB) {
        if (listA.isEmpty() && listB.isEmpty()) return 1.0;
        if (listA.isEmpty() || listB.isEmpty()) return 0.0;
        
        Set<String> intersection = new HashSet<>(listA);
        intersection.retainAll(listB);
        
        Set<String> union = new HashSet<>(listA);
        union.addAll(listB);
        
        return (double) intersection.size() / union.size();
    }

    /**
     * Isolated helper to invoke the model, manage parsing rules, and
     * encapsulate try/catch blocks.
     * Returns the 0-based index of the chosen question, or -1 for
     * NONE/Errors.
     */
    private int invokeAndParseMicroJudge(String validationPrompt) {
        try {
            String rawResponse =
                modelRegistry.invokeMicroJudge(validationPrompt).trim();
            if (rawResponse.isEmpty())
                return -1;

            // Extract the very first line of output
            String firstLine = rawResponse.split("\n")[0].trim().toUpperCase();
            if ("NONE".equals(firstLine))
                return -1;

            // Strip out any model wrapper punctuation noise (e.g., "1." -> "1")
            String cleanToken = firstLine.replaceAll("[^0-9]", "");
            if (cleanToken.isEmpty())
                return -1;

            // Convert 1-based prompt choice to a 0-based Java array index
            return Integer.parseInt(cleanToken) - 1;
        } catch (Exception e) {
            e.printStackTrace();
            System.err.println("""
                Micro-LLM multi-choice cache validation failed. \
                Defaulting to safe Cache Miss.""");
            return -1;
        }
    }

    private SearchResultCandidate evaluateWithMicroJudge(
        List<SearchResultCandidate> vectorMatches, String incomingPrompt) {
        // Build the flat numbered option string using the complete
        // qualified vector list
        StringBuilder optionsBuilder = new StringBuilder();
        for (int i = 0; i < vectorMatches.size(); i++) {
            logger.debug("Passing to micro-judge: {}",
                vectorMatches.get(i).normalizedPrompt());
            optionsBuilder.append(i + 1).append(". \"")
                          .append(vectorMatches.get(i).normalizedPrompt())
                          .append("\"\n");
        }

        String validationPrompt = """
            Task: Determine if the INCOMING_QUERY matches the exact technical intent of any item in the CACHED_OPTIONS list.

            Rules:
            1. Target systems, parameters, and structural subjects must match perfectly.
            2. If the INCOMING_QUERY introduces a new constraint, parameter, or detail that is completely missing or unimplied in an option, that option is a mismatch.
            3. Trust your general knowledge of phrasing, synonyms, and language intent to determine if an option completely satisfies the incoming query.

            Output Format:
            - If a match is found, output exactly the index number of that match (e.g., '1', '2', or '3'). If MORE THAN ONE option matches, output the LOWEST index number among the matches.
            - If no matches are found, output exactly 'NONE'.
            - Followed by a new line and a 1-sentence engineering reason for telemetry logs.

            INCOMING_QUERY: "%s"
            CACHED_OPTIONS:
            %s"""
            .formatted(incomingPrompt, optionsBuilder.toString());

        // 3. Delegate execution and parsing to our dedicated helper
        int matchedIndex = invokeAndParseMicroJudge(validationPrompt);
        
        // Defensively verify the index falls within bounds
        if (matchedIndex >= 0 && matchedIndex < vectorMatches.size()) {
            return vectorMatches.get(matchedIndex);
        }
        
        return null;
    }

    public record ScoredCandidate(
        SearchResultCandidate candidate,
        boolean exactTagsMatch,
        double rerankScore) {}

}
