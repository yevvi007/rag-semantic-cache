package com.enterprise.ragcache;

import com.enterprise.ragcache.CacheValidator.ScoredCandidate;
import com.enterprise.ragcache.RedisCacheStore.SearchResultCandidate;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.*;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class CacheValidatorTest {

    @Mock
    private ModelRegistry modelRegistry;

    private CacheValidator validator;

    @BeforeEach
    void setUp() {
        validator = new CacheValidator(modelRegistry);
    }

    @Test
    void scoreEligibleCandidates_skipsBelowSimilarityThresholdAndReranksEligibleOnce() {
        when(modelRegistry.hasMicroJudge()).thenReturn(true);

        SearchResultCandidate exactMatch = new SearchResultCandidate(
                "deploy v1.2 to AWS", "ai:response:1", "ans1",
                List.of("aws", "v1.2"), 0.92);
        SearchResultCandidate jaccardMatch = new SearchResultCandidate(
                "deploy v1.2 to AWS cluster", "ai:response:2", "ans2",
                List.of("aws", "cluster", "v1.2"), 0.85); // Jaccard = 2/3 = 0.66 < 0.75 -> excluded
        SearchResultCandidate belowSim = new SearchResultCandidate(
                "deploy v1.2 to AWS", "ai:response:3", "ans3",
                List.of("aws", "v1.2"), 0.60); // Below 0.75 -> loop breaks

        when(modelRegistry.rerank(eq("deploy v1.2 to AWS"), eq(List.of("deploy v1.2 to AWS"))))
                .thenReturn(List.of(0.96));

        List<ScoredCandidate> scored = validator.scoreEligibleCandidates(
                List.of(exactMatch, jaccardMatch, belowSim),
                "deploy v1.2 to AWS",
                List.of("aws", "v1.2")
        );

        assertEquals(1, scored.size());
        assertTrue(scored.get(0).exactTagsMatch());
        assertEquals(0.96, scored.get(0).rerankScore(), 1e-6);
        verify(modelRegistry, times(1)).rerank(anyString(), anyList());
    }

    @Test
    void checkLaneBHit_returnsHighestScoringCandidateAboveThreshold() {
        SearchResultCandidate c1 = new SearchResultCandidate("q1", "ai:response:1", "a1", List.of("aws"), 0.90);
        SearchResultCandidate c2 = new SearchResultCandidate("q2", "ai:response:2", "a2", List.of("aws"), 0.91);

        List<ScoredCandidate> scored = List.of(
                new ScoredCandidate(c1, true, 0.92),
                new ScoredCandidate(c2, true, 0.97)
        );

        SearchResultCandidate hit = validator.checkLaneBHit(scored);
        assertNotNull(hit);
        assertEquals("ai:response:2", hit.responseKey());
    }

    @Test
    void checkLaneBHit_rejectsNonExactTagsEvenWithHighRerankScore() {
        SearchResultCandidate c1 = new SearchResultCandidate("q1", "ai:response:1", "a1", List.of("aws"), 0.90);
        List<ScoredCandidate> scored = List.of(new ScoredCandidate(c1, false, 0.99));

        assertNull(validator.checkLaneBHit(scored));
    }

    @Test
    void checkLaneCHit_filtersLowRerankScoresBeforeInvokingMicroJudge() {
        when(modelRegistry.hasMicroJudge()).thenReturn(true);

        SearchResultCandidate lowRerank = new SearchResultCandidate("q1", "ai:response:1", "a1", List.of("aws"), 0.85);
        List<ScoredCandidate> scored = List.of(new ScoredCandidate(
            lowRerank, false, 0.009)); // Below 0.01

        assertNull(validator.checkLaneCHit(scored, "incoming query"));
        verify(modelRegistry, never()).invokeMicroJudge(anyString());
    }

    @Test
    void checkLaneCHit_parsesMicroJudgeChoiceAndTelemetryReason() {
        when(modelRegistry.hasMicroJudge()).thenReturn(true);

        SearchResultCandidate c1 = new SearchResultCandidate("delete folder", "ai:response:1", "a1", List.of(), 0.82);
        SearchResultCandidate c2 = new SearchResultCandidate("purge directory", "ai:response:2", "a2", List.of(), 0.84);
        List<ScoredCandidate> scored = List.of(
                new ScoredCandidate(c1, false, 0.72),
                new ScoredCandidate(c2, false, 0.80)
        );

        when(modelRegistry.invokeMicroJudge(anyString()))
                .thenReturn("2.\nBoth queries ask how to remove a directory.");

        SearchResultCandidate hit = validator.checkLaneCHit(scored, "remove a directory");
        assertNotNull(hit);
        assertEquals("ai:response:2", hit.responseKey());
    }

    @Test
    void checkLaneCHit_returnsNullOnNoneOrMalformedJudgeOutput() {
        when(modelRegistry.hasMicroJudge()).thenReturn(true);

        SearchResultCandidate c1 = new SearchResultCandidate("q1", "ai:response:1", "a1", List.of(), 0.82);
        List<ScoredCandidate> scored = List.of(new ScoredCandidate(c1, false, 0.75));

        when(modelRegistry.invokeMicroJudge(anyString())).thenReturn("NONE\nDifferent target version.");
        assertNull(validator.checkLaneCHit(scored, "q2"));

        when(modelRegistry.invokeMicroJudge(anyString())).thenReturn("99"); // Out-of-bounds index
        assertNull(validator.checkLaneCHit(scored, "q2"));
    }

    @Test
    void scoreEligibleCandidates_acceptsExactJaccardBoundary75PercentAndRejectsBelow() {
        when(modelRegistry.hasMicroJudge()).thenReturn(true);

        // Query has 4 tags: [aws, ec2, linux, v2]
        // Candidate A shares 3/4 tags -> Jaccard = 3/4 = 0.75 (PASS)
        SearchResultCandidate atBoundary = new SearchResultCandidate(
                "deploy AWS EC2 Linux", "ai:response:1", "ans1",
                List.of("aws", "ec2", "linux"), 0.88);
        // Candidate B shares 2/4 tags -> Jaccard = 2/4 = 0.50 (FAIL)
        SearchResultCandidate belowBoundary = new SearchResultCandidate(
                "deploy AWS EC2", "ai:response:2", "ans2",
                List.of("aws", "ec2"), 0.86);

        when(modelRegistry.rerank(eq("deploy AWS EC2 Linux v2"), eq(List.of("deploy AWS EC2 Linux"))))
                .thenReturn(List.of(0.78));

        List<ScoredCandidate> scored = validator.scoreEligibleCandidates(
                List.of(atBoundary, belowBoundary),
                "deploy AWS EC2 Linux v2",
                List.of("aws", "ec2", "linux", "v2")
        );

        assertEquals(1, scored.size());
        assertFalse(scored.get(0).exactTagsMatch());
        assertEquals("ai:response:1", scored.get(0).candidate().responseKey());
    }

    @Test
    void scoreEligibleCandidates_skipsJaccardCandidatesWhenMicroJudgeDisabled() {
        when(modelRegistry.hasMicroJudge()).thenReturn(false);

        SearchResultCandidate jaccardOnly = new SearchResultCandidate(
                "deploy AWS EC2 Linux", "ai:response:1", "ans1",
                List.of("aws", "ec2", "linux"), 0.91);

        List<ScoredCandidate> scored = validator.scoreEligibleCandidates(
                List.of(jaccardOnly),
                "deploy AWS EC2 Linux v2",
                List.of("aws", "ec2", "linux", "v2")
        );

        assertTrue(scored.isEmpty());
        verify(modelRegistry, never()).rerank(anyString(), anyList());
    }

    @Test
    void scoreEligibleCandidates_treatsTwoEmptyTagSetsAsExactMatch() {
        SearchResultCandidate taglessCandidate = new SearchResultCandidate(
                "how to reset password", "ai:response:1", "ans1",
                List.of(), 0.93);

        when(modelRegistry.rerank(eq("reset my password"), eq(List.of("how to reset password"))))
                .thenReturn(List.of(0.95));

        List<ScoredCandidate> scored = validator.scoreEligibleCandidates(
                List.of(taglessCandidate),
                "reset my password",
                List.of()
        );

        assertEquals(1, scored.size());
        assertTrue(scored.get(0).exactTagsMatch());
        assertNotNull(validator.checkLaneBHit(scored));
    }

    @Test
    void checkLaneCHit_defaultsToCacheMissWhenMicroJudgeThrows() {
        when(modelRegistry.hasMicroJudge()).thenReturn(true);

        SearchResultCandidate c1 = new SearchResultCandidate("q1", "ai:response:1", "a1", List.of(), 0.85);
        List<ScoredCandidate> scored = List.of(new ScoredCandidate(c1, false, 0.80));

        when(modelRegistry.invokeMicroJudge(anyString()))
            .thenThrow(new RuntimeException("API timeout"));

        assertNull(validator.checkLaneCHit(scored, "q2"));
    }

}
