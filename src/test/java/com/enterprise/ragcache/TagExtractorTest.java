package com.enterprise.ragcache;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

import static com.enterprise.ragcache.TestUtils.assertTagsEqual;

class TagExtractorTest {

    private TagExtractor extractor;

    @BeforeEach
    void setUp() {
        extractor = new TagExtractor();
    }

    @Test
    void extractsCapitalizedProperNounsAndIgnoresFirstWordStopWords() {
        List<String> raw = extractor.extractRawTags("How does Apollo 11 land on Moon?");
        assertEquals(List.of("Apollo", "11", "Moon"), raw);
    }

    @Test
    void extractsFirstWordWhenNotAStopWord() {
        List<String> raw = extractor.extractRawTags("Docker containers fail on startup");
        assertEquals(List.of("Docker"), raw);
    }

    @Test
    void extractsNumbersVersionsAndPaths() {
        List<String> raw = extractor.extractRawTags(
            "Upgrade v1.2 to v1.3 in /var/log/app.conf");
        assertEquals(List.of("v1.2", "v1.3", "/var/log/app.conf"), raw);
    }

    @Test
    void extractsBalancedQuotesAndNestedBrackets() {
        String input = "Check \" Project Apollo \" and config [a, [b, c]] now";
        List<String> raw = extractor.extractRawTags(input);
        assertEquals(List.of("\" Project Apollo \"", "[a, [b, c]]"), raw);
    }

    @Test
    void ignoresApostrophesInsideWords() {
        List<String> raw = extractor.extractRawTags(
            "What is the user's status on AWS?");
        assertEquals(List.of("AWS"), raw);
        raw = extractor.extractRawTags("What is Apollo's orbit?");
        assertEquals(List.of("Apollo"), raw);
        raw = extractor.extractRawTags("Why doesn't Docker start?");
        assertEquals(List.of("Docker"), raw);
    }

    @Test
    void ignoresCommonEnglishContractionsAtStartAndMidSentence() {
        List<String> raw = extractor.extractRawTags(
            "Why doesn't Docker start when we've configured AWS and it's ready?");
        assertEquals(List.of("Docker", "AWS"), raw);

        assertEquals(List.of("Redis"),
            extractor.extractRawTags("Can't connect to Redis"));
        assertEquals(List.of("PostgreSQL"),
            extractor.extractRawTags("Won't PostgreSQL restart?"));
        assertEquals(List.of("Kubernetes"),
            extractor.extractRawTags("Kubernetes' pods aren't healthy"));
    }

    @Test
    void normalizesWhitespaceCasingAndDeduplicates() {
        List<String> raw = List.of("\" Project   Apollo \"", "[a,b,  c]", "AWS", "aws");
        List<String> normalized = extractor.toNormalizedTags(raw);
        assertTagsEqual(
            List.of("\"project apollo\"", "[a, b, c]", "aws", "aws"),
            normalized);
    }

    @Test
    void ignoresSentenceInitialContractionsAndCurlyApostrophes() {
        assertEquals(List.of("Docker", "TLS", "1.3"),
            extractor.extractRawTags("Doesn't Docker support TLS 1.3?"));
        assertEquals(List.of("PostgreSQL"),
            extractor.extractRawTags("We’ve migrated PostgreSQL already"));
        assertEquals(List.of("Apollo"),
            extractor.extractRawTags("Isn’t Apollo’s orbit elliptical?"));
    }

    @Test
    void resetsStopWordCheckAtStartOfSubsequentSentences() {
        List<String> raw = extractor.extractRawTags(
            "How does Docker start? Why is AWS failing! Please check Redis.");
        assertEquals(List.of("Docker", "AWS", "Redis"), raw);
    }

    @Test
    void fallsBackToNormalTokenParsingWhenEnclosuresAreUnclosed() {
        List<String> raw = extractor.extractRawTags(
            "Check [unclosed bracket for Docker and \"unclosed quote on AWS");
        assertEquals(List.of("[unclosed", "Docker", "\"unclosed", "AWS"), raw);
    }

    @Test
    void treatsWordAttachedBracketsAsSingleTechnicalTokens() {
        List<String> raw = extractor.extractRawTags(
            "Inspect items[0] in Kubernetes");
        assertEquals(List.of("items[0]", "Kubernetes"), raw);
    }

    @Test
    void handlesNullBlankAndPunctuationOnlyInputs() {
        assertTrue(extractor.extractRawTags(null).isEmpty());
        assertTrue(extractor.extractRawTags("   ").isEmpty());
        assertTrue(extractor.extractRawTags("??? !!! ...").isEmpty());
        assertEquals("", extractor.normalizeTagWhitespace(null));
    }

    @Test
    void ignoresFirstPersonPronounIMidSentenceWhileKeepingProperNouns() {
        assertEquals(List.of("Go", "AWS"),
            extractor.extractRawTags("How do I deploy Go on AWS?"));

        assertEquals(List.of("Docker"),
            extractor.extractRawTags(
                "When I'm using Docker, should I restart?"));

        assertEquals(List.of("Kubernetes"),
            extractor.extractRawTags(
                "I've verified I'll upgrade Kubernetes soon"));
    }

}
