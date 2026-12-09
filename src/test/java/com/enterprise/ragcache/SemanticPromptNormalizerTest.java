package com.enterprise.ragcache;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class SemanticPromptNormalizerTest {

    private TagExtractor tagExtractor;
    private SemanticPromptNormalizer normalizer;

    @BeforeEach
    void setUp() {
        tagExtractor = new TagExtractor();
        normalizer = new SemanticPromptNormalizer(tagExtractor);
    }

    @Test
    void stripsConversationalFillerAndTrailingPunctuation() {
        String raw = "Hey, could you please tell me how rockets orbit Mars???";
        List<String> tags = tagExtractor.extractRawTags(raw);
        String normalized = normalizer.normalize(raw, tags);

        assertEquals("how rockets orbit Mars", normalized);
    }

    @Test
    void shieldsExtractedTagsFromLowercasingAndPunctuationStripping() {
        String raw = "Please check /var/log/sys-app.log for Error_500 on AWS!";
        List<String> tags = tagExtractor.extractRawTags(raw);
        String normalized = normalizer.normalize(raw, tags);

        assertEquals("check /var/log/sys-app.log for Error_500 on AWS", normalized);
    }

    @Test
    void normalizesWhitespaceInsideShieldedQuotesAndBrackets() {
        String raw = "Show me \" Project   Apollo \" with [x,y,  z]!";
        List<String> tags = tagExtractor.extractRawTags(raw);
        String normalized = normalizer.normalize(raw, tags);

        assertEquals("Project Apollo with [x, y, z]", normalized);
    }

    @Test
    void producesIdenticalNormalizedStringForEquivalentSurfaceVariations() {
        PromptPreprocessor preprocessor = new PromptPreprocessor(tagExtractor, normalizer);

        var p1 = preprocessor.process("In Apollo 11, who walked on the Moon?");
        var p2 = preprocessor.process("Please tell me in Apollo 11 who walked on the Moon!!!");

        assertEquals(p1.normalizedQuery(), p2.normalizedQuery());
        assertEquals(p1.normalizedTags(), p2.normalizedTags());
    }

    @Test
    void preservesSpecialRegexCharactersDollarSignsAndWindowsPaths() {
        String raw = "Please verify $JAVA_HOME and C:\\Program Files\\App\\config.ini!";
        List<String> tags = tagExtractor.extractRawTags(raw);
        String normalized = normalizer.normalize(raw, tags);

        assertEquals("verify $JAVA_HOME and C:\\Program Files\\App\\config.ini", normalized);
    }

    @Test
    void preservesProperNounCaseBeforePossessiveApostrophe() {
        String raw = "What is Apollo's orbital velocity around Moon?";
        List<String> tags = tagExtractor.extractRawTags(raw);
        String normalized = normalizer.normalize(raw, tags);

        assertEquals("what is Apollo's orbital velocity around Moon", normalized);
    }

    @Test
    void shieldsTagsWrappedInParenthesesOrTrailingPunctuation() {
        String raw = "Can you restart (PostgreSQL) on node-01?";
        List<String> tags = tagExtractor.extractRawTags(raw);
        String normalized = normalizer.normalize(raw, tags);

        assertEquals("restart (PostgreSQL) on node-01", normalized);
    }

    @Test
    void handlesSemicolonsRepeatedPunctuationAndBlankInputs() {
        assertEquals("", normalizer.normalize(null, List.of()));
        assertEquals("", normalizer.normalize("   ", List.of("AWS")));

        String raw = "Check AWS; verify S3 buckets?!..";
        List<String> tags = tagExtractor.extractRawTags(raw);
        assertEquals("check AWS. verify S3 buckets", normalizer.normalize(raw, tags));
    }

    @Test
    void normalize_unwrapsQuotesOnMultiWordPhrases_forLaneAEquivalence() {
        String quoted = "Where is the \"Master Registry\" file stored on Linux?";
        String quotedWithExtraSpaces = "Where is the \"  Master   Registry  \" file stored on Linux?";
        String unquoted = "Where is the Master Registry file stored on Linux?";

        String normQuoted = normalizer.normalize(quoted, tagExtractor.extractRawTags(quoted));
        String normExtraSpaces = normalizer.normalize(quotedWithExtraSpaces, tagExtractor.extractRawTags(quotedWithExtraSpaces));
        String normUnquoted = normalizer.normalize(unquoted, tagExtractor.extractRawTags(unquoted));

        assertEquals(normUnquoted, normQuoted,
                "Multi-word quoted phrase should normalize identically to unquoted phrase");
        assertEquals(normUnquoted, normExtraSpaces,
                "Multi-word quoted phrase with extra internal whitespace should normalize identically");
    }

    @Test
    void normalize_preservesQuotesOnEmptyAndSingleTokenLiterals() {
        String emptyQuotes = "Why does echo \"\" print a blank line?";
        String singleFlagQuotes = "How do I use grep \"-v\" on Linux?";
        String delimiterQuotes = "How do I split columns with cut -d \",\"?";

        assertTrue(normalizer.normalize(emptyQuotes, tagExtractor.extractRawTags(emptyQuotes)).contains("\"\""),
                "Empty quotes should be preserved");
        assertTrue(normalizer.normalize(singleFlagQuotes, tagExtractor.extractRawTags(singleFlagQuotes)).contains("\"-v\""),
                "Single-token quoted CLI flag should be preserved");
        assertTrue(normalizer.normalize(delimiterQuotes, tagExtractor.extractRawTags(delimiterQuotes)).contains("\",\""),
                "Single-character delimiter quotes should be preserved");
    }

}
