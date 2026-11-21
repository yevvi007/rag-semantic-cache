package com.enterprise.ragcache;

import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

/**
 * High-performance deterministic token tag extractor replacing heavy NLP
 * libraries. Designed to capture strict identifiers, system paths, and
 * highly contextual keywords.
 */
public class TagExtractor {

    private static final Set<String> FIRST_WORD_STOP_WORDS = Set.of(
        // Question words
        "when", "who", "where", "what", "why", "how", "which", "whose", "whom",
        // Verbs / Auxiliaries
        "do", "does", "did", "is", "are", "was", "were", "can", "could", "should",
        "would", "will", "shall", "may", "might", "must", "have", "has", "had",
        "go", "get", "make", "let", "use", "try", "run",
        // Pronouns & Articles
        "i", "you", "he", "she", "it", "we", "they", "my", "your", "his", "her",
        "our", "their", "this", "that", "these", "those", "the", "a", "an",
        "there", "here",
        // Conjunctions & Prepositions
        "for", "while", "as", "if", "with", "by", "at", "from", "to", "in", "on",
        "about", "through", "during", "until", "and", "but", "or", "so", "because",
        // Polite / Structural Fillers
        "please", "thanks", "thank", "hello", "hi", "hey"
    );

    private static final Pattern SENTENCE_SPLIT_PATTERN =
        Pattern.compile("(?<=[.!?])\\s+");

    private static final Pattern HAS_NON_LETTER =
        Pattern.compile(".*[^a-zA-Z].*");

    // Note: Includes [, ], {, } so orphaned/mismatched brackets get stripped
    // from normal tokens
    private static final Pattern CLEAN_PUNCTUATION =
        Pattern.compile("^[.,?!;:()\\[\\]{}]+|[.,?!;:()\\[\\]{}]+$");

    private static final Pattern WHITESPACE_NORMALIZE =
        Pattern.compile("\\s+");

    // Currently we could have used static methods instead of an instance,
    // but this can change if we need to read config properties.
    public TagExtractor() {}

    /**
     * Step 1: Extracts exact raw tags from the text without lowercasing or
     * altering whitespace.
     * Preserves surrounding quotes ("...", '...') and balanced nested
     * enclosures ([...], {...}).
     */
    public List<String> extractRawTags(String text) {
        if (text == null || text.isBlank()) {
            return Collections.emptyList();
        }

        Set<String> rawTags = new LinkedHashSet<>();

        // Extract balanced enclosures first and replace them with spaces in
        // the remaining text
        String remainingText = extractEnclosures(text, rawTags).trim();

        // Split remaining text into distinct sentences
        String[] sentences = SENTENCE_SPLIT_PATTERN.split(remainingText);

        for (String sentence : sentences) {
            if (sentence.isBlank()) {
                continue;
            }

            String[] rawTokens = sentence.split("\\s+");

            for (int i = 0; i < rawTokens.length; i++) {
                String token = CLEAN_PUNCTUATION.matcher(rawTokens[i])
                    .replaceAll("").strip();
                if (token.isEmpty()) {
                    continue;
                }

                // Token contains any non-letter character (digits, paths,
                // extensions, dashes)
                if (HAS_NON_LETTER.matcher(token).matches()) {
                    rawTags.add(token);
                    continue;
                }

                // Capitalized words mid-sentence or non-stop-words at index 0
                if (Character.isUpperCase(token.charAt(0)) && (i != 0 ||
                    !FIRST_WORD_STOP_WORDS.contains(token.toLowerCase()))) {
                    rawTags.add(token);
                }
            }
        }

        return new ArrayList<>(rawTags);
    }

 /**
     * Cleans internal whitespace and comma spacing while preserving original
     * casing. Used when restoring shielded tags back into the normalized
     * prompt.
     */
    public String normalizeTagWhitespace(String rawTag) {
        if (rawTag == null || rawTag.isBlank()) {
            return "";
        }

        String cleaned = WHITESPACE_NORMALIZE.matcher(rawTag.trim())
            .replaceAll(" ");

        // Standardize inner padding and comma spacing for [...] and {...} enclosures
        if ((cleaned.startsWith("[") && cleaned.endsWith("]")) ||
            (cleaned.startsWith("{") && cleaned.endsWith("}"))) {
            char open = cleaned.charAt(0);
            char close = cleaned.charAt(cleaned.length() - 1);
            String inner = cleaned.substring(1, cleaned.length() - 1).trim();
            inner = inner.replaceAll("\\s*,\\s*", ", ");
            cleaned = open + inner + close;
        } else if ((cleaned.startsWith("\"") && cleaned.endsWith("\"")) ||
            (cleaned.startsWith("'") && cleaned.endsWith("'"))) {
            // Trim inner padding right inside quotes:
            // "  Project Apollo  " -> "Project Apollo"
            char quote = cleaned.charAt(0);
            String inner = cleaned.substring(1, cleaned.length() - 1).trim();
            cleaned = quote + inner + quote;
        }

        return cleaned;
    }

    /**
     * Normalizes whitespace and lowercases a tag for case-insensitive tag
     * matching.
     */
    public String normalizeTag(String rawTag) {
        return normalizeTagWhitespace(rawTag).toLowerCase();
    }

    /**
     * Convenience helper to convert raw tags for use in Redis search index.
     * Note that this does not do escaping needed for queries.
     */
    public List<String> toNormalizedTags(List<String> rawTags) {
        return rawTags.stream()
            .map(this::normalizeTag)
            .distinct()
            .sorted()
            .toList();
    }

    /**
     * Linearly scans for balanced [...], {...}, "...", and '...' blocks.
     * Supports nested brackets (e.g., [a, [b, c]]). If an enclosure is
     * unclosed/mismatched, it is ignored as an enclosure so its inner words
     * can still be parsed normally.
     */
    private String extractEnclosures(String text, Set<String> rawTags) {
        StringBuilder remaining = new StringBuilder();
        int i = 0;
        int n = text.length();

        while (i < n) {
            char ch = text.charAt(i);
            boolean isPrecededByWordChar = (i > 0 &&
                Character.isLetterOrDigit(text.charAt(i - 1)));

            if (!isPrecededByWordChar && (ch == '[' || ch == '{')) {
                char closeChar = (ch == '[') ? ']' : '}';
                int closeIdx = findMatchingBracket(text, i + 1, ch, closeChar);
                boolean isFollowedByWordChar = (closeIdx != -1 &&
                    closeIdx + 1 < n &&
                    Character.isLetterOrDigit(text.charAt(closeIdx + 1)));

                if (closeIdx != -1 && !isFollowedByWordChar) {
                    rawTags.add(text.substring(i, closeIdx + 1));
                    remaining.append(' ');
                    i = closeIdx + 1;
                    continue;
                }
            } else if (!isPrecededByWordChar && (ch == '"' || ch == '\'')) {
                int closeIdx = findMatchingQuote(text, i + 1, ch);
                boolean isFollowedByWordChar = (closeIdx != -1 &&
                    closeIdx + 1 < n &&
                    Character.isLetterOrDigit(text.charAt(closeIdx + 1)));

                if (closeIdx != -1 && !isFollowedByWordChar) {
                    rawTags.add(text.substring(i, closeIdx + 1));
                    remaining.append(' ');
                    i = closeIdx + 1;
                    continue;
                }
            }

            remaining.append(ch);
            i++;
        }

        return remaining.toString();
    }

    private int findMatchingBracket(String text, int start, char openChar,
        char closeChar) {
        int depth = 1;
        for (int i = start; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == openChar) {
                depth++;
            } else if (c == closeChar) {
                depth--;
                if (depth == 0) {
                    return i;
                }
            }
        }
        return -1; // Mismatched/unclosed bracket
    }

    private int findMatchingQuote(String text, int start, char quoteChar) {
        for (int i = start; i < text.length(); i++) {
            if (text.charAt(i) == quoteChar) {
                // Ensure closing single quote isn't an apostrophe followed by a letter (e.g., 'user's')
                if (quoteChar == '\'' && i + 1 < text.length() &&
                    Character.isLetter(text.charAt(i + 1))) {
                    continue;
                }
                return i;
            }
        }
        return -1; // Unclosed quote
    }
}
