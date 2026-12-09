package com.enterprise.ragcache;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Normalizes natural language prompts for vector embedding generation while
 * shielding exact tags and normalizing their internal whitespace.
 */
public class SemanticPromptNormalizer {

    private static final Pattern SEMICOLON_TO_PERIOD = Pattern.compile(";");
    private static final Pattern REPEATED_SENTENCE_END =
        Pattern.compile("([?!.])[?!.]+");
    private static final Pattern FINAL_TRAILING_PUNCTUATION =
        Pattern.compile("[?!.]+$");
    private static final Pattern MID_SENTENCE_STRIP =
        Pattern.compile("[,:()_\\-/\\[\\]{}]");

    private static final Pattern CONVERSATIONAL_FILLER = Pattern.compile(
        "\\b(please|kindly|hey|hello|hi|can\\s+you|could\\s+you|show\\s+me|tell\\s+me)\\b",
        Pattern.CASE_INSENSITIVE
    );

    private static final Pattern EXCESS_WHITESPACE = Pattern.compile("\\s+");

    // Only unwrap quotes around multi-word phrases (2+ words); preserve
    // empty quotes ("") and single-token literals ("-v", ",")
    private static final Pattern MULTI_WORD_QUOTES =
        Pattern.compile("\"\\s*([a-zA-Z0-9._-]+(?:\\s+[a-zA-Z0-9._-]+)+)\\s*\"");

    private final TagExtractor tagExtractor;

    public SemanticPromptNormalizer(TagExtractor tagExtractor) {
        this.tagExtractor = tagExtractor;
    }

    /**
     * Shields the provided raw tags, cleans unprotected natural language noise,
     * and restores the tags with normalized internal whitespace and original casing.
     */
    public String normalize(String prompt, List<String> rawTags) {
        if (prompt == null || prompt.isBlank()) {
            return "";
        }

        Map<String, String> protectionVault = new LinkedHashMap<>();
        String processed = prompt.trim();

        // 1. Shield raw tags longest-first
        if (rawTags != null && !rawTags.isEmpty()) {
            List<String> sortedRawTags = new ArrayList<>(rawTags);
            sortedRawTags.sort(
                (a, b) -> Integer.compare(b.length(), a.length()));

            for (String rawTag : sortedRawTags) {
                if (rawTag == null || rawTag.isBlank()) {
                    continue;
                }

                String placeholder = generatePlaceholder(processed);
                String boundaryRegex = "(?<!\\w)" + Pattern.quote(rawTag) +
                    "(?!\\w)";
                Matcher matcher = Pattern.compile(boundaryRegex).matcher(processed);

                if (matcher.find()) {
                    processed = matcher.replaceAll(
                        Matcher.quoteReplacement(placeholder));
                    String cleanTag = unwrapPhraseQuotes(
                        tagExtractor.normalizeTagWhitespace(rawTag));
                    protectionVault.put(placeholder, cleanTag);
                }

                if (matcher.find()) {
                    processed = matcher.replaceAll(Matcher.quoteReplacement(placeholder));
                    protectionVault.put(placeholder,
                        tagExtractor.normalizeTagWhitespace(rawTag));
                }
            }
        }

        // 2. Sanitize unprotected natural language
        processed = processed.toLowerCase();
        processed = CONVERSATIONAL_FILLER.matcher(processed).replaceAll("");
        processed = SEMICOLON_TO_PERIOD.matcher(processed).replaceAll(".");
        processed = MID_SENTENCE_STRIP.matcher(processed).replaceAll(" ");
        processed = REPEATED_SENTENCE_END.matcher(processed).replaceAll("$1");
        processed = processed.trim();
        processed = FINAL_TRAILING_PUNCTUATION.matcher(processed).replaceAll("");

        // 3. Unshield protected tags
        for (Map.Entry<String, String> entry : protectionVault.entrySet()) {
            processed = processed.replace(entry.getKey().toLowerCase(),
                entry.getValue());
        }

        // 4. Final whitespace collapse
        return EXCESS_WHITESPACE.matcher(processed).replaceAll(" ").trim();
    }

    private String generatePlaceholder(String processedPrompt) {
        String placeholder;
        do {
            placeholder = "xtag" + UUID.randomUUID().toString()
                .replace("-", "").substring(0, 12) + "x";
        // Avoid accidental collisions with original 
        } while (processedPrompt.contains(placeholder));
        return placeholder;
    }

    // We remove quotes from multi-word tags so that they don't
    // pollute the normalized prompt. Thus,
    // "Where is "Master Registry" file?" and "Where is Master Registry file?"
    // will result in the same normlzied query.
    private String unwrapPhraseQuotes(String text) {
        return MULTI_WORD_QUOTES.matcher(text).replaceAll("$1");
    }

}
