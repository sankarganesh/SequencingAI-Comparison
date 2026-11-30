package problems.agentcomm;

import java.util.*;
import java.util.regex.*;

/**
 * FrenchReviewFeatures - turns an insurance review into numeric features.
 *
 * The reviews are French, so the sentiment word lists were translated from the
 * English originals and then VALIDATED against the corpus: a term is kept only
 * if it appears in at least 40 reviews and shifts the mean rating by at least
 * 0.35 in the expected direction. Terms that failed are not in these lists.
 *
 * Two findings from that validation shaped the code:
 *   - matching must respect word boundaries. Without them "lent" (slow) matches
 *     inside "excellent", and "competent" inside "incompetent", which inverted
 *     both terms;
 *   - French negation must be handled. "pas satisfait" averages 1.73 against
 *     4.09 for "satisfait" alone, so a negated positive is counted as negative.
 *     A one-word window works best; a wider window starts matching unrelated text.
 *
 * Every feature is computed from the review itself. None is hard-coded per
 * algorithm or per record.
 */
public final class FrenchReviewFeatures {

    public static final String[] FEATURE_NAMES = {
            "SentimentScore", "PositiveTerms", "NegativeTerms", "NegatedPositives",
            "TemplateSimilarity", "EntityCount", "WordCount", "ExclamationCount",
            "ShoutRatio"
    };

    /** Validated positive terms (mean rating above corpus mean by >= 0.35). */
    private static final String[] POSITIVE = {
            "bien expliqué", "ravi", "parfait", "rapidité", "excellent", "top", "impeccable",
            "efficace", "rapide", "satisfaite", "satisfait", "agréable", "réactif", "recommande",
            "efficacité", "sympathique", "écoute", "clair", "facile", "accueil", "claire",
            "remercie", "excellente", "simple", "content", "courtois", "merci", "disponibilité",
            "disponible", "qualité", "aimable", "réactivité", "gentil", "parfaite",
            "professionnel", "compétent", "professionnalisme"
    };

    /** Validated negative terms (mean rating below corpus mean by >= 0.35). */
    private static final String[] NEGATIVE = {
            "fuir", "mensonge", "honte", "incompétent", "honteux", "inacceptable", "scandaleux",
            "catastrophique", "aucune réponse", "pire", "abusif", "éviter", "nul", "lamentable",
            "inadmissible", "refus", "injoignable", "résilier", "incompréhensible", "déception",
            "erreur", "retard", "résiliation", "déçue", "déçu", "difficile", "litige",
            "compliqué", "attente", "problème"
    };

    /** Reference phrases describing well-handled agent communication. */
    private static final String[] POSITIVE_TEMPLATES = {
            "conseiller à l'écoute et très professionnel",
            "toutes les explications étaient claires",
            "réponse rapide et information complète",
            "accueil agréable et agent disponible"
    };

    /** French negation markers; a positive term within one word becomes negative. */
    private static final String NEGATION = "(?:pas|jamais|aucun|aucune|sans|rien|moins)";
    private static final int NEGATION_WINDOW = 1;

    private static final Map<String, Pattern> PLAIN = new HashMap<>();
    private static final Map<String, Pattern> NEGATED = new HashMap<>();

    static {
        for (String term : POSITIVE) {
            PLAIN.put(term, plainPattern(term));
            NEGATED.put(term, negatedPattern(term));
        }
        for (String term : NEGATIVE) {
            PLAIN.put(term, plainPattern(term));
        }
    }

    private FrenchReviewFeatures() {
    }

    /** Word boundary plus common French plural and feminine inflections. */
    private static Pattern plainPattern(String term) {
        return Pattern.compile("\\b" + Pattern.quote(term) + "(?:s|es)?\\b",
                Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE);
    }

    private static Pattern negatedPattern(String term) {
        return Pattern.compile("\\b" + NEGATION + "\\s+(?:\\w+\\s+){0," + NEGATION_WINDOW + "}"
                        + Pattern.quote(term) + "(?:s|es)?\\b",
                Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE);
    }

    public static double[] extract(String reviewText) {
        String text = reviewText == null ? "" : reviewText;

        int positives = 0;
        int negatedPositives = 0;
        for (String term : POSITIVE) {
            int negatedHits = count(NEGATED.get(term), text);
            int allHits = count(PLAIN.get(term), text);
            negatedPositives += negatedHits;
            positives += Math.max(0, allHits - negatedHits);
        }

        int negatives = 0;
        for (String term : NEGATIVE) {
            negatives += count(PLAIN.get(term), text);
        }

        // A negated positive carries negative weight, which is the point of the check
        double weighted = positives - negatives - negatedPositives;
        int signals = positives + negatives + negatedPositives;
        double sentiment = signals == 0 ? 0.5
                : Math.max(0, Math.min(1, 0.5 + weighted / (2.0 * signals)));

        String[] words = text.split("\\W+");

        return new double[]{
                sentiment,
                positives,
                negatives,
                negatedPositives,
                maxTemplateSimilarity(text),
                entityCount(text),
                words.length,
                count(Pattern.compile("!"), text),
                shoutRatio(text)
        };
    }

    private static int count(Pattern pattern, String text) {
        Matcher matcher = pattern.matcher(text);
        int hits = 0;
        while (matcher.find()) {
            hits++;
        }
        return hits;
    }

    /** Entities a reader would pick out: amounts, dates, products, contact channels. */
    private static int entityCount(String text) {
        Set<String> entities = new HashSet<>();

        Matcher amount = Pattern.compile("(\\d+(?:[ ,.]\\d{3})*)\\s*(?:€|euros?)",
                Pattern.CASE_INSENSITIVE).matcher(text);
        int amounts = 0;
        while (amount.find() && amounts < 3) {
            entities.add("AMOUNT_" + amounts++);
        }

        Matcher period = Pattern.compile(
                "\\b(\\d+)\\s*(jours?|semaines?|mois|ans?|années?)\\b",
                Pattern.CASE_INSENSITIVE).matcher(text);
        int periods = 0;
        while (period.find() && periods < 3) {
            entities.add("PERIOD_" + periods++);
        }

        String lower = text.toLowerCase();
        for (String product : new String[]{"auto", "habitation", "santé", "moto",
                "vie", "prévoyance", "crédit", "responsabilité"}) {
            if (lower.contains(product)) {
                entities.add("PRODUCT");
                break;
            }
        }
        for (String channel : new String[]{"téléphone", "mail", "courrier", "agence",
                "internet", "site"}) {
            if (lower.contains(channel)) {
                entities.add("CHANNEL");
                break;
            }
        }
        for (String role : new String[]{"conseiller", "agent", "courtier", "interlocuteur",
                "commercial"}) {
            if (lower.contains(role)) {
                entities.add("ROLE");
                break;
            }
        }
        return entities.size();
    }

    private static double maxTemplateSimilarity(String text) {
        double best = 0.0;
        for (String template : POSITIVE_TEMPLATES) {
            best = Math.max(best, cosineSimilarity(text, template));
        }
        return best;
    }

    private static double cosineSimilarity(String first, String second) {
        Map<String, Integer> a = wordVector(first);
        Map<String, Integer> b = wordVector(second);

        double dot = 0;
        for (Map.Entry<String, Integer> entry : a.entrySet()) {
            Integer other = b.get(entry.getKey());
            if (other != null) {
                dot += entry.getValue() * other;
            }
        }
        double magnitudeA = Math.sqrt(a.values().stream().mapToDouble(v -> v * v).sum());
        double magnitudeB = Math.sqrt(b.values().stream().mapToDouble(v -> v * v).sum());
        return (magnitudeA == 0 || magnitudeB == 0) ? 0.0 : dot / (magnitudeA * magnitudeB);
    }

    private static Map<String, Integer> wordVector(String text) {
        Map<String, Integer> vector = new HashMap<>();
        for (String word : text.toLowerCase().split("\\W+")) {
            if (word.length() > 2) {
                vector.merge(word, 1, Integer::sum);
            }
        }
        return vector;
    }

    /** Share of letters typed in capitals, a plain proxy for shouting. */
    private static double shoutRatio(String text) {
        int letters = 0;
        int capitals = 0;
        for (char c : text.toCharArray()) {
            if (Character.isLetter(c)) {
                letters++;
                if (Character.isUpperCase(c)) {
                    capitals++;
                }
            }
        }
        return letters == 0 ? 0.0 : (double) capitals / letters;
    }
}
