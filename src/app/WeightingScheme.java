package app;

import java.util.*;

/**
 * WeightingScheme - the ways of turning 18 metric scores into one number.
 *
 * No standard prescribes weights for combining heterogeneous evaluation
 * metrics, so the choice has to be made and defended. The honest test of such a
 * choice is whether the verdict survives it: if every reasonable scheme names
 * the same winner, the ranking does not rest on the judgement. Where schemes
 * disagree, that disagreement is itself the finding.
 *
 * Six schemes are computed:
 *
 *   EQUAL        every metric counts the same, 1/18 each. The rule this study
 *                began with, kept as the baseline to argue against.
 *   SPLIT 50/60/70  a stated share of the weight to the accuracy block
 *                (metrics 1-6), the rest shared among the other twelve. The
 *                50 per cent split follows Dynascore (Ma et al., 2021).
 *   ENTROPY      weights from each metric's dispersion: a metric on which the
 *                algorithms barely differ carries little information, so it
 *                earns little weight.
 *   CRITIC       dispersion as above, multiplied by how far a metric stands
 *                apart from the others. Metrics that repeat information
 *                already carried elsewhere are discounted, which matters here
 *                because precision, recall and F1 are near-algebraically tied.
 *   AHP          weights from stated pairwise judgements between the six metric
 *                families, with Saaty's consistency ratio reported so the
 *                judgements can be checked rather than merely asserted.
 */
public final class WeightingScheme {

    public static final String[] NAMES = {
            "Equal (1/18)", "Split 50/50", "Split 60/40", "Split 70/30",
            "Entropy", "CRITIC", "AHP", "No cost (1-15)"
    };

    /**
     * Metrics 16, 17 and 18 measure time, space and energy. They are the only
     * three whose value depends on how busy the machine was, so they are the
     * only source of run-to-run variation in the weighted score. Repeating the
     * study six times showed one verdict (Agent Communication) flipping on that
     * jitter alone.
     *
     * "No cost (1-15)" gives those three zero weight, so a verdict scored under
     * it is fully reproducible. It is reported ALONGSIDE the other seven rather
     * than replacing them: dropping a metric block after seeing the results
     * would be changing the rule to suit the answer, and cost is a real
     * property of an algorithm, not an artefact. Where this scheme agrees with
     * the rest, the cost metrics were not deciding anything; where it differs,
     * the verdict was resting on the least reproducible part of the framework.
     */
    private static final int FIRST_COST_METRIC = 15;   // zero-based: metrics 16-18

    private static final int ACCURACY_BLOCK = 6;
    private static final int FAMILIES = 6;
    private static final int PER_FAMILY = 3;

    /**
     * Pairwise importance between the six metric families, on Saaty's scale.
     * Read a[i][j] as "family i is this many times as important as family j".
     *
     *   0 solution quality   1 accuracy   2 robustness
     *   3 qualitative        4 statistical validation   5 cost
     *
     * The judgement behind them: accuracy leads; solution quality and
     * statistical validation follow, since a result one cannot trust is of
     * little use; robustness and cost matter for deployment; the qualitative
     * metrics rank last because two of the three are proxies.
     */
    private static final double[][] AHP_JUDGEMENTS = {
            {1,    1/2.0, 2,     4,     1,     3},
            {2,    1,     3,     5,     3,     4},
            {1/2.0, 1/3.0, 1,    3,     1,     2},
            {1/4.0, 1/5.0, 1/3.0, 1,    1/3.0, 1/2.0},
            {1,    1/3.0, 1,     3,     1,     2},
            {1/3.0, 1/4.0, 1/2.0, 2,    1/2.0, 1}
    };

    /** Saaty's random index, for consistency ratios; index by matrix size. */
    private static final double[] RANDOM_INDEX = {0, 0, 0, 0.58, 0.90, 1.12, 1.24};

    private WeightingScheme() {
    }

    /**
     * Which weight group each metric belongs to, for a given scheme.
     *
     * When a metric does not apply to an algorithm, its weight has to go
     * somewhere. Spreading it across all the others would quietly change the
     * scheme: lose one accuracy metric under a 50/50 split and accuracy would
     * end up with less than half the say, which is not the split that was
     * declared. So the freed weight is redistributed only inside its own
     * group, leaving each group's declared share intact.
     *
     * Schemes that derive a weight per metric, with no block structure to
     * preserve, report a single group and redistribute across the board.
     */
    public static int[] groupsFor(String scheme) {
        int[] groups = new int[18];
        switch (scheme) {
            case "Split 50/50":
            case "Split 60/40":
            case "No cost (1-15)":
            case "Split 70/30":
                for (int i = 0; i < 18; i++) {
                    groups[i] = i < ACCURACY_BLOCK ? 0 : 1;
                }
                return groups;
            case "AHP":
                for (int i = 0; i < 18; i++) {
                    groups[i] = i / PER_FAMILY;
                }
                return groups;
            default: // equal, entropy, CRITIC - no declared block shares
                return groups;
        }
    }

    /**
     * Weights for one scheme, given the normalised scores laid out as
     * [algorithm][metric]. Entries may be NaN where a metric did not apply.
     */
    public static double[] weightsFor(String scheme, double[][] scores) {
        switch (scheme) {
            case "Equal (1/18)":  return blockSplit(1.0 * ACCURACY_BLOCK / 18);
            case "Split 50/50":   return blockSplit(0.50);
            case "Split 60/40":   return blockSplit(0.60);
            case "Split 70/30":   return blockSplit(0.70);
            case "Entropy":       return entropy(scores);
            case "CRITIC":        return critic(scores);
            case "AHP":           return ahp();
            case "No cost (1-15)": return withoutCostMetrics();
            default: throw new IllegalArgumentException("unknown scheme: " + scheme);
        }
    }

    /** The declared 50/50 split, with metrics 16-18 given zero weight. */
    private static double[] withoutCostMetrics() {
        double[] w = new double[18];
        for (int i = 0; i < FIRST_COST_METRIC; i++) {
            w[i] = i < ACCURACY_BLOCK
                    ? 0.50 / ACCURACY_BLOCK
                    : 0.50 / (FIRST_COST_METRIC - ACCURACY_BLOCK);
        }
        return w;   // metrics 16-18 remain 0
    }

    /** Share `accuracyShare` of the weight over metrics 1-6, the rest over 7-18. */
    private static double[] blockSplit(double accuracyShare) {
        double[] w = new double[18];
        for (int i = 0; i < 18; i++) {
            w[i] = i < ACCURACY_BLOCK
                    ? accuracyShare / ACCURACY_BLOCK
                    : (1 - accuracyShare) / (18 - ACCURACY_BLOCK);
        }
        return w;
    }

    /** Shannon entropy weighting: less dispersion means less information. */
    private static double[] entropy(double[][] scores) {
        int metrics = 18;
        double[] diversity = new double[metrics];
        double k = 1.0 / Math.log(Math.max(2, scores.length));

        for (int j = 0; j < metrics; j++) {
            double column = 0;
            for (double[] row : scores) {
                if (!Double.isNaN(row[j])) {
                    column += row[j];
                }
            }
            if (column <= 0) {
                diversity[j] = 0;
                continue;
            }
            double e = 0;
            for (double[] row : scores) {
                if (Double.isNaN(row[j])) continue;
                double p = row[j] / column;
                if (p > 0) {
                    e -= p * Math.log(p);
                }
            }
            diversity[j] = 1.0 - (k * e);
        }
        return normalise(diversity);
    }

    /** CRITIC: dispersion multiplied by independence from the other metrics. */
    private static double[] critic(double[][] scores) {
        int metrics = 18;
        double[] sd = new double[metrics];
        for (int j = 0; j < metrics; j++) {
            sd[j] = standardDeviation(column(scores, j));
        }

        double[] strength = new double[metrics];
        for (int j = 0; j < metrics; j++) {
            double conflict = 0;
            for (int k2 = 0; k2 < metrics; k2++) {
                if (j == k2) continue;
                conflict += 1.0 - correlation(column(scores, j), column(scores, k2));
            }
            strength[j] = sd[j] * conflict;
        }
        return normalise(strength);
    }

    /** AHP weights by the geometric-mean method, applied family by family. */
    private static double[] ahp() {
        double[] familyWeight = new double[FAMILIES];
        double total = 0;
        for (int i = 0; i < FAMILIES; i++) {
            double product = 1;
            for (int j = 0; j < FAMILIES; j++) {
                product *= AHP_JUDGEMENTS[i][j];
            }
            familyWeight[i] = Math.pow(product, 1.0 / FAMILIES);
            total += familyWeight[i];
        }

        double[] w = new double[18];
        for (int f = 0; f < FAMILIES; f++) {
            double share = (familyWeight[f] / total) / PER_FAMILY;
            for (int m = 0; m < PER_FAMILY; m++) {
                w[f * PER_FAMILY + m] = share;
            }
        }
        return w;
    }

    /** Saaty's consistency ratio for the stated judgements; below 0.1 is acceptable. */
    public static double ahpConsistencyRatio() {
        double[] priority = new double[FAMILIES];
        double total = 0;
        for (int i = 0; i < FAMILIES; i++) {
            double product = 1;
            for (int j = 0; j < FAMILIES; j++) {
                product *= AHP_JUDGEMENTS[i][j];
            }
            priority[i] = Math.pow(product, 1.0 / FAMILIES);
            total += priority[i];
        }
        for (int i = 0; i < FAMILIES; i++) {
            priority[i] /= total;
        }

        double lambdaMax = 0;
        for (int j = 0; j < FAMILIES; j++) {
            double columnSum = 0;
            for (int i = 0; i < FAMILIES; i++) {
                columnSum += AHP_JUDGEMENTS[i][j];
            }
            lambdaMax += columnSum * priority[j];
        }
        double ci = (lambdaMax - FAMILIES) / (FAMILIES - 1);
        return ci / RANDOM_INDEX[FAMILIES];
    }

    // ---- helpers ----

    private static double[] column(double[][] scores, int j) {
        double[] out = new double[scores.length];
        for (int i = 0; i < scores.length; i++) {
            out[i] = Double.isNaN(scores[i][j]) ? 0.0 : scores[i][j];
        }
        return out;
    }

    private static double standardDeviation(double[] v) {
        double mean = Arrays.stream(v).average().orElse(0);
        double sum = 0;
        for (double x : v) {
            sum += (x - mean) * (x - mean);
        }
        return Math.sqrt(sum / v.length);
    }

    private static double correlation(double[] a, double[] b) {
        double meanA = Arrays.stream(a).average().orElse(0);
        double meanB = Arrays.stream(b).average().orElse(0);
        double num = 0, da = 0, db = 0;
        for (int i = 0; i < a.length; i++) {
            num += (a[i] - meanA) * (b[i] - meanB);
            da += (a[i] - meanA) * (a[i] - meanA);
            db += (b[i] - meanB) * (b[i] - meanB);
        }
        double den = Math.sqrt(da * db);
        return den < 1e-12 ? 0.0 : num / den;
    }

    private static double[] normalise(double[] v) {
        double total = 0;
        for (double x : v) {
            total += Math.max(0, x);
        }
        double[] out = new double[v.length];
        if (total <= 0) {
            Arrays.fill(out, 1.0 / v.length);
            return out;
        }
        for (int i = 0; i < v.length; i++) {
            out[i] = Math.max(0, v[i]) / total;
        }
        return out;
    }
}
