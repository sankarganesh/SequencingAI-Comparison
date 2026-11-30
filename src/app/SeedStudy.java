package app;

import core.*;
import metrics.MetricsCalculator;
import metrics.MetricsResult;

import java.util.*;

/**
 * SeedStudy - repeats the whole comparison over many train/test splits.
 *
 * Every figure in the headline run rests on one 70/30 division drawn with one
 * seed. That is enough to rank the algorithms but not enough to say whether a
 * ranking is real: a narrow win may be the luck of which records happened to
 * fall in the test half. Three of the six verdicts were decided by margins
 * under 0.04, which is precisely the range where one split cannot be trusted.
 *
 * This program re-runs the identical pipeline under twenty seeds and reports,
 * for each problem, how often each algorithm wins and whether the gap between
 * the best two survives a paired t-test across the twenty splits. Pairing is
 * the right test here because both algorithms see the same twenty partitions,
 * so the split itself is held constant and only the algorithm varies.
 *
 * Run it with:  java -cp build app.SeedStudy [seedCount]
 */
public final class SeedStudy {

    private static final int DEFAULT_SEEDS = 20;

    /** Seeds are consecutive from a fixed base, so the study repeats exactly. */
    private static final long BASE_SEED = 4242L;

    private static final double ALPHA = 0.05;

    private SeedStudy() {
    }

    /**
     * Winner counts for one problem, indexed [scheme][algorithm].
     *
     * The two robustness checks answer different questions. Weighting
     * sensitivity asks whether the aggregation rule decides the winner;
     * repeated splits ask whether the data partition decides it. Run on their
     * own, each leaves the other uncontrolled: the weighting check in Chapter 5
     * used a single split, and the split check uses a single weighting. Crossing
     * them is what actually settles a verdict, and since the cost is all in the
     * training, scoring every seed under all seven schemes is nearly free.
     */
    private static final class SchemeTally {
        final Map<String, int[]> winsByScheme = new LinkedHashMap<>();
    }

    /** Per-problem, per-algorithm figures gathered across the seeds. */
    private static final class Series {
        final List<Double> score = new ArrayList<>();
        final List<Double> r2 = new ArrayList<>();
        int wins;
        int gated;
    }

    public static void main(String[] args) {
        int seedCount = DEFAULT_SEEDS;
        if (args.length > 0) {
            try {
                seedCount = Math.max(2, Integer.parseInt(args[0].trim()));
            } catch (NumberFormatException ignored) {
                // keep the default
            }
        }

        long started = System.currentTimeMillis();
        System.out.println(repeat('=', 96));
        System.out.println("  REPEATED-SPLIT STUDY");
        System.out.println(repeat('=', 96));
        System.out.println();
        System.out.printf("  Splits:        %d, seeds %d to %d%n",
                seedCount, BASE_SEED, BASE_SEED + seedCount - 1);
        System.out.printf("  Train / test:  70 / 30, stratified on each problem's own threshold%n");
        System.out.printf("  Scoring:       the competence gate then the 50/50 weighting, unchanged%n");
        System.out.println();
        System.out.println("  Each seed re-runs the whole study: six problems, four algorithms,");
        System.out.println("  eighteen metrics, every figure measured on that seed's held-out half.");
        System.out.println();

        List<Problem> problems = Main.buildProblems();

        // problem -> algorithm -> figures across seeds
        Map<String, Map<String, Series>> collected = new LinkedHashMap<>();
        // problem -> per-seed winner
        Map<String, List<String>> winnerBySeed = new LinkedHashMap<>();
        // problem -> scheme -> wins per algorithm, across the seeds
        Map<String, SchemeTally> schemeTallies = new LinkedHashMap<>();
        // the algorithm order used to index every tally
        List<String> algorithmOrder = new ArrayList<>();

        for (int i = 0; i < seedCount; i++) {
            long seed = BASE_SEED + i;
            long seedStart = System.currentTimeMillis();

            Main.RunOutcome outcome = Main.runOnce(problems, seed, false);

            for (Map.Entry<String, Map<String, List<MetricsResult>>> entry
                    : outcome.everything.entrySet()) {
                String problemName = entry.getKey();
                Map<String, List<MetricsResult>> perAlgorithm = entry.getValue();
                Map<String, Double> scores = Main.weightedScoresFor(perAlgorithm);
                Map<String, AlgorithmResult> predictions = outcome.allPredictions.get(problemName);

                Map<String, Series> series =
                        collected.computeIfAbsent(problemName, k -> new LinkedHashMap<>());

                String winner = null;
                double best = -Double.MAX_VALUE;
                for (String algorithm : perAlgorithm.keySet()) {
                    Series s = series.computeIfAbsent(algorithm, k -> new Series());
                    double r2 = predictions.get(algorithm).getR2Score();
                    s.r2.add(r2);

                    boolean eligible = r2 > Main.gateThreshold();
                    if (!eligible) {
                        s.gated++;
                        // An ineligible algorithm still has a score; it simply
                        // cannot win. Recording it keeps the series complete so
                        // the paired test has a value for every seed.
                        s.score.add(scores.get(algorithm));
                        continue;
                    }
                    double score = scores.get(algorithm);
                    s.score.add(score);
                    if (score > best) {
                        best = score;
                        winner = algorithm;
                    }
                }
                series.get(winner == null ? perAlgorithm.keySet().iterator().next() : winner).wins++;
                winnerBySeed.computeIfAbsent(problemName, k -> new ArrayList<>())
                        .add(winner == null ? "none" : winner);

                // Same seed, same measurements, scored under every weighting
                List<String> names = new ArrayList<>(perAlgorithm.keySet());
                if (algorithmOrder.isEmpty()) {
                    algorithmOrder.addAll(names);
                }
                double[][] matrix = Main.normalisedMatrix(perAlgorithm, names);
                SchemeTally tally =
                        schemeTallies.computeIfAbsent(problemName, k -> new SchemeTally());
                for (String scheme : WeightingScheme.NAMES) {
                    String schemeWinner = Main.winnerUnder(scheme, matrix, names, predictions);
                    int[] counts = tally.winsByScheme.computeIfAbsent(
                            scheme, k -> new int[algorithmOrder.size()]);
                    int index = algorithmOrder.indexOf(schemeWinner);
                    if (index >= 0) {
                        counts[index]++;
                    }
                }
            }

            System.out.printf("  seed %4d done (%d of %d) in %5.1f s%n",
                    seed, i + 1, seedCount,
                    (System.currentTimeMillis() - seedStart) / 1000.0);
        }

        report(collected, winnerBySeed, seedCount);
        reportCrossed(schemeTallies, algorithmOrder, seedCount);

        System.out.println();
        System.out.printf("  Total time: %.1f minutes%n",
                (System.currentTimeMillis() - started) / 60000.0);
    }

    private static void report(Map<String, Map<String, Series>> collected,
                              Map<String, List<String>> winnerBySeed,
                              int seedCount) {

        System.out.println();
        System.out.println(repeat('=', 96));
        System.out.println("  HELD-OUT R2 ACROSS " + seedCount + " SPLITS");
        System.out.println(repeat('=', 96));
        System.out.println();
        System.out.println("  Reported as mean +/- standard deviation, then the range. A wide range");
        System.out.println("  means the single-split figure quoted in Chapter 5 could have landed");
        System.out.println("  anywhere inside it.");
        System.out.println();

        for (Map.Entry<String, Map<String, Series>> problem : collected.entrySet()) {
            System.out.println("  " + problem.getKey());
            System.out.printf("    %-22s %16s %20s %11s%n",
                    "Algorithm", "mean R2 +/- sd", "range", "gated");
            for (Map.Entry<String, Series> algorithm : problem.getValue().entrySet()) {
                double[] v = toArray(algorithm.getValue().r2);
                System.out.printf("    %-22s %8.4f +/- %.4f   [%7.4f, %7.4f] %6d/%d%n",
                        algorithm.getKey(), mean(v), sd(v), min(v), max(v),
                        algorithm.getValue().gated, seedCount);
            }
            System.out.println();
        }

        System.out.println(repeat('=', 96));
        System.out.println("  WHO WINS, AND IS THE WIN REAL?");
        System.out.println(repeat('=', 96));
        System.out.println();
        System.out.println("  Win count is how many of the " + seedCount + " splits each algorithm took.");
        System.out.println("  The test is a paired t-test on the per-seed difference in weighted score");
        System.out.println("  between the two leading algorithms: both met the same " + seedCount + " partitions,");
        System.out.println("  so pairing removes the split itself from the comparison. A confidence");
        System.out.println("  interval that straddles zero means the two are level, whatever a single");
        System.out.println("  split happened to show.");
        System.out.println();

        int settled = 0;
        int level = 0;
        List<String> verdicts = new ArrayList<>();

        for (Map.Entry<String, Map<String, Series>> problem : collected.entrySet()) {
            String problemName = problem.getKey();
            Map<String, Series> series = problem.getValue();

            System.out.println("  " + problemName);
            List<String> counts = new ArrayList<>();
            for (Map.Entry<String, Series> e : series.entrySet()) {
                if (e.getValue().wins > 0) {
                    counts.add(String.format("%s %d/%d", shortName(e.getKey()),
                            e.getValue().wins, seedCount));
                }
            }
            System.out.println("    splits won:   " + String.join(",  ", counts));

            // The two leading algorithms by mean weighted score, among those that
            // ever cleared the gate. Comparing a gated algorithm's score would
            // test a number that is never allowed to win.
            List<Map.Entry<String, Series>> eligible = new ArrayList<>();
            for (Map.Entry<String, Series> e : series.entrySet()) {
                if (e.getValue().gated < seedCount) {
                    eligible.add(e);
                }
            }
            eligible.sort((a, b) -> Double.compare(
                    mean(toArray(b.getValue().score)), mean(toArray(a.getValue().score))));

            if (eligible.size() < 2) {
                System.out.println("    verdict:      only one algorithm ever clears the gate");
                System.out.println();
                continue;
            }

            Map.Entry<String, Series> first = eligible.get(0);
            Map.Entry<String, Series> second = eligible.get(1);
            double[] a = toArray(first.getValue().score);
            double[] b = toArray(second.getValue().score);

            double[] difference = new double[a.length];
            for (int i = 0; i < a.length; i++) {
                difference[i] = a[i] - b[i];
            }
            double meanDifference = mean(difference);
            double standardError = sd(difference) / Math.sqrt(difference.length);
            int df = difference.length - 1;
            double t = standardError == 0 ? 0 : meanDifference / standardError;
            double p = MetricsCalculator.twoTailedPValue(t, df);
            double critical = criticalT(df);
            double half = critical * standardError;
            double low = meanDifference - half;
            double high = meanDifference + half;
            boolean real = p < ALPHA && low * high > 0;

            System.out.printf("    leading two:  %s (%.4f) vs %s (%.4f)%n",
                    shortName(first.getKey()), mean(a), shortName(second.getKey()), mean(b));
            double wilcoxonP = wilcoxonSignedRankP(difference);
            System.out.printf("    difference:   %+.4f, 95%% CI [%+.4f, %+.4f], t = %.3f, df = %d, p = %.4f%n",
                    meanDifference, low, high, t, df, p);
            System.out.printf("    Wilcoxon:     signed-rank (exact, n = %d), p = %.4f  -> %s%n",
                    difference.length, wilcoxonP,
                    (wilcoxonP < ALPHA) == (p < ALPHA)
                            ? "AGREES with the t-test"
                            : "DISAGREES with the t-test");

            if (real) {
                settled++;
                System.out.printf("    verdict:      SETTLED - %s really is ahead%n",
                        shortName(first.getKey()));
                verdicts.add(String.format("%-32s SETTLED  %s", truncate(problemName, 31),
                        shortName(first.getKey())));
            } else {
                level++;
                System.out.println("    verdict:      LEVEL - the interval includes zero, so the two");
                System.out.println("                  cannot be separated on this evidence");
                verdicts.add(String.format("%-32s LEVEL    %s and %s", truncate(problemName, 31),
                        shortName(first.getKey()), shortName(second.getKey())));
            }
            System.out.println();
        }

        System.out.println(repeat('=', 96));
        System.out.println("  WHAT THE REPEATED SPLITS SETTLE");
        System.out.println(repeat('=', 96));
        System.out.println();
        for (String verdict : verdicts) {
            System.out.println("  " + verdict);
        }
        System.out.println();
        System.out.printf("  %d of %d problems are settled; %d are level.%n",
                settled, settled + level, level);
        System.out.println();
        System.out.println("  A problem reported LEVEL is not a failed measurement. It is the finding");
        System.out.println("  that two algorithms perform alike on that problem, and that the winner");
        System.out.println("  named from a single split was an artefact of which records fell where.");
    }

    /**
     * The two checks crossed: every seed scored under every weighting.
     *
     * A problem is only safe to assert when the same algorithm wins the
     * majority of splits under all seven weightings. Anything less means one of
     * the two arbitrary choices in the design - how the data was divided, or how
     * the metrics were weighed - is carrying the verdict.
     */
    private static void reportCrossed(Map<String, SchemeTally> tallies,
                                      List<String> algorithmOrder,
                                      int seedCount) {
        System.out.println();
        System.out.println(repeat('=', 96));
        System.out.println("  BOTH CHECKS CROSSED: " + seedCount + " SPLITS x "
                + WeightingScheme.NAMES.length + " WEIGHTINGS");
        System.out.println(repeat('=', 96));
        System.out.println();
        System.out.println("  Each cell is the algorithm that won the most of the " + seedCount
                + " splits under that");
        System.out.println("  weighting, with its count. A star marks a cell where the leader took");
        System.out.println("  the most splits but not a majority of them. A verdict is asserted only");
        System.out.println("  where one algorithm takes a clear majority under every weighting.");
        System.out.println();

        System.out.printf("  %-30s", "Problem");
        for (String scheme : WeightingScheme.NAMES) {
            System.out.printf("%-13s", truncate(scheme, 12));
        }
        System.out.println(" verdict");

        int robust = 0;
        List<String> lines = new ArrayList<>();
        for (Map.Entry<String, SchemeTally> problem : tallies.entrySet()) {
            StringBuilder row =
                    new StringBuilder(String.format("  %-30s", truncate(problem.getKey(), 29)));
            Set<String> leaders = new LinkedHashSet<>();
            int schemesWithoutMajority = 0;

            for (String scheme : WeightingScheme.NAMES) {
                int[] counts = problem.getValue().winsByScheme.get(scheme);
                int bestIndex = 0;
                for (int i = 1; i < counts.length; i++) {
                    if (counts[i] > counts[bestIndex]) {
                        bestIndex = i;
                    }
                }
                String name = compactName(algorithmOrder.get(bestIndex));
                boolean majority = counts[bestIndex] * 2 > seedCount;
                if (!majority) {
                    schemesWithoutMajority++;
                }
                leaders.add(name);
                row.append(String.format("%-13s",
                        name + " " + counts[bestIndex] + "/" + seedCount + (majority ? "" : "*")));
            }

            boolean sameLeader = leaders.size() == 1;
            boolean clean = sameLeader && schemesWithoutMajority == 0;
            if (clean) {
                robust++;
                row.append(" ROBUST");
                lines.add(String.format("  %-32s ROBUST      %s leads under all %d weightings,"
                        + " on a majority of splits every time",
                        truncate(problem.getKey(), 31), leaders.iterator().next(),
                        WeightingScheme.NAMES.length));
            } else {
                row.append(" NOT ROBUST");
                List<String> reasons = new ArrayList<>();
                if (!sameLeader) {
                    reasons.add("the weighting changes the leader (" + String.join("/", leaders) + ")");
                }
                if (schemesWithoutMajority > 0) {
                    reasons.add("no majority of splits under " + schemesWithoutMajority
                            + " of " + WeightingScheme.NAMES.length + " weightings");
                }
                lines.add(String.format("  %-32s NOT ROBUST  %s",
                        truncate(problem.getKey(), 31), String.join("; ", reasons)));
            }
            System.out.println(row);
        }

        System.out.println();
        System.out.println(repeat('-', 96));
        for (String line : lines) {
            System.out.println(line);
        }
        System.out.println(repeat('-', 96));
        System.out.println();
        System.out.printf("  %d of %d problems survive both checks.%n", robust, tallies.size());
        System.out.println();
        System.out.println("  These are the only verdicts this study should state as findings. The");
        System.out.println("  rest are reported as level: two algorithms that cannot be separated");
        System.out.println("  once the arbitrary choices in the design are varied.");
    }


    /**
     * Wilcoxon signed-rank test on paired differences, two-tailed.
     *
     * The t-test assumes the differences are roughly normal. With twenty
     * observations that cannot be verified with confidence, so a reviewer may
     * reasonably prefer a test that makes no such assumption. Wilcoxon uses
     * only the RANKS of the absolute differences, so distribution shape does
     * not enter. It has less power than the t-test when normality does hold,
     * which is why both are reported rather than one replacing the other.
     *
     * Zero differences are discarded (Wilcoxon's own convention) and tied
     * ranks receive their average rank. The exact null distribution is
     * enumerated for n <= 20, which covers this study; beyond that a normal
     * approximation with continuity correction is used.
     */
    private static double wilcoxonSignedRankP(double[] differences) {
        List<Double> nonZero = new ArrayList<>();
        for (double d : differences) {
            if (d != 0.0) {
                nonZero.add(d);
            }
        }
        int n = nonZero.size();
        if (n < 1) {
            return 1.0;
        }

        // Rank the absolute differences, averaging ties
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, Comparator.comparingDouble(i -> Math.abs(nonZero.get(i))));
        double[] rank = new double[n];
        int i = 0;
        while (i < n) {
            int j = i;
            while (j + 1 < n && Math.abs(nonZero.get(order[j + 1]))
                    == Math.abs(nonZero.get(order[i]))) {
                j++;
            }
            double averageRank = (i + j + 2) / 2.0;   // ranks are 1-based
            for (int k = i; k <= j; k++) {
                rank[order[k]] = averageRank;
            }
            i = j + 1;
        }

        double wPlus = 0;
        for (int k = 0; k < n; k++) {
            if (nonZero.get(k) > 0) {
                wPlus += rank[k];
            }
        }
        double total = n * (n + 1) / 2.0;
        double wMin = Math.min(wPlus, total - wPlus);

        if (n <= 20) {
            // Exact: enumerate every assignment of signs over 2^n outcomes
            long outcomes = 1L << n;
            long atOrBelow = 0;
            for (long mask = 0; mask < outcomes; mask++) {
                double sum = 0;
                for (int k = 0; k < n; k++) {
                    if ((mask & (1L << k)) != 0) {
                        sum += rank[k];
                    }
                }
                if (Math.min(sum, total - sum) <= wMin) {
                    atOrBelow++;
                }
            }
            return Math.min(1.0, (double) atOrBelow / outcomes);
        }

        double mean = total / 2.0;
        double sd = Math.sqrt(n * (n + 1) * (2.0 * n + 1) / 24.0);
        double z = (Math.abs(wPlus - mean) - 0.5) / sd;
        return Math.max(0.0, Math.min(1.0, 2 * (1 - normalCdf(z))));
    }

    /** Standard normal CDF via the error function (Abramowitz & Stegun 7.1.26). */
    private static double normalCdf(double z) {
        double t = 1.0 / (1.0 + 0.2316419 * Math.abs(z));
        double d = 0.3989422804014327 * Math.exp(-z * z / 2.0);
        double p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
                + t * (-1.821255978 + t * 1.330274429))));
        return z > 0 ? 1.0 - p : p;
    }

    // ---- helpers ----

    /**
     * Two-tailed critical t at alpha = 0.05, found by bisection on the same
     * distribution the p-value uses, so the interval and the test agree.
     */
    private static double criticalT(int df) {
        double low = 0;
        double high = 100;
        for (int i = 0; i < 200; i++) {
            double mid = (low + high) / 2;
            if (MetricsCalculator.twoTailedPValue(mid, df) > ALPHA) {
                low = mid;
            } else {
                high = mid;
            }
        }
        return (low + high) / 2;
    }

    private static double[] toArray(List<Double> values) {
        double[] out = new double[values.size()];
        for (int i = 0; i < out.length; i++) {
            out[i] = values.get(i);
        }
        return out;
    }

    private static double mean(double[] v) {
        double total = 0;
        for (double x : v) {
            total += x;
        }
        return v.length == 0 ? 0 : total / v.length;
    }

    /** Sample standard deviation: n-1, since these seeds are a sample of splits. */
    private static double sd(double[] v) {
        if (v.length < 2) {
            return 0;
        }
        double m = mean(v);
        double sum = 0;
        for (double x : v) {
            sum += (x - m) * (x - m);
        }
        return Math.sqrt(sum / (v.length - 1));
    }

    private static double min(double[] v) {
        double out = Double.MAX_VALUE;
        for (double x : v) {
            out = Math.min(out, x);
        }
        return v.length == 0 ? 0 : out;
    }

    private static double max(double[] v) {
        double out = -Double.MAX_VALUE;
        for (double x : v) {
            out = Math.max(out, x);
        }
        return v.length == 0 ? 0 : out;
    }

    /** Four-character labels, so a seven-column table fits a terminal. */
    private static String compactName(String name) {
        if (name == null) {
            return "none";
        }
        if (name.startsWith("Lookahead")) {
            return "Look";
        }
        if (name.startsWith("Selective")) {
            return "SSD";
        }
        if (name.startsWith("Quiet")) {
            return "Quiet";
        }
        if (name.startsWith("ReST")) {
            return "ReST";
        }
        return name;
    }

    private static String shortName(String name) {
        if (name == null) {
            return "none";
        }
        if (name.startsWith("Lookahead")) {
            return "Lookahead";
        }
        if (name.startsWith("Selective")) {
            return "SSD";
        }
        return name;
    }

    private static String truncate(String value, int maxLength) {
        return value.length() <= maxLength ? value : value.substring(0, maxLength - 1) + "~";
    }

    private static String repeat(char c, int count) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < count; i++) {
            out.append(c);
        }
        return out.toString();
    }
}
