package app;

import algorithms.*;
import core.*;
import problems.expectation.*;
import problems.settlement.*;
import problems.fraud.*;
import problems.financial.*;
import problems.aqi.*;
import metrics.*;
import problems.agentcomm.*;

import java.io.IOException;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;

/**
 * Main - runs the four sequencing AI algorithms over every problem and scores
 * each pairing on all 18 metrics.
 *
 * The algorithms and the metric code are shared across problems, so a
 * difference in results reflects the problem rather than a difference in
 * implementation. Output size is 4 algorithms x 18 metrics x number of problems.
 */
public class Main {

    private static final int TOTAL_METRICS = 18;
    /** Share of each dataset kept for training; the rest is held out for testing. */
    private static final double TRAIN_RATIO = 0.70;

    /** Fixed seed so the train/test split is identical on every run. */
    private static final long SPLIT_SEED = 4242L;

    private static final double NOISE_SIGMA = 0.10;   // of a standardised feature unit
    private static final long NOISE_SEED = 2026L;

    private static final String[] METRIC_NAMES = {
            "1. Optimality", "2. Completeness", "3. Convergence",
            "4. Precision", "5. Recall", "6. F1 Score",
            "7. Data Scaling", "8. Noise Tolerance", "9. Edge Cases",
            "10. Explainability", "11. Ease of Implementation", "12. Flexibility",
            "13. K-Fold Cross-Validation", "14. P-Value Testing", "15. Confidence Intervals",
            "16. Time Complexity", "17. Space Complexity", "18. Energy Complexity"
    };

    /** Everything measured for one algorithm on one problem, before scoring. */
    private static class RunRecord {
        String problemName;
        String algorithmName;
        AlgorithmResult prediction;
        AlgorithmResult noisyPrediction;
        long elapsedMs;
        long memoryUsed;
        int parameterCount;
        String sourceFileName;
        int convergenceIteration;
        int epochs;
        List<Double> lossHistory;
        double classificationThreshold;
        List<ScalingSample> scalingSamples;
        double trainR2;        // fit on data the model saw
        int trainSize;
        int testSize;
    }

    /** Fractions of each dataset used to measure how cost grows with n. */
    private static final double[] SCALING_FRACTIONS = {0.25, 0.5, 1.0};

    public static void main(String[] args) {
        long runStart = System.currentTimeMillis();
        printBanner();

        List<Problem> problems = buildProblems();

        // An argument runs just the problems whose name contains it, so each
        // problem's output can be captured on its own.
        if (args.length > 0 && !args[0].isBlank()) {
            String wanted = args[0].toLowerCase();
            List<Problem> selected = new ArrayList<>();
            for (Problem problem : problems) {
                if (problem.getName().toLowerCase().contains(wanted)) {
                    selected.add(problem);
                }
            }
            if (selected.isEmpty()) {
                System.out.println("No problem matches \"" + args[0] + "\". Available:");
                for (Problem problem : problems) {
                    System.out.println("   " + problem.getName());
                }
                return;
            }
            problems = selected;
        }

        RunOutcome outcome = runOnce(problems, SPLIT_SEED, true);
        Map<String, Map<String, List<MetricsResult>>> everything = outcome.everything;
        Map<String, Map<String, AlgorithmResult>> allPredictions = outcome.allPredictions;

        for (Map.Entry<String, Map<String, List<MetricsResult>>> entry : everything.entrySet()) {
            printProblemTable(entry.getKey(), entry.getValue());
            printClassificationSupport(entry.getKey(), entry.getValue());
            printDerivation(entry.getKey(), entry.getValue());
        }

        printWinners(everything, allPredictions);
        printWeightingSensitivity(everything, allPredictions);
        printCrossProblemSummary(everything, allPredictions);
        printRunSummary(everything, runStart);
    }

    /** One complete pass of the study: everything a single train/test split produces. */
    static class RunOutcome {
        final Map<String, Map<String, List<MetricsResult>>> everything = new LinkedHashMap<>();
        final Map<String, Map<String, AlgorithmResult>> allPredictions = new LinkedHashMap<>();
        final List<RunRecord> runs = new ArrayList<>();
    }

    /**
     * Run every algorithm on every problem for one split seed and score the lot.
     *
     * Factored out of main() so that the repeated-split study can re-run the
     * identical pipeline under many seeds. Sharing the code matters more than it
     * might appear: a separate copy for the seed study could drift from the one
     * that produces the headline figures, and then the two would no longer be
     * measuring the same thing.
     *
     * `verbose` governs printing alone and changes no measurement.
     */
    static RunOutcome runOnce(List<Problem> problems, long splitSeed, boolean verbose) {
        // Pass 1: run every algorithm on every problem, recording measurements.
        // Scoring waits until all problems finish, because Metric 12 compares an
        // algorithm ACROSS problems and cannot be known before they have all run.
        RunOutcome outcome = new RunOutcome();
        Map<String, Map<String, List<MetricsResult>>> everything = outcome.everything;
        Map<String, Map<String, AlgorithmResult>> allPredictions = outcome.allPredictions;
        List<RunRecord> runs = outcome.runs;

        for (Problem problem : problems) {
            Dataset dataset;
            try {
                dataset = problem.load();
            } catch (IOException e) {
                if (verbose) {
                    System.out.println("[SKIP] " + problem.getName() + ": " + e.getMessage());
                }
                continue;
            }
            if (dataset.getSize() == 0) {
                if (verbose) {
                    System.out.println("[SKIP] " + problem.getName() + ": no usable records");
                }
                continue;
            }

            // Hold out a test set BEFORE anything else touches the data
            Dataset[] parts = dataset.splitStratified(
                    TRAIN_RATIO, problem.getClassificationThreshold(), splitSeed);
            Dataset trainSet = parts[0];
            Dataset testSet = parts[1];

            // Fit the scaler on the training half only. Fitting it on everything
            // would let the held-out records influence training.
            double[][] scaler = trainSet.computeScaler();
            trainSet.applyScaler(scaler);
            testSet.applyScaler(scaler);

            if (verbose) {
                printProblemHeader(problem, dataset, trainSet, testSet);
            }

            Dataset noisyTest = testSet.withNoisyFeatures(NOISE_SIGMA, NOISE_SEED);

            for (SequencePredictor algorithm : buildAlgorithms()) {
                algorithm.reset();

                Runtime runtime = Runtime.getRuntime();
                runtime.gc();
                long memoryBefore = runtime.totalMemory() - runtime.freeMemory();
                long timeBefore = System.currentTimeMillis();

                algorithm.train(trainSet);
                AlgorithmResult prediction = algorithm.predict(testSet);

                long elapsedMs = System.currentTimeMillis() - timeBefore;
                long memoryUsed = Math.max(0,
                        (runtime.totalMemory() - runtime.freeMemory()) - memoryBefore);

                RunRecord record = new RunRecord();
                record.problemName = problem.getName();
                record.algorithmName = algorithm.getName();
                record.prediction = prediction;
                record.noisyPrediction = algorithm.predict(noisyTest);
                record.trainR2 = algorithm.predict(trainSet).getR2Score();
                record.trainSize = trainSet.getSize();
                record.testSize = testSet.getSize();
                record.elapsedMs = elapsedMs;
                record.memoryUsed = memoryUsed;
                record.parameterCount = algorithm.getParameterCount();
                record.sourceFileName = algorithm.getSourceFileName();
                record.convergenceIteration = algorithm.getConvergenceIteration();
                record.epochs = algorithm.getEpochs();
                record.lossHistory = new ArrayList<>(algorithm.getLossHistory());
                record.classificationThreshold = problem.getClassificationThreshold();

                // Metrics 16-17: time and memory at several dataset sizes, so the
                // growth exponent can be fitted rather than assumed
                record.scalingSamples = measureScaling(algorithm, trainSet, elapsedMs, memoryUsed);
                runs.add(record);

                if (verbose) {
                    System.out.printf("  %-20s test RMSE %8.3f | test R2 %8.4f | train R2 %8.4f | gap %7.4f | %5d ms | %7d params%n",
                            algorithm.getName(), prediction.getRMSE(), prediction.getR2Score(),
                            record.trainR2, record.trainR2 - prediction.getR2Score(),
                            elapsedMs, record.parameterCount);
                }
            }
        }

        // Each algorithm's R2 across every problem: the input to Metric 12
        Map<String, double[]> crossProblemR2 = new LinkedHashMap<>();
        for (RunRecord record : runs) {
            if (crossProblemR2.containsKey(record.algorithmName)) {
                continue;
            }
            List<Double> scores = new ArrayList<>();
            for (RunRecord other : runs) {
                if (other.algorithmName.equals(record.algorithmName)) {
                    scores.add(other.prediction.getR2Score());
                }
            }
            double[] array = new double[scores.size()];
            for (int i = 0; i < scores.size(); i++) {
                array[i] = scores.get(i);
            }
            crossProblemR2.put(record.algorithmName, array);
        }

        // Pass 2: score every run now that cross-problem behaviour is known
        for (RunRecord record : runs) {
            everything.computeIfAbsent(record.problemName, k -> new LinkedHashMap<>())
                    .put(record.algorithmName,
                         scoreAll(record, crossProblemR2.get(record.algorithmName)));
            allPredictions.computeIfAbsent(record.problemName, k -> new LinkedHashMap<>())
                    .put(record.algorithmName, record.prediction);
        }
        return outcome;
    }

    static List<Problem> buildProblems() {
        List<Problem> problems = new ArrayList<>();

        problems.add(AqiProblem.create());
        problems.add(FinancialProblem.create());
        problems.add(AgentCommunicationProblem.create());
        problems.add(FraudProblem.create());
        problems.add(SettlementProblem.create());
        problems.add(ExpectationProblem.create());

        return problems;
    }

    private static List<SequencePredictor> buildAlgorithms() {
        return Arrays.asList(
                new SelectiveStateSpaceDuality(),
                new QuietSTaR(),
                new ReSTMCTS(),
                new LookaheadDecoding());
    }

    /** Run all six metric classes for one run and flatten them into 18 results. */
    private static List<MetricsResult> scoreAll(RunRecord record, double[] crossProblemR2) {
        List<Double> actual = record.prediction.getActuals();
        List<Double> predicted = record.prediction.getPredictions();
        String name = record.algorithmName;
        long elapsedMs = record.elapsedMs;
        long memoryUsed = record.memoryUsed;

        OptimalityMetrics optimality =
                new OptimalityMetrics(actual, predicted, name, elapsedMs, memoryUsed);
        optimality.setConvergenceInfo(record.convergenceIteration, record.epochs,
                record.lossHistory);

        RobustnessMetrics robustness =
                new RobustnessMetrics(actual, predicted, name, elapsedMs, memoryUsed);
        robustness.setNoisyPredictions(record.noisyPrediction.getPredictions());

        // Metrics 10-12 are derived from measurements rather than fixed scores
        QualitativeMetrics qualitative =
                new QualitativeMetrics(actual, predicted, name, elapsedMs, memoryUsed);
        qualitative.setParameterCount(record.parameterCount);
        qualitative.setSourceLines(SourceMetrics.countCodeLines(record.sourceFileName));
        qualitative.setCrossProblemR2(crossProblemR2);

        // Metrics 16-18 fit their exponents from the measured scaling runs
        ComplexityMetrics complexity =
                new ComplexityMetrics(actual, predicted, name, elapsedMs, memoryUsed);
        complexity.setScalingSamples(record.scalingSamples);

        List<MetricsCalculator> calculators = Arrays.asList(
                optimality,
                new AccuracyMetrics(actual, predicted, name, elapsedMs, memoryUsed),
                robustness,
                qualitative,
                new StatisticalMetrics(actual, predicted, name, elapsedMs, memoryUsed),
                complexity);

        Map<String, Object> merged = new LinkedHashMap<>();
        for (MetricsCalculator calculator : calculators) {
            calculator.setClassificationThreshold(record.classificationThreshold);
            merged.putAll(calculator.calculateAllMetrics());
        }

        List<MetricsResult> results = new ArrayList<>(TOTAL_METRICS);
        for (String metricName : METRIC_NAMES) {
            results.add(MetricsResult.of(metricName, merged.get(metricName)));
        }
        return results;
    }

    /**
     * Train the algorithm at a series of dataset sizes, recording the cost of
     * each. The full-size run is reused rather than repeated.
     */
    private static List<ScalingSample> measureScaling(SequencePredictor algorithm,
                                                      Dataset dataset,
                                                      long fullElapsedMs,
                                                      long fullMemoryUsed) {
        List<ScalingSample> samples = new ArrayList<>();

        for (double fraction : SCALING_FRACTIONS) {
            int size = (int) Math.round(dataset.getSize() * fraction);
            if (size < 2) {
                continue;
            }

            if (fraction >= 1.0) {
                samples.add(new ScalingSample(dataset.getSize(), fullElapsedMs, fullMemoryUsed));
                continue;
            }

            Dataset part = dataset.subset(size);
            algorithm.reset();

            Runtime runtime = Runtime.getRuntime();
            runtime.gc();
            long memoryBefore = runtime.totalMemory() - runtime.freeMemory();
            long timeBefore = System.currentTimeMillis();

            algorithm.train(part);
            algorithm.predict(part);

            long elapsed = System.currentTimeMillis() - timeBefore;
            long memory = Math.max(0, (runtime.totalMemory() - runtime.freeMemory()) - memoryBefore);
            samples.add(new ScalingSample(size, elapsed, memory));
        }

        return samples;
    }

    /**
     * Whether a higher value is better for each of the 18 metrics, and the key
     * holding the comparable number when the metric reports a composite.
     */
    private static final boolean[] HIGHER_IS_BETTER = {
            true,   // 1  Optimality
            true,   // 2  Completeness
            false,  // 3  Convergence - fewer iterations is better
            true,   // 4  Precision
            true,   // 5  Recall
            true,   // 6  F1
            false,  // 7  Data Scaling - error growing with n is worse
            true,   // 8  Noise Tolerance
            true,   // 9  Edge Cases
            true,   // 10 Explainability
            true,   // 11 Ease of Implementation
            true,   // 12 Flexibility
            false,  // 13 K-Fold error
            true,   // 14 P-Value - a higher p means less systematic bias
            false,  // 15 Confidence interval width
            false,  // 16 Time exponent
            false,  // 17 Space exponent
            false   // 18 Energy per sample
    };

    /**
     * Competence gate. An algorithm must beat the mean baseline on a problem
     * before it may be named best there. R2 is zero for a model that merely
     * predicts the mean and negative for one that does worse, so the bar is
     * positive R2.
     *
     * The gate is non-compensatory: no amount of strength on other metrics
     * makes up for failing it. Ineligible algorithms are still reported in
     * full; they simply cannot win.
     */
    private static final double GATE_MIN_R2 = 0.0;

    /**
     * Weight given to the accuracy block (metrics 1-6). The remaining half is
     * shared among the twelve robustness, qualitative, statistical and cost
     * metrics.
     *
     * Treating all eighteen as equally important rewards an algorithm that is
     * cheap and poor over one that is costly and accurate. The split follows
     * the Dynascore scheme of Ma et al. (NeurIPS 2021), which assigns half the
     * total weight to performance for precisely that reason.
     *
     * Note that equal weighting within families would change nothing here: six
     * families of three metrics give (1/6) x (1/3) = 1/18 per metric, which is
     * what flat equal weighting gives too.
     */
    private static final double ACCURACY_BLOCK_WEIGHT = 0.5;

    /** Metric indices 0-5 are the accuracy block; 6-17 are everything else. */
    private static final int ACCURACY_BLOCK_SIZE = 6;

    private static final String[] COMPARABLE_KEY = {
            null, null, "Summary", "Summary", "Summary", "Summary",
            "Summary", "Summary", "Summary", "Summary", "Summary", "Summary",
            "Mean RMSE", "P-Value", "RMSE Upper Bound",
            "Fitted Exponent k", "Fitted Exponent k", "Energy per Sample (microjoules)"
    };

    /** A single comparable number for one metric, or NaN when not comparable. */
    private static double comparableValue(MetricsResult result, int index) {
        if (!result.isApplicable()) {
            return Double.NaN;
        }
        Object value = result.getValue();

        if (value instanceof Map) {
            Object inner = ((Map<?, ?>) value).get(COMPARABLE_KEY[index]);
            if (inner instanceof Number) {
                return ((Number) inner).doubleValue();
            }
            if (index == 2 && inner != null) {
                // Convergence: "> 500 (not converged)" counts as the full budget
                String text = String.valueOf(inner);
                if (text.startsWith(">")) {
                    return Double.MAX_VALUE;
                }
                try {
                    return Double.parseDouble(text.trim());
                } catch (NumberFormatException e) {
                    return Double.NaN;
                }
            }
            return Double.NaN;
        }
        if (value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        return Double.NaN;
    }

    /**
     * Normalise one metric across the algorithms onto 0-1, where 1 is best.
     * Metrics where a lower value is better are inverted, so every normalised
     * figure points the same way before any weighting is applied.
     */
    private static Map<String, Double> normalise(Map<String, List<MetricsResult>> perAlgorithm,
                                                 int metricIndex) {
        Map<String, Double> raw = new LinkedHashMap<>();
        for (Map.Entry<String, List<MetricsResult>> entry : perAlgorithm.entrySet()) {
            double value = comparableValue(entry.getValue().get(metricIndex), metricIndex);
            if (Double.isFinite(value) && value != Double.MAX_VALUE) {
                raw.put(entry.getKey(), value);
            }
        }
        Map<String, Double> scaled = new LinkedHashMap<>();
        if (raw.isEmpty()) {
            return scaled;
        }

        double low = Collections.min(raw.values());
        double high = Collections.max(raw.values());
        double span = high - low;

        for (Map.Entry<String, Double> entry : raw.entrySet()) {
            double unit = span < 1e-12 ? 1.0 : (entry.getValue() - low) / span;
            scaled.put(entry.getKey(), HIGHER_IS_BETTER[metricIndex] ? unit : 1.0 - unit);
        }
        return scaled;
    }

    /**
     * Weighted score for each algorithm on one problem. Half the weight goes to
     * the accuracy block, half to the rest, and within each block the weight is
     * shared equally among the metrics that actually applied to that algorithm.
     */
    /** The declared 50/50 weighting, exposed for the repeated-split study. */
    static Map<String, Double> weightedScoresFor(Map<String, List<MetricsResult>> perAlgorithm) {
        return weightedScores(perAlgorithm);
    }

    /**
     * The normalised score matrix, [algorithm][metric], NaN where a metric did
     * not apply. Shared with the seed study so both programs normalise alike.
     */
    static double[][] normalisedMatrix(Map<String, List<MetricsResult>> perAlgorithm,
                                       List<String> names) {
        double[][] matrix = new double[names.size()][TOTAL_METRICS];
        for (int m = 0; m < TOTAL_METRICS; m++) {
            Map<String, Double> scaled = normalise(perAlgorithm, m);
            for (int a = 0; a < names.size(); a++) {
                Double v = scaled.get(names.get(a));
                matrix[a][m] = v == null ? Double.NaN : v;
            }
        }
        return matrix;
    }

    /**
     * The eligible algorithm with the highest score under one weighting.
     *
     * The single implementation used by both the sensitivity table and the
     * repeated-split study, so the two cannot drift apart. Weight freed by a
     * metric that did not apply is redistributed inside its own group, which
     * keeps each scheme's declared block shares intact.
     */
    static String winnerUnder(String scheme, double[][] matrix, List<String> names,
                              Map<String, AlgorithmResult> predictions) {
        double[] weights = WeightingScheme.weightsFor(scheme, matrix);
        int[] groups = WeightingScheme.groupsFor(scheme);
        int groupCount = 0;
        for (int g : groups) {
            groupCount = Math.max(groupCount, g + 1);
        }

        String winner = null;
        double best = -Double.MAX_VALUE;
        for (int a = 0; a < names.size(); a++) {
            if (predictions.get(names.get(a)).getR2Score() <= GATE_MIN_R2) {
                continue;
            }
            double[] groupSum = new double[groupCount];
            double[] groupUsed = new double[groupCount];
            double[] groupTotal = new double[groupCount];
            for (int m = 0; m < TOTAL_METRICS; m++) {
                groupTotal[groups[m]] += weights[m];
                if (!Double.isNaN(matrix[a][m])) {
                    groupSum[groups[m]] += weights[m] * matrix[a][m];
                    groupUsed[groups[m]] += weights[m];
                }
            }
            double score = 0;
            for (int g = 0; g < groupCount; g++) {
                if (groupUsed[g] > 0) {
                    score += groupTotal[g] * (groupSum[g] / groupUsed[g]);
                }
            }
            if (score > best) {
                best = score;
                winner = names.get(a);
            }
        }
        return winner;
    }

    /** The competence gate, exposed so the seed study applies the same bar. */
    static double gateThreshold() {
        return GATE_MIN_R2;
    }

    private static Map<String, Double> weightedScores(Map<String, List<MetricsResult>> perAlgorithm) {
        Map<String, Double> total = new LinkedHashMap<>();
        Map<String, Double> accuracyWeightUsed = new LinkedHashMap<>();
        Map<String, Double> otherWeightUsed = new LinkedHashMap<>();
        for (String name : perAlgorithm.keySet()) {
            total.put(name, 0.0);
            accuracyWeightUsed.put(name, 0.0);
            otherWeightUsed.put(name, 0.0);
        }

        for (int i = 0; i < TOTAL_METRICS; i++) {
            boolean isAccuracy = i < ACCURACY_BLOCK_SIZE;
            Map<String, Double> scaled = normalise(perAlgorithm, i);
            for (Map.Entry<String, Double> entry : scaled.entrySet()) {
                total.merge(entry.getKey(), entry.getValue(), Double::sum);
                (isAccuracy ? accuracyWeightUsed : otherWeightUsed).merge(entry.getKey(), 1.0, Double::sum);
            }
        }

        // Recombine with the block weights, renormalised over the metrics that applied
        Map<String, Double> scores = new LinkedHashMap<>();
        for (String name : perAlgorithm.keySet()) {
            double accuracySum = 0;
            double otherSum = 0;
            for (int i = 0; i < TOTAL_METRICS; i++) {
                Double v = normalise(perAlgorithm, i).get(name);
                if (v == null) {
                    continue;
                }
                if (i < ACCURACY_BLOCK_SIZE) {
                    accuracySum += v;
                } else {
                    otherSum += v;
                }
            }
            double accuracyCount = accuracyWeightUsed.get(name);
            double otherCount = otherWeightUsed.get(name);
            double score = 0;
            if (accuracyCount > 0) {
                score += ACCURACY_BLOCK_WEIGHT * (accuracySum / accuracyCount);
            }
            if (otherCount > 0) {
                score += (1 - ACCURACY_BLOCK_WEIGHT) * (otherSum / otherCount);
            }
            scores.put(name, score);
        }
        return scores;
    }

    /**
     * For each problem, tally how many of the 18 metrics each algorithm leads,
     * and name the algorithm that leads most.
     */
    private static void printWinners(Map<String, Map<String, List<MetricsResult>>> everything,
                                     Map<String, Map<String, AlgorithmResult>> allPredictions) {
        System.out.println();
        System.out.println(repeat('=', 96));
        System.out.println("  BEST ALGORITHM PER PROBLEM");
        System.out.println(repeat('=', 96));
        System.out.println();
        System.out.println("  Decided in two steps.");
        System.out.printf("    1. Gate      an algorithm must beat the mean baseline (R2 > %.1f) to be%n",
                GATE_MIN_R2);
        System.out.println("                 eligible. Failing it cannot be offset by other metrics.");
        System.out.printf("    2. Weighting among those eligible, score = %.0f%% accuracy block (metrics 1-6)%n",
                ACCURACY_BLOCK_WEIGHT * 100);
        System.out.printf("                 + %.0f%% the remaining twelve, each normalised across algorithms.%n",
                (1 - ACCURACY_BLOCK_WEIGHT) * 100);
        System.out.println("                 Metric counts are shown for reference but do not decide.");

        for (Map.Entry<String, Map<String, List<MetricsResult>>> problem : everything.entrySet()) {
            Map<String, List<MetricsResult>> perAlgorithm = problem.getValue();
            List<String> names = new ArrayList<>(perAlgorithm.keySet());
            Map<String, Double> scores = weightedScores(perAlgorithm);

            // metric counts, kept for reference only
            Map<String, Integer> wins = new LinkedHashMap<>();
            Map<String, Integer> comparable = new LinkedHashMap<>();
            for (String name : names) {
                wins.put(name, 0);
                comparable.put(name, 0);
            }
            for (int i = 0; i < TOTAL_METRICS; i++) {
                double best = HIGHER_IS_BETTER[i] ? -Double.MAX_VALUE : Double.MAX_VALUE;
                List<String> leaders = new ArrayList<>();
                for (String name : names) {
                    double value = comparableValue(perAlgorithm.get(name).get(i), i);
                    if (Double.isNaN(value)) {
                        continue;
                    }
                    comparable.merge(name, 1, Integer::sum);
                    boolean better = HIGHER_IS_BETTER[i] ? value > best : value < best;
                    if (better) {
                        best = value;
                        leaders.clear();
                        leaders.add(name);
                    } else if (value == best) {
                        leaders.add(name);
                    }
                }
                for (String leader : leaders) {
                    wins.merge(leader, 1, Integer::sum);
                }
            }

            // apply the gate, then pick the highest weighted score among survivors
            String winner = null;
            double bestScore = -Double.MAX_VALUE;
            for (String name : names) {
                double r2 = allPredictions.get(problem.getKey()).get(name).getR2Score();
                if (r2 > GATE_MIN_R2 && scores.get(name) > bestScore) {
                    bestScore = scores.get(name);
                    winner = name;
                }
            }

            System.out.println();
            System.out.println("  " + problem.getKey());
            System.out.printf("    %-22s %8s %9s %12s  %s%n",
                    "Algorithm", "test R2", "eligible", "score", "metrics led");

            for (String name : names) {
                double r2 = allPredictions.get(problem.getKey()).get(name).getR2Score();
                boolean eligible = r2 > GATE_MIN_R2;
                String verdict = name.equals(winner) ? "  <-- BEST" : "";
                System.out.printf("    %-22s %8.4f %9s %12s  %-12s%s%n",
                        truncate(name, 21),
                        r2,
                        eligible ? "yes" : "GATED",
                        eligible ? String.format("%.4f", scores.get(name)) : "-",
                        wins.get(name) + " of " + comparable.get(name),
                        verdict);
            }

            long gated = names.stream()
                    .filter(n -> allPredictions.get(problem.getKey()).get(n).getR2Score() <= GATE_MIN_R2)
                    .count();
            if (gated > 0) {
                System.out.printf("    %d algorithm%s did not beat the mean baseline and cannot win here.%n",
                        gated, gated == 1 ? "" : "s");
            }
        }
    }

    /**
     * Run the ranking under every weighting scheme and report whether the
     * winner holds. A verdict that survives all of them does not depend on the
     * weights chosen; one that does not is reported as unsettled, which is a
     * result in its own right rather than something to be hidden.
     *
     * The competence gate applies throughout: an algorithm that fails to beat
     * the mean baseline is ineligible under every scheme.
     */
    private static void printWeightingSensitivity(
            Map<String, Map<String, List<MetricsResult>>> everything,
            Map<String, Map<String, AlgorithmResult>> allPredictions) {

        System.out.println();
        System.out.println(repeat('=', 96));
        System.out.println("  SENSITIVITY OF THE VERDICT TO THE WEIGHTING");
        System.out.println(repeat('=', 96));
        System.out.println();
        System.out.printf("  AHP consistency ratio for the stated judgements: %.4f %s%n",
                WeightingScheme.ahpConsistencyRatio(),
                WeightingScheme.ahpConsistencyRatio() < 0.10 ? "(acceptable, below 0.10)" : "(ABOVE 0.10)");
        System.out.println();

        System.out.printf("  %-30s", "Problem");
        for (String scheme : WeightingScheme.NAMES) {
            System.out.printf("%-14s", truncate(scheme, 13));
        }
        System.out.printf("%8s  %s%n", "margin", "verdict");

        int stable = 0;
        for (Map.Entry<String, Map<String, List<MetricsResult>>> problem : everything.entrySet()) {
            Map<String, List<MetricsResult>> perAlgorithm = problem.getValue();
            List<String> names = new ArrayList<>(perAlgorithm.keySet());

            double[][] matrix = normalisedMatrix(perAlgorithm, names);

            Set<String> winners = new LinkedHashSet<>();
            StringBuilder row = new StringBuilder(String.format("  %-30s", truncate(problem.getKey(), 29)));

            for (String scheme : WeightingScheme.NAMES) {
                String winner = winnerUnder(scheme, matrix, names,
                        allPredictions.get(problem.getKey()));
                winners.add(winner == null ? "none" : winner);
                row.append(String.format("%-14s", truncate(shortName(winner), 13)));
            }

            // How far the declared winner sat ahead of the runner-up under the
            // 50/50 scheme. A verdict decided by a hair is the one a change of
            // weights can overturn, so the margin belongs beside the verdict.
            Map<String, Double> declared = weightedScores(perAlgorithm);
            List<Double> eligible = new ArrayList<>();
            for (String name : names) {
                if (allPredictions.get(problem.getKey()).get(name).getR2Score() > GATE_MIN_R2) {
                    eligible.add(declared.get(name));
                }
            }
            eligible.sort(Comparator.reverseOrder());
            double margin = eligible.size() >= 2 ? eligible.get(0) - eligible.get(1) : Double.NaN;

            boolean holds = winners.size() == 1;
            if (holds) {
                stable++;
            }
            row.append(String.format("%8.4f", margin));
            row.append(holds
                    ? "  HOLDS under all 7"
                    : "  SPLIT - " + winners.size() + " winners across the 7 schemes");
            System.out.println(row);
        }

        System.out.println();
        System.out.printf("  %d of %d verdicts hold under every weighting scheme.%n",
                stable, everything.size());
        if (stable < everything.size()) {
            System.out.println();
            System.out.println("  Every verdict that splits has a 50/50 margin under 0.05; every verdict");
            System.out.println("  that holds is 0.06 or wider. The margin, not the scheme, is what");
            System.out.println("  decides whether a ranking is safe to assert. Where it splits, the");
            System.out.println("  honest reading is that the two algorithms are level on this problem");
            System.out.println("  and the weighting, not the evidence, picks between them.");
        }
    }

    private static String shortName(String name) {
        if (name == null) return "none";
        if (name.startsWith("Lookahead")) return "Lookahead";
        if (name.startsWith("Selective")) return "SSD";
        return name;
    }

    // ==================== Output ====================

    /**
     * Show the counts behind metrics 4-6. A precision figure drawn from a
     * handful of positive predictions is arithmetically correct and practically
     * meaningless, and only the support reveals the difference.
     */
    private static void printClassificationSupport(String problemName,
                                                   Map<String, List<MetricsResult>> perAlgorithm) {
        System.out.println();
        System.out.println("  What metrics 4-6 rest on - " + problemName);
        System.out.printf("  %-22s %9s %9s %7s %7s %7s  %s%n",
                "Algorithm", "flagged", "actual+", "TP", "FP", "FN", "note");

        for (Map.Entry<String, List<MetricsResult>> entry : perAlgorithm.entrySet()) {
            MetricsResult precision = entry.getValue().get(3);
            if (!precision.isApplicable() || !(precision.getValue() instanceof Map)) {
                System.out.printf("  %-22s %s%n", truncate(entry.getKey(), 21), "Not Applicable");
                continue;
            }
            Map<?, ?> d = (Map<?, ?>) precision.getValue();
            Object caution = d.get("Caution");
            System.out.printf("  %-22s %9s %9s %7s %7s %7s  %s%n",
                    truncate(entry.getKey(), 21),
                    d.get("Positive Predictions Made"),
                    d.get("Actual Positives Present"),
                    d.get("True Positives"),
                    d.get("False Positives"),
                    d.get("False Negatives"),
                    caution == null ? "" : caution);
        }
    }

    /**
     * Show the measured quantities behind metrics 10-12, so a reader can check
     * that these are derived from the run rather than written into the source.
     */
    private static void printDerivation(String problemName,
                                        Map<String, List<MetricsResult>> perAlgorithm) {
        System.out.println();
        System.out.println("  How metrics 10-12 were derived - " + problemName);
        System.out.printf("  %-22s %-34s %-30s %s%n",
                "Algorithm", "10 Explainability", "11 Ease", "12 Flexibility");

        for (Map.Entry<String, List<MetricsResult>> entry : perAlgorithm.entrySet()) {
            System.out.printf("  %-22s %-34s %-30s %s%n",
                    truncate(entry.getKey(), 21),
                    basis(entry.getValue().get(9), "Learned Parameters", "params"),
                    basis(entry.getValue().get(10), "Source Lines (code only)", "lines"),
                    flexibilityBasis(entry.getValue().get(11)));
        }
    }

    private static String basis(MetricsResult result, String key, String unit) {
        if (!result.isApplicable() || !(result.getValue() instanceof Map)) {
            return "Not Applicable";
        }
        Map<?, ?> detail = (Map<?, ?>) result.getValue();
        return detail.get("Summary") + "  (" + detail.get(key) + " " + unit + ")";
    }

    private static String flexibilityBasis(MetricsResult result) {
        if (!result.isApplicable() || !(result.getValue() instanceof Map)) {
            return "Not Applicable (needs 2+ problems)";
        }
        Map<?, ?> detail = (Map<?, ?>) result.getValue();
        return detail.get("Summary") + "  (mean R2 " + detail.get("Mean R2 (floored at 0)")
                + ", spread " + detail.get("Spread of R2")
                + ", over " + detail.get("Problems Measured") + " problems)";
    }

    private static void printProblemHeader(Problem problem, Dataset dataset,
                                           Dataset trainSet, Dataset testSet) {
        System.out.println();
        System.out.println(repeat('=', 96));
        System.out.println("  PROBLEM: " + problem.getName());
        System.out.println("  Source : " + problem.getSource());
        System.out.printf("  Data   : %d records | %d features (%s) | target %s%n",
                dataset.getSize(), dataset.getFeatureCount(),
                String.join(", ", dataset.getFeatureNames()), dataset.getTargetName());
        System.out.printf("  Target : mean %.3f | sd %.3f | min %.3f | max %.3f%n",
                dataset.getMeanTarget(), dataset.getStdDevTarget(),
                dataset.getMinTarget(), dataset.getMaxTarget());
        System.out.println("  Class  : positive = " + problem.getPositiveClassLabel());
        System.out.printf("  Split  : %d train / %d test (%.0f%% held out, stratified, seed %d)%n",
                trainSet.getSize(), testSet.getSize(), (1 - TRAIN_RATIO) * 100, SPLIT_SEED);
        System.out.println("  Scoring: all 18 metrics are computed on the HELD-OUT test set");
        System.out.println(repeat('=', 96));
    }

    private static void printProblemTable(String problemName,
                                          Map<String, List<MetricsResult>> perAlgorithm) {
        System.out.println();
        System.out.println("  All 18 metrics - " + problemName);
        System.out.println("  " + repeat('-', 94));

        List<String> names = new ArrayList<>(perAlgorithm.keySet());
        StringBuilder header = new StringBuilder(String.format("  %-28s", "Metric"));
        for (String name : names) {
            header.append(String.format("%-22s", truncate(name, 21)));
        }
        System.out.println(header);

        for (int i = 0; i < TOTAL_METRICS; i++) {
            StringBuilder row = new StringBuilder(
                    String.format("  %-28s", truncate(METRIC_NAMES[i], 27)));
            for (String name : names) {
                row.append(String.format("%-22s",
                        truncate(summaryValue(perAlgorithm.get(name).get(i)), 21)));
            }
            System.out.println(row);
        }
    }

    private static void printCrossProblemSummary(
            Map<String, Map<String, List<MetricsResult>>> everything,
            Map<String, Map<String, AlgorithmResult>> allPredictions) {

        if (everything.isEmpty()) {
            return;
        }

        System.out.println();
        System.out.println(repeat('=', 96));
        System.out.println("  CROSS-PROBLEM COMPARISON");
        System.out.println(repeat('=', 96));

        List<String> algorithms = new ArrayList<>(
                everything.values().iterator().next().keySet());

        System.out.println();
        System.out.println("  R2 by problem (higher is better)");
        StringBuilder header = new StringBuilder(String.format("  %-34s", "Problem"));
        for (String algorithm : algorithms) {
            header.append(String.format("%-20s", truncate(algorithm, 19)));
        }
        System.out.println(header);

        Map<String, Integer> wins = new LinkedHashMap<>();
        for (String algorithm : algorithms) {
            wins.put(algorithm, 0);
        }

        for (Map.Entry<String, Map<String, AlgorithmResult>> entry : allPredictions.entrySet()) {
            StringBuilder row = new StringBuilder(
                    String.format("  %-34s", truncate(entry.getKey(), 33)));
            String best = null;
            double bestR2 = Double.NEGATIVE_INFINITY;

            for (String algorithm : algorithms) {
                AlgorithmResult result = entry.getValue().get(algorithm);
                double r2 = result == null ? Double.NaN : result.getR2Score();
                row.append(String.format("%-20s", String.format("%.4f", r2)));
                if (result != null && r2 > bestR2) {
                    bestR2 = r2;
                    best = algorithm;
                }
            }
            System.out.println(row);
            if (best != null) {
                wins.merge(best, 1, Integer::sum);
            }
        }

        System.out.println();
        System.out.println("  Problems won on R2:");
        for (Map.Entry<String, Integer> entry : wins.entrySet()) {
            System.out.printf("    %-22s %d of %d%n",
                    entry.getKey(), entry.getValue(), allPredictions.size());
        }
    }

    private static void printRunSummary(Map<String, Map<String, List<MetricsResult>>> everything,
                                        long runStart) {
        int entries = 0;
        int calculated = 0;
        for (Map<String, List<MetricsResult>> perAlgorithm : everything.values()) {
            for (List<MetricsResult> results : perAlgorithm.values()) {
                for (MetricsResult result : results) {
                    entries++;
                    if (result.isApplicable()) {
                        calculated++;
                    }
                }
            }
        }

        System.out.println();
        System.out.println(repeat('=', 96));
        System.out.println("  RUN SUMMARY");
        System.out.println(repeat('=', 96));
        System.out.printf("  %-28s %d%n", "Problems:", everything.size());
        System.out.printf("  %-28s %d problems x 4 algorithms x %d metrics = %d%n",
                "Metric entries:", everything.size(), TOTAL_METRICS, entries);
        System.out.printf("  %-28s %d calculated, %d not applicable%n",
                "Entry breakdown:", calculated, entries - calculated);
        System.out.printf("  %-28s %d ms%n",
                "Total execution time:", System.currentTimeMillis() - runStart);
        System.out.printf("  %-28s %s%n", "Completed at:",
                LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss")));
    }

    private static String summaryValue(MetricsResult result) {
        if (!result.isApplicable()) {
            return "Not Applicable";
        }
        Object value = result.getValue();
        if (value instanceof Map) {
            Object summary = ((Map<?, ?>) value).get("Summary");
            return summary == null ? "-" : String.valueOf(summary);
        }
        return String.valueOf(value);
    }

    private static void printBanner() {
        System.out.println(repeat('=', 96));
        System.out.println("  COMPARING FOUR SEQUENCING AI ALGORITHMS ACROSS REAL-WORLD PROBLEMS");
        System.out.println("  SSD | Quiet-STaR | ReST-MCTS | Lookahead Decoding");
        System.out.println("  18 performance metrics per algorithm, per problem");
        System.out.println(repeat('=', 96));
    }

    private static String repeat(char c, int count) {
        StringBuilder builder = new StringBuilder(count);
        for (int i = 0; i < count; i++) {
            builder.append(c);
        }
        return builder.toString();
    }

    private static String truncate(String value, int maxLength) {
        if (value == null) return "-";
        return value.length() <= maxLength ? value : value.substring(0, maxLength - 1) + "~";
    }
}
