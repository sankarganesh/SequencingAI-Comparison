package metrics;

import java.util.*;

/**
 * QualitativeMetrics - Calculates metrics 10-12.
 *
 *   Metric 10: Explainability          (0-1, higher = easier to follow)
 *   Metric 11: Ease of Implementation  (0-1, higher = simpler to build)
 *   Metric 12: Flexibility             (0-1, higher = adapts across problems)
 *
 * These were previously fixed scores written into the source. They are now
 * derived from quantities measured during the run, so each value can be
 * reproduced by anyone who reruns the program.
 *
 * Each is an operational definition, and the proxy chosen is a modelling
 * decision rather than an objective truth:
 *
 *   10  measured by the number of learned parameters the trained model holds.
 *       The fewer values a reader must inspect to follow one decision, the
 *       more traceable the model. Reported on a log scale, since the counts
 *       span orders of magnitude.
 *
 *   11  measured by the source length of the algorithm, in non-blank,
 *       non-comment lines. A crude proxy - a dense line is not a simple one -
 *       but a transparent and checkable one.
 *
 *   12  measured by how evenly the algorithm performs across the problems:
 *       the mean of its R2 scores combined with their spread. An algorithm
 *       that does well everywhere scores high; one that excels on a single
 *       problem and collapses elsewhere does not. This is the only one of the
 *       three that measures the property directly rather than by proxy, and
 *       it needs at least two problems before it can be computed.
 */
public class QualitativeMetrics extends MetricsCalculator {

    /** Parameter count at which explainability is judged to have halved. */
    private static final double EXPLAINABILITY_SCALE = 100.0;

    /** Source length at which ease of implementation is judged to have halved. */
    private static final double IMPLEMENTATION_SCALE = 120.0;

    private int parameterCount = -1;
    private int sourceLines = -1;
    private double[] crossProblemR2 = null;

    public QualitativeMetrics(List<Double> actualValues, List<Double> predictedValues,
                              String algorithmName, long executionTimeMs, long memoryUsedBytes) {
        super(actualValues, predictedValues, algorithmName, executionTimeMs, memoryUsedBytes);
    }

    /** Learned parameters held by the trained model (Metric 10). */
    public void setParameterCount(int parameterCount) {
        this.parameterCount = parameterCount;
    }

    /** Non-blank, non-comment source lines of the algorithm (Metric 11). */
    public void setSourceLines(int sourceLines) {
        this.sourceLines = sourceLines;
    }

    /** This algorithm's R2 on every problem in the run (Metric 12). */
    public void setCrossProblemR2(double[] crossProblemR2) {
        this.crossProblemR2 = crossProblemR2;
    }

    @Override
    public String getMetricCategory() {
        return "Qualitative Metrics (10-12)";
    }

    @Override
    public Map<String, Object> calculateAllMetrics() {
        Map<String, Object> results = new LinkedHashMap<>();
        results.put("10. Explainability", calculateExplainability());
        results.put("11. Ease of Implementation", calculateEaseOfImplementation());
        results.put("12. Flexibility", calculateFlexibility());
        return results;
    }

    /**
     * 10. Explainability from the size of the trained model. A model holding
     * EXPLAINABILITY_SCALE parameters scores 0.5; fewer scores higher.
     */
    public Object calculateExplainability() {
        if (parameterCount < 0) {
            return NOT_APPLICABLE;
        }
        Map<String, Object> detail = new LinkedHashMap<>();
        double score = 1.0 / (1.0 + Math.log10(1.0 + parameterCount / EXPLAINABILITY_SCALE));
        detail.put("Summary", round(Math.max(0, Math.min(1, score)), 4));
        detail.put("Learned Parameters", parameterCount);
        detail.put("Basis", "1 / (1 + log10(1 + parameters / " + (int) EXPLAINABILITY_SCALE + "))");
        return detail;
    }

    /**
     * 11. Ease of implementation from source length. An algorithm of
     * IMPLEMENTATION_SCALE effective lines scores 0.5; shorter scores higher.
     */
    public Object calculateEaseOfImplementation() {
        if (sourceLines <= 0) {
            return NOT_APPLICABLE;
        }
        Map<String, Object> detail = new LinkedHashMap<>();
        double score = 1.0 / (1.0 + (sourceLines / IMPLEMENTATION_SCALE));
        detail.put("Summary", round(Math.max(0, Math.min(1, score)), 4));
        detail.put("Source Lines (code only)", sourceLines);
        detail.put("Basis", "1 / (1 + lines / " + (int) IMPLEMENTATION_SCALE + ")");
        return detail;
    }

    /**
     * 12. Flexibility from performance across problems: how well the algorithm
     * does on average, tempered by how much that varies. Needs two or more
     * problems, so a single-problem run reports Not Applicable.
     */
    public Object calculateFlexibility() {
        if (crossProblemR2 == null || crossProblemR2.length < 2) {
            return NOT_APPLICABLE; // flexibility is only visible across problems
        }

        double[] floored = new double[crossProblemR2.length];
        for (int i = 0; i < crossProblemR2.length; i++) {
            double value = crossProblemR2[i];
            floored[i] = Double.isFinite(value) ? Math.max(0.0, Math.min(1.0, value)) : 0.0;
        }

        double level = Arrays.stream(floored).average().orElse(0.0);
        double spread = calculateStandardDeviation(floored);
        double consistency = 1.0 / (1.0 + spread);
        double score = level * consistency;

        Map<String, Object> detail = new LinkedHashMap<>();
        detail.put("Summary", round(Math.max(0, Math.min(1, score)), 4));
        detail.put("Problems Measured", crossProblemR2.length);
        detail.put("Mean R2 (floored at 0)", round(level, 4));
        detail.put("Spread of R2", round(spread, 4));
        detail.put("Consistency", round(consistency, 4));
        detail.put("Basis", "mean R2 x 1 / (1 + spread of R2)");
        return detail;
    }
}
