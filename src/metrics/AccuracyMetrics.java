package metrics;

import java.util.*;

/**
 * AccuracyMetrics - Calculates metrics 4-6
 *   Metric 4: Precision (0-1)
 *   Metric 5: Recall    (0-1)
 *   Metric 6: F1 Score  (0-1)
 *
 * The targets are continuous, so predictions are first thresholded into two
 * classes at a boundary each problem sets for itself: unhealthy air, a
 * majority-banked population, a satisfied customer. All three metrics apply
 * to all 4 algorithms.
 */
public class AccuracyMetrics extends MetricsCalculator {

    public AccuracyMetrics(List<Double> actualValues, List<Double> predictedValues,
                           String algorithmName, long executionTimeMs, long memoryUsedBytes) {
        super(actualValues, predictedValues, algorithmName, executionTimeMs, memoryUsedBytes);
    }

    @Override
    public String getMetricCategory() {
        return "Accuracy Metrics (4-6)";
    }

    @Override
    public Map<String, Object> calculateAllMetrics() {
        Map<String, Object> results = new LinkedHashMap<>();
        results.put("4. Precision", withSupport(calculatePrecision(), "precision"));
        results.put("5. Recall", withSupport(calculateRecall(), "recall"));
        results.put("6. F1 Score", withSupport(calculateF1(), "f1"));
        return results;
    }

    /**
     * Report a classification score together with the counts it rests on.
     *
     * A precision of 1.0 drawn from three positive predictions is arithmetically
     * correct and practically meaningless: the confidence interval on three
     * successes out of three spans roughly 0.44 to 1.00. Printing the support
     * beside the score lets a reader see the difference between an algorithm
     * that is reliably precise and one that simply rarely commits.
     */
    private Object withSupport(double score, String which) {
        int[] counts = confusionCounts();
        int tp = counts[0], fp = counts[1], fn = counts[2];
        int flagged = tp + fp;
        int actualPositives = tp + fn;

        Map<String, Object> detail = new LinkedHashMap<>();
        detail.put("Summary", round(score, 4));
        detail.put("Positive Predictions Made", flagged);
        detail.put("Actual Positives Present", actualPositives);
        detail.put("True Positives", tp);
        detail.put("False Positives", fp);
        detail.put("False Negatives", fn);

        if ("precision".equals(which) && flagged > 0 && flagged < MIN_SUPPORT) {
            detail.put("Caution", "rests on only " + flagged
                    + " positive predictions; too few to be reliable");
        }
        if ("recall".equals(which) && actualPositives > 0 && tp == 0) {
            detail.put("Caution", "no positive case was identified at all");
        }
        return detail;
    }

    /** Support below which a precision figure should not be relied upon. */
    private static final int MIN_SUPPORT = 10;

    /** True positives, false positives and false negatives, in that order. */
    private int[] confusionCounts() {
        int n = sampleCount();
        List<Integer> actualClasses = convertToClasses(actualValues);
        List<Integer> predictedClasses = convertToClasses(predictedValues);

        int tp = 0, fp = 0, fn = 0;
        for (int i = 0; i < n; i++) {
            int predicted = predictedClasses.get(i);
            int actual = actualClasses.get(i);
            if (predicted == 1 && actual == 1) tp++;
            else if (predicted == 1 && actual == 0) fp++;
            else if (predicted == 0 && actual == 1) fn++;
        }
        return new int[]{tp, fp, fn};
    }

    /**
     * 4. Precision: TP / (TP + FP) - Accuracy of positive predictions
     * For regression, converted to classification at the problem's threshold
     */
    public double calculatePrecision() {
        int n = sampleCount();
        if (n == 0) return 0.0;

        List<Integer> actualClasses = convertToClasses(actualValues);
        List<Integer> predictedClasses = convertToClasses(predictedValues);

        int tp = 0, fp = 0;
        for (int i = 0; i < n; i++) {
            if (predictedClasses.get(i) == 1 && actualClasses.get(i) == 1) {
                tp++;
            }
            if (predictedClasses.get(i) == 1 && actualClasses.get(i) == 0) {
                fp++;
            }
        }

        if (tp + fp == 0) return 0.0; // no positive predictions were made
        return round((double) tp / (tp + fp), 4);
    }

    /**
     * 5. Recall: TP / (TP + FN) - Coverage of actual positive cases
     */
    public double calculateRecall() {
        int n = sampleCount();
        if (n == 0) return 0.0;

        List<Integer> actualClasses = convertToClasses(actualValues);
        List<Integer> predictedClasses = convertToClasses(predictedValues);

        int tp = 0, fn = 0;
        for (int i = 0; i < n; i++) {
            if (predictedClasses.get(i) == 1 && actualClasses.get(i) == 1) {
                tp++;
            }
            if (predictedClasses.get(i) == 0 && actualClasses.get(i) == 1) {
                fn++;
            }
        }

        if (tp + fn == 0) return 0.0; // no actual positives in the data
        return round((double) tp / (tp + fn), 4);
    }

    /**
     * 6. F1 Score: Harmonic mean of Precision and Recall
     * F1 = 2 * (Precision * Recall) / (Precision + Recall)
     */
    public double calculateF1() {
        double precision = calculatePrecision();
        double recall = calculateRecall();

        if (Double.isNaN(precision) || Double.isNaN(recall)) {
            return 0.0;
        }
        if (precision + recall == 0) {
            return 0.0;
        }

        return round(2.0 * (precision * recall) / (precision + recall), 4);
    }
}
