package metrics;

import java.util.*;

/**
 * StatisticalMetrics - Calculates metrics 13-15
 *   Metric 13: K-Fold Cross-Validation (mean +/- std, K = 5)
 *   Metric 14: P-Value Testing         (paired t-test, significant at p < 0.05)
 *   Metric 15: Confidence Intervals    (95% confidence level)
 *
 * Each metric returns a map whose first entry, "Summary", is the single headline
 * value used by the comparison table; the remaining entries are the detail shown
 * in the per-algorithm report. All three apply to all 4 algorithms.
 */
public class StatisticalMetrics extends MetricsCalculator {

    public static final int DEFAULT_K_FOLDS = 5;
    public static final double DEFAULT_CONFIDENCE_LEVEL = 0.95;
    public static final double SIGNIFICANCE_LEVEL = 0.05;

    /** Minimum samples required before a cross-validation result is meaningful. */
    private static final int MIN_SAMPLES_FOR_CV = 10;

    /** Fixed seed so fold assignment (and therefore output) is reproducible. */
    private static final long FOLD_SHUFFLE_SEED = 7L;

    public StatisticalMetrics(List<Double> actualValues, List<Double> predictedValues,
                              String algorithmName, long executionTimeMs, long memoryUsedBytes) {
        super(actualValues, predictedValues, algorithmName, executionTimeMs, memoryUsedBytes);
    }

    @Override
    public String getMetricCategory() {
        return "Statistical Metrics (13-15)";
    }

    @Override
    public Map<String, Object> calculateAllMetrics() {
        Map<String, Object> results = new LinkedHashMap<>();
        results.put("13. K-Fold Cross-Validation", calculateKFoldCrossValidation(DEFAULT_K_FOLDS));
        results.put("14. P-Value Testing", calculatePValueTesting());
        results.put("15. Confidence Intervals", calculateConfidenceIntervals(DEFAULT_CONFIDENCE_LEVEL));
        return results;
    }

    /**
     * 13. K-Fold Cross-Validation: splits the paired (actual, predicted) samples
     * into K folds and reports the mean and standard deviation of the per-fold
     * error, which shows how consistent the algorithm is across data splits.
     */
    public Object calculateKFoldCrossValidation(int k) {
        int n = sampleCount();
        if (n < MIN_SAMPLES_FOR_CV) {
            return NOT_APPLICABLE; // insufficient data for cross-validation
        }

        // Clamp K so that every fold holds at least one sample
        if (k <= 1 || k > n) {
            k = Math.min(DEFAULT_K_FOLDS, n);
        }

        List<Integer> indices = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            indices.add(i);
        }
        Collections.shuffle(indices, new Random(FOLD_SHUFFLE_SEED));

        int foldSize = n / k;
        double[] foldRMSEs = new double[k];
        double[] foldMAEs = new double[k];

        for (int fold = 0; fold < k; fold++) {
            int startIdx = fold * foldSize;
            int endIdx = (fold == k - 1) ? n : (fold + 1) * foldSize;

            List<Double> testActual = new ArrayList<>();
            List<Double> testPredicted = new ArrayList<>();
            for (int i = startIdx; i < endIdx; i++) {
                testActual.add(actualValues.get(indices.get(i)));
                testPredicted.add(predictedValues.get(indices.get(i)));
            }

            foldRMSEs[fold] = Math.sqrt(calculateMSEForSubset(testActual, testPredicted));

            double sumMAE = 0;
            for (int i = 0; i < testActual.size(); i++) {
                sumMAE += Math.abs(testPredicted.get(i) - testActual.get(i));
            }
            foldMAEs[fold] = testActual.isEmpty() ? 0.0 : sumMAE / testActual.size();
        }

        double meanRMSE = Arrays.stream(foldRMSEs).average().orElse(0.0);
        double stdDevRMSE = calculateStandardDeviation(foldRMSEs);
        double meanMAE = Arrays.stream(foldMAEs).average().orElse(0.0);
        double stdDevMAE = calculateStandardDeviation(foldMAEs);

        Map<String, Object> cvResults = new LinkedHashMap<>();
        cvResults.put("Summary", String.format("RMSE %.2f +/- %.2f (K=%d)", meanRMSE, stdDevRMSE, k));
        cvResults.put("Number of Folds", k);
        cvResults.put("Mean RMSE", round(meanRMSE, 2));
        cvResults.put("Std Dev RMSE", round(stdDevRMSE, 2));
        cvResults.put("Mean MAE", round(meanMAE, 2));
        cvResults.put("Std Dev MAE", round(stdDevMAE, 2));
        cvResults.put("Consistency", stdDevRMSE <= meanRMSE * 0.25
                ? "Stable across folds"
                : "Varies noticeably across folds");
        return cvResults;
    }

    /**
     * 14. P-Value Testing: paired t-test on the prediction errors. The null
     * hypothesis is that the mean error is zero (predictions are unbiased);
     * p < 0.05 means the predictions are significantly biased.
     */
    public Object calculatePValueTesting() {
        int n = sampleCount();
        if (n < 2) {
            return NOT_APPLICABLE; // need at least 2 samples for a t-test
        }

        double[] errors = new double[n];
        for (int i = 0; i < n; i++) {
            errors[i] = predictedValues.get(i) - actualValues.get(i);
        }

        double meanError = Arrays.stream(errors).average().orElse(0);
        double stdError = calculateStandardDeviation(errors);
        double standardErrorMean = stdError / Math.sqrt(n);

        double tStatistic = (Double.isFinite(standardErrorMean) && standardErrorMean != 0)
                ? meanError / standardErrorMean
                : 0.0;

        int degreesOfFreedom = n - 1;
        double pValue = calculatePValueFromTStatistic(tStatistic, degreesOfFreedom);
        boolean significant = pValue < SIGNIFICANCE_LEVEL;

        Map<String, Object> results = new LinkedHashMap<>();
        results.put("Summary", String.format("p = %.4f (%s)", pValue,
                significant ? "significant" : "not significant"));
        results.put("P-Value", round(pValue, 4));
        results.put("T-Statistic", round(tStatistic, 4));
        results.put("Mean Error (AQI points)", round(meanError, 2));
        results.put("Standard Error of Mean", round(standardErrorMean, 2));
        results.put("Degrees of Freedom", degreesOfFreedom);
        results.put("Significant (alpha=0.05)", significant
                ? "Yes - predictions are significantly biased"
                : "No - no significant bias detected");
        return results;
    }

    /**
     * 15. Confidence Intervals: 95% confidence bounds for the RMSE and MAE of
     * this algorithm's predictions.
     */
    public Object calculateConfidenceIntervals(double confidenceLevel) {
        int n = sampleCount();
        if (n < 2) {
            return NOT_APPLICABLE; // need at least 2 samples to estimate a bound
        }

        double rmse = calculateRMSE();
        double mae = calculateMAE();
        double zScore = getZScore(confidenceLevel);

        double marginOfErrorRMSE = zScore * (rmse / Math.sqrt(n));

        double[] absoluteErrors = new double[n];
        for (int i = 0; i < n; i++) {
            absoluteErrors[i] = Math.abs(predictedValues.get(i) - actualValues.get(i));
        }
        double marginOfErrorMAE = zScore * (calculateStandardDeviation(absoluteErrors) / Math.sqrt(n));

        double rmseLower = Math.max(0.0, rmse - marginOfErrorRMSE);
        double rmseUpper = rmse + marginOfErrorRMSE;
        double maeLower = Math.max(0.0, mae - marginOfErrorMAE);
        double maeUpper = mae + marginOfErrorMAE;

        int confidencePercent = (int) Math.round(confidenceLevel * 100);

        Map<String, Object> ciResults = new LinkedHashMap<>();
        ciResults.put("Summary", String.format("RMSE %d%% CI [%.2f, %.2f]",
                confidencePercent, rmseLower, rmseUpper));
        ciResults.put("Confidence Level (%)", confidencePercent);
        ciResults.put("Z-Score", zScore);
        ciResults.put("RMSE", round(rmse, 2));
        ciResults.put("RMSE Lower Bound", round(rmseLower, 2));
        ciResults.put("RMSE Upper Bound", round(rmseUpper, 2));
        ciResults.put("MAE", round(mae, 2));
        ciResults.put("MAE Lower Bound", round(maeLower, 2));
        ciResults.put("MAE Upper Bound", round(maeUpper, 2));
        ciResults.put("Interpretation", "We are " + confidencePercent
                + "% confident the true error lies within these bounds");
        return ciResults;
    }
}
