package metrics;

import app.*;
import core.*;

import java.util.*;

/**
 * RobustnessMetrics - Calculates metrics 7-9
 *   Metric 7: Data Scaling    (scaling factor; 1.0 = performance independent of dataset size)
 *   Metric 8: Noise Tolerance (0-1; 1.0 = unaffected by injected noise)
 *   Metric 9: Edge Cases      (0-1; fraction of boundary/outlier records handled)
 *
 * All three metrics apply to all 4 algorithms (project spec).
 */
public class RobustnessMetrics extends MetricsCalculator {

    /** Dataset fractions compared when measuring scaling behaviour. */
    private static final double SMALL_SUBSET_FRACTION = 0.10;
    private static final double MEDIUM_SUBSET_FRACTION = 0.50;

    /** Injected noise magnitude, as a fraction of the actual-value spread. */
    private static final double NOISE_SIGMA_FRACTION = 0.05;

    /** Fixed seed so the noise-tolerance metric is reproducible across runs. */
    private static final long NOISE_SEED = 42L;

    /**
     * An edge case counts as handled when the error stays within this fraction
     * of the target's standard deviation. Expressed relative to the target
     * rather than as a fixed number of AQI points, so the metric means the same
     * thing on a 0-500 index and on a 1-5 rating.
     */
    private static final double EDGE_CASE_TOLERANCE_FRACTION = 0.5;

    /** Fixed seed so subset selection is reproducible across runs. */
    private static final long SUBSET_SEED = 13L;

    /**
     * Predictions the same algorithm produced from noise-perturbed inputs.
     * Supplied by Main; when absent, metric 8 falls back to perturbing the
     * prediction vector directly (a weaker proxy).
     */
    private List<Double> noisyPredictions;

    public RobustnessMetrics(List<Double> actualValues, List<Double> predictedValues,
                             String algorithmName, long executionTimeMs, long memoryUsedBytes) {
        super(actualValues, predictedValues, algorithmName, executionTimeMs, memoryUsedBytes);
    }

    /**
     * Supply predictions the algorithm made from noise-injected inputs, so that
     * metric 8 measures real degradation of the algorithm rather than a proxy.
     */
    public void setNoisyPredictions(List<Double> noisyPredictions) {
        this.noisyPredictions = noisyPredictions;
    }

    @Override
    public String getMetricCategory() {
        return "Robustness Metrics (7-9)";
    }

    @Override
    public Map<String, Object> calculateAllMetrics() {
        Map<String, Object> results = new LinkedHashMap<>();
        results.put("7. Data Scaling", buildDetail(calculateDataScaling(), getDataScalingDetail()));
        results.put("8. Noise Tolerance", buildDetail(calculateNoiseTolerance(), getNoiseToleranceDetail()));
        results.put("9. Edge Cases", buildDetail(calculateEdgeCases(), getEdgeCaseDetail()));
        return results;
    }

    /**
     * Wrap a headline value together with its supporting detail. "Summary" holds
     * the metric value used by the comparison table.
     */
    private Object buildDetail(Object summary, Map<String, Object> detail) {
        if (NOT_APPLICABLE.equals(summary)) {
            return NOT_APPLICABLE;
        }
        Map<String, Object> wrapped = new LinkedHashMap<>();
        wrapped.put("Summary", summary);
        wrapped.putAll(detail);
        return wrapped;
    }

    /**
     * 7. Data Scaling: compares prediction error on 10%, 50% and 100% of the
     * dataset. The reported factor is RMSE(100%) / RMSE(10%):
     *   ~1.0  - error is independent of dataset size (scales cleanly)
     *   >1.0  - accuracy degrades as the dataset grows
     *   <1.0  - accuracy improves with more data
     */
    public Object calculateDataScaling() {
        int n = sampleCount();
        if (n < 10) {
            return NOT_APPLICABLE; // too few samples to form a 10% subset
        }

        double rmseSmall = subsetRMSE(Math.max(2, (int) Math.round(n * SMALL_SUBSET_FRACTION)));
        double rmseFull = subsetRMSE(n);

        // Guard against a near-zero denominator: when the small subset happens to
        // carry almost no error the ratio explodes and says nothing about scaling.
        double targetSpread = calculateStandardDeviation(actualValues);
        double floor = Math.max(1e-9, targetSpread * 0.01);
        if (rmseSmall < floor) {
            return NOT_APPLICABLE; // error on the small subset too small to compare against
        }
        return round(rmseFull / rmseSmall, 4);
    }

    /** Supporting detail for metric 7: RMSE at 10%, 50% and 100% of the data. */
    public Map<String, Object> getDataScalingDetail() {
        Map<String, Object> detail = new LinkedHashMap<>();
        int n = sampleCount();
        detail.put("RMSE @ 10% of data", round(subsetRMSE(Math.max(2, (int) Math.round(n * SMALL_SUBSET_FRACTION))), 2));
        detail.put("RMSE @ 50% of data", round(subsetRMSE(Math.max(2, (int) Math.round(n * MEDIUM_SUBSET_FRACTION))), 2));
        detail.put("RMSE @ 100% of data", round(subsetRMSE(n), 2));
        return detail;
    }

    /**
     * RMSE over a random sample of the given size. A fixed seed keeps the result
     * reproducible; sampling (rather than taking a prefix) matters because the
     * source data is often ordered, so any prefix would be a biased sample.
     */
    private double subsetRMSE(int size) {
        int n = sampleCount();
        int subsetSize = Math.min(n, Math.max(1, size));

        List<Integer> indices = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            indices.add(i);
        }
        Collections.shuffle(indices, new Random(SUBSET_SEED));

        List<Double> actual = new ArrayList<>(subsetSize);
        List<Double> predicted = new ArrayList<>(subsetSize);
        for (int i = 0; i < subsetSize; i++) {
            actual.add(actualValues.get(indices.get(i)));
            predicted.add(predictedValues.get(indices.get(i)));
        }
        return Math.sqrt(calculateMSEForSubset(actual, predicted));
    }

    /**
     * 8. Noise Tolerance: injects Gaussian noise (sigma = 5% of the actual-value
     * standard deviation) and reports how well accuracy survives it, as
     * RMSE(clean) / RMSE(noisy) clamped to 0-1. 1.0 = fully robust.
     */
    public double calculateNoiseTolerance() {
        int n = sampleCount();
        if (n == 0) {
            return 0.0;
        }

        double cleanRMSE = calculateRMSE();
        double noisyRMSE = noisyRMSE(n);

        if (noisyRMSE <= 1e-9) {
            return 1.0; // noise produced no measurable error
        }

        double tolerance = cleanRMSE / noisyRMSE;
        return round(Math.max(0.0, Math.min(1.0, tolerance)), 4);
    }

    /** Supporting detail for metric 8. */
    public Map<String, Object> getNoiseToleranceDetail() {
        Map<String, Object> detail = new LinkedHashMap<>();
        int n = sampleCount();

        detail.put("Noise Source", usingRealNoisyRun()
                ? "algorithm re-run on noise-injected inputs"
                : "Gaussian perturbation of the prediction vector (fallback)");
        detail.put("RMSE (clean inputs)", round(calculateRMSE(), 2));
        detail.put("RMSE (noisy inputs)", round(noisyRMSE(n), 2));
        detail.put("Predictions Within Half a SD", getPredictionsWithinTolerance(edgeCaseTolerance()) + "%");
        return detail;
    }

    private boolean usingRealNoisyRun() {
        return noisyPredictions != null && noisyPredictions.size() >= sampleCount();
    }

    /** RMSE of this algorithm's predictions when its inputs carry noise. */
    private double noisyRMSE(int n) {
        List<Double> actual = new ArrayList<>(actualValues.subList(0, n));

        if (usingRealNoisyRun()) {
            return Math.sqrt(calculateMSEForSubset(actual,
                    new ArrayList<>(noisyPredictions.subList(0, n))));
        }

        // Fallback: perturb the prediction vector itself
        double sigma = calculateStandardDeviation(actualValues) * NOISE_SIGMA_FRACTION;
        if (sigma <= 0) {
            sigma = 1.0;
        }

        Random noise = new Random(NOISE_SEED);
        List<Double> perturbed = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            perturbed.add(predictedValues.get(i) + noise.nextGaussian() * sigma);
        }
        return Math.sqrt(calculateMSEForSubset(actual, perturbed));
    }

    /** Share of predictions (percent) within the given error band, in target units. */
    public double getPredictionsWithinTolerance(double threshold) {
        int n = sampleCount();
        if (n == 0) {
            return 0.0;
        }
        long within = 0;
        for (int i = 0; i < n; i++) {
            if (Math.abs(predictedValues.get(i) - actualValues.get(i)) <= threshold) {
                within++;
            }
        }
        return round((within * 100.0) / n, 2);
    }

    /**
     * 9. Edge Cases: fraction of boundary records (IQR outliers, falling back to
     * the top/bottom decile when the data has no outliers) predicted within
     * half a standard deviation of the target. 1.0 = every edge case handled.
     */
    public double calculateEdgeCases() {
        int n = sampleCount();
        if (n == 0) {
            return 0.0;
        }

        List<Integer> edgeIndices = findIqrOutliers(n);
        if (edgeIndices.isEmpty()) {
            edgeIndices = findExtremeDeciles(n);
        }
        if (edgeIndices.isEmpty()) {
            return 0.0;
        }

        double tolerance = edgeCaseTolerance();
        long handled = edgeIndices.stream()
                .filter(i -> Math.abs(predictedValues.get(i) - actualValues.get(i)) <= tolerance)
                .count();
        return round((double) handled / edgeIndices.size(), 4);
    }

    /** Supporting detail for metric 9: how many edge cases were found and handled. */
    public Map<String, Object> getEdgeCaseDetail() {
        Map<String, Object> detail = new LinkedHashMap<>();
        int n = sampleCount();

        List<Integer> edgeIndices = findIqrOutliers(n);
        String method = "IQR outliers (1.5 x IQR)";
        if (edgeIndices.isEmpty()) {
            edgeIndices = findExtremeDeciles(n);
            method = "top/bottom decile (no IQR outliers present)";
        }

        double tolerance = edgeCaseTolerance();
        long handled = edgeIndices.stream()
                .filter(i -> Math.abs(predictedValues.get(i) - actualValues.get(i)) <= tolerance)
                .count();

        detail.put("Detection Method", method);
        detail.put("Edge Cases Found", edgeIndices.size());
        detail.put("Tolerance (target units)", round(tolerance, 3));
        detail.put("Handled Within Tolerance", handled);
        return detail;
    }

    /** Half a standard deviation of the target, floored so it is never zero. */
    private double edgeCaseTolerance() {
        return Math.max(1e-9, calculateStandardDeviation(actualValues) * EDGE_CASE_TOLERANCE_FRACTION);
    }

    private List<Integer> findIqrOutliers(int n) {
        List<Integer> indices = new ArrayList<>();
        List<Double> window = actualValues.subList(0, n);

        double q1 = percentile(window, 0.25);
        double q3 = percentile(window, 0.75);
        double iqr = q3 - q1;
        double lowerFence = q1 - 1.5 * iqr;
        double upperFence = q3 + 1.5 * iqr;

        for (int i = 0; i < n; i++) {
            double value = actualValues.get(i);
            if (value < lowerFence || value > upperFence) {
                indices.add(i);
            }
        }
        return indices;
    }

    private List<Integer> findExtremeDeciles(int n) {
        List<Integer> indices = new ArrayList<>();
        List<Double> window = actualValues.subList(0, n);

        double p10 = percentile(window, 0.10);
        double p90 = percentile(window, 0.90);

        for (int i = 0; i < n; i++) {
            double value = actualValues.get(i);
            if (value <= p10 || value >= p90) {
                indices.add(i);
            }
        }
        return indices;
    }
}
