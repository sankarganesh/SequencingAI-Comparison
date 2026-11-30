package metrics;

import java.util.*;

/**
 * OptimalityMetrics - Calculates metrics 1-3
 *   Metric 1: Optimality   (score 0-100)
 *   Metric 2: Completeness (1.0 = guaranteed to produce a solution, 0.0 = not)
 *   Metric 3: Convergence  (iterations to converge)
 *
 * Applicability (project spec):
 *   Optimality    - SSD YES, Quiet-STaR YES, Lookahead YES, ReST-MCTS NOT APPLICABLE
 *   Completeness  - SSD YES, Lookahead YES, Quiet-STaR NO, ReST-MCTS NO
 *   Convergence   - all 4 algorithms
 */
public class OptimalityMetrics extends MetricsCalculator {

    /**
     * The optimality score halves when RMSE equals one standard deviation of
     * the target. Using the target's own spread rather than a fixed constant
     * keeps the score comparable across problems whose targets live on wholly
     * different scales - AQI in the hundreds, a review rating from 1 to 5.
     */
    private double optimalityScale = Double.NaN;

    /** Set the error scale against which optimality is judged. */
    public void setOptimalityScale(double optimalityScale) {
        this.optimalityScale = optimalityScale;
    }

    private int convergenceIteration = -1;
    private int totalIterations = 0;
    private List<Double> lossHistory = Collections.emptyList();

    public OptimalityMetrics(List<Double> actualValues, List<Double> predictedValues,
                             String algorithmName, long executionTimeMs, long memoryUsedBytes) {
        super(actualValues, predictedValues, algorithmName, executionTimeMs, memoryUsedBytes);
    }

    /**
     * Supply the measured convergence behaviour recorded during training.
     *
     * @param convergenceIteration 1-based epoch at which training settled, or -1 if it never did
     * @param totalIterations      the epoch budget the algorithm was given
     * @param lossHistory          per-epoch training objective
     */
    public void setConvergenceInfo(int convergenceIteration, int totalIterations,
                                   List<Double> lossHistory) {
        this.convergenceIteration = convergenceIteration;
        this.totalIterations = totalIterations;
        this.lossHistory = (lossHistory == null) ? Collections.emptyList() : lossHistory;
    }

    @Override
    public String getMetricCategory() {
        return "Optimality Metrics (1-3)";
    }

    @Override
    public Map<String, Object> calculateAllMetrics() {
        Map<String, Object> results = new LinkedHashMap<>();
        results.put("1. Optimality", calculateOptimality());
        results.put("2. Completeness", calculateCompleteness());
        results.put("3. Convergence", buildConvergenceResult());
        return results;
    }

    /** Headline convergence value plus the training evidence behind it. */
    private Object buildConvergenceResult() {
        Object summary = calculateConvergence();
        if (NOT_APPLICABLE.equals(summary)) {
            return NOT_APPLICABLE;
        }

        Map<String, Object> detail = new LinkedHashMap<>();
        detail.put("Summary", summary);
        detail.put("Iteration Budget", totalIterations);
        detail.put("Criterion", "relative change < 1e-4 for 3 consecutive epochs");

        if (!lossHistory.isEmpty()) {
            double first = lossHistory.get(0);
            double last = lossHistory.get(lossHistory.size() - 1);
            double improvement = Math.abs(first) < 1e-12 ? 0.0 : ((first - last) / Math.abs(first)) * 100.0;

            detail.put("First-Epoch Objective", round(first, 6));
            detail.put("Final-Epoch Objective", round(last, 6));
            detail.put("Objective Improvement (%)", round(improvement, 4));
        }
        detail.put("Error Reduction Rate (0-1)", calculateErrorReductionRate());
        return detail;
    }

    /**
     * 1. Optimality: closeness of the solution to the theoretical optimum (zero
     * error), expressed as a 0-100 score. 100 = perfect predictions; the score
     * halves when RMSE reaches one standard deviation of the target.
     */
    public Object calculateOptimality() {
        if ("ReST-MCTS".equals(algorithmName)) {
            return NOT_APPLICABLE; // learning-based: no notion of a global optimum
        }
        if (!hasData()) {
            return NOT_APPLICABLE;
        }

        double scale = Double.isNaN(optimalityScale) || optimalityScale <= 0
                ? Math.max(1e-9, calculateStandardDeviation(actualValues))
                : optimalityScale;

        double rmse = calculateRMSE();
        double optimalityRatio = 1.0 / (1.0 + (rmse / scale));
        return round(optimalityRatio * 100.0, 2);
    }

    /**
     * 2. Completeness: does the algorithm guarantee a usable solution for every
     * input? 1.0 when every record produced a finite prediction, 0.0 otherwise.
     */
    public Object calculateCompleteness() {
        if ("Quiet-STaR".equals(algorithmName) || "ReST-MCTS".equals(algorithmName)) {
            return NOT_APPLICABLE; // probabilistic: completeness cannot be guaranteed
        }
        if (predictedValues.isEmpty()) {
            return NOT_APPLICABLE;
        }

        long usablePredictions = predictedValues.stream()
                .filter(v -> v != null && Double.isFinite(v))
                .count();
        return usablePredictions == predictedValues.size() ? 1.0 : 0.0;
    }

    /**
     * 3. Convergence: the training iteration at which the objective stopped
     * improving (measured from the per-epoch loss history each algorithm records).
     * Applicable to all 4 algorithms.
     */
    public Object calculateConvergence() {
        if (totalIterations <= 0) {
            return NOT_APPLICABLE; // no training history was supplied
        }
        if (convergenceIteration < 0) {
            return "> " + totalIterations + " (not converged)";
        }
        return convergenceIteration;
    }

    /**
     * Supporting detail for metric 3: fractional error reduction between the
     * first and last quarter of the prediction sequence (0.0 - 1.0).
     */
    public double calculateErrorReductionRate() {
        int n = sampleCount();
        if (n < 4) {
            return 0.0;
        }

        int window = Math.max(1, n / 4);
        double initialError = calculateMAEForWindow(0, window);
        double finalError = calculateMAEForWindow(n - window, n);

        double rate = 1.0 - (finalError / (initialError + 1e-6));
        return round(Math.max(0.0, Math.min(1.0, rate)), 4);
    }
}
