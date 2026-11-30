package metrics;

import java.util.*;

/**
 * MetricsCalculator - Abstract parent class with common utility methods
 * Child classes inherit these helpers and implement specific metric groups.
 */
public abstract class MetricsCalculator {

    /** Value reported when a metric does not apply to an algorithm. */
    public static final String NOT_APPLICABLE = "Not Applicable";

    /**
     * Value at or above which a record counts as the positive class when the
     * continuous target is thresholded for metrics 4-6. Each problem sets its
     * own, since "positive" means something different in each: unhealthy air,
     * a majority-banked population, a satisfied customer.
     */
    protected double classificationThreshold = Double.NaN;

    protected List<Double> actualValues;
    protected List<Double> predictedValues;
    protected String algorithmName;
    protected long executionTimeMs;
    protected long memoryUsedBytes;

    public MetricsCalculator(List<Double> actualValues, List<Double> predictedValues,
                             String algorithmName, long executionTimeMs, long memoryUsedBytes) {
        this.actualValues = actualValues == null ? new ArrayList<>() : actualValues;
        this.predictedValues = predictedValues == null ? new ArrayList<>() : predictedValues;
        this.algorithmName = algorithmName == null ? "Unknown" : algorithmName;
        this.executionTimeMs = executionTimeMs;
        this.memoryUsedBytes = memoryUsedBytes;
    }

    // ==================== Common Utility Methods ====================

    /**
     * Number of comparable samples. Guards against actual/predicted lists of
     * different length, which would otherwise throw IndexOutOfBoundsException.
     */
    protected int sampleCount() {
        return Math.min(actualValues.size(), predictedValues.size());
    }

    /**
     * Calculate Mean Squared Error (MSE)
     */
    protected double calculateMSE() {
        int n = sampleCount();
        if (n == 0) return 0.0;
        double sum = 0;
        for (int i = 0; i < n; i++) {
            double error = predictedValues.get(i) - actualValues.get(i);
            sum += error * error;
        }
        return sum / n;
    }

    /**
     * Calculate MSE for a subset of data
     */
    protected double calculateMSEForSubset(List<Double> actual, List<Double> predicted) {
        int n = Math.min(actual.size(), predicted.size());
        if (n == 0) return 0.0;
        double sum = 0;
        for (int i = 0; i < n; i++) {
            double error = predicted.get(i) - actual.get(i);
            sum += error * error;
        }
        return sum / n;
    }

    /**
     * Calculate Mean Absolute Error (MAE)
     */
    protected double calculateMAE() {
        int n = sampleCount();
        if (n == 0) return 0.0;
        double sum = 0;
        for (int i = 0; i < n; i++) {
            sum += Math.abs(predictedValues.get(i) - actualValues.get(i));
        }
        return sum / n;
    }

    /**
     * Calculate MAE over a half-open index window [from, to)
     */
    protected double calculateMAEForWindow(int from, int to) {
        int start = Math.max(0, from);
        int end = Math.min(sampleCount(), to);
        if (end <= start) return 0.0;
        double sum = 0;
        for (int i = start; i < end; i++) {
            sum += Math.abs(predictedValues.get(i) - actualValues.get(i));
        }
        return sum / (end - start);
    }

    /**
     * Calculate Root Mean Squared Error (RMSE)
     */
    protected double calculateRMSE() {
        return Math.sqrt(calculateMSE());
    }

    /**
     * Convert a continuous target into two classes at the problem's own
     * threshold. Class 1 is the positive case the problem cares about.
     */
    protected List<Integer> convertToClasses(List<Double> values) {
        double threshold = Double.isNaN(classificationThreshold)
                ? medianOf(actualValues)   // sensible default: split at the median
                : classificationThreshold;

        List<Integer> classes = new ArrayList<>();
        for (Double value : values) {
            double v = (value == null || Double.isNaN(value)) ? 0.0 : value;
            classes.add(v >= threshold ? 1 : 0);
        }
        return classes;
    }

    /** Set the value at or above which a record is the positive class. */
    public void setClassificationThreshold(double classificationThreshold) {
        this.classificationThreshold = classificationThreshold;
    }

    public double getClassificationThreshold() {
        return Double.isNaN(classificationThreshold)
                ? medianOf(actualValues) : classificationThreshold;
    }

    private double medianOf(List<Double> values) {
        if (values.isEmpty()) return 0.0;
        List<Double> sorted = new ArrayList<>(values);
        Collections.sort(sorted);
        return sorted.get(sorted.size() / 2);
    }

    /**
     * Calculate percentile value
     */
    protected double percentile(List<Double> values, double percentile) {
        if (values.isEmpty()) return 0.0;
        List<Double> sorted = new ArrayList<>(values);
        Collections.sort(sorted);
        int index = (int) Math.ceil(percentile * sorted.size()) - 1;
        index = Math.max(0, Math.min(index, sorted.size() - 1));
        return sorted.get(index);
    }

    /**
     * Calculate standard deviation of a double[]
     */
    protected double calculateStandardDeviation(double[] values) {
        if (values.length == 0) return 0.0;
        double mean = Arrays.stream(values).average().orElse(0);
        double sumSquareDiff = 0;
        for (double value : values) {
            sumSquareDiff += Math.pow(value - mean, 2);
        }
        return Math.sqrt(sumSquareDiff / values.length);
    }

    /**
     * Calculate standard deviation of a List<Double>
     */
    protected double calculateStandardDeviation(List<Double> values) {
        if (values.isEmpty()) return 0.0;
        double mean = values.stream().mapToDouble(Double::doubleValue).average().orElse(0.0);
        double sumSquareDiff = 0;
        for (double value : values) {
            sumSquareDiff += Math.pow(value - mean, 2);
        }
        return Math.sqrt(sumSquareDiff / values.size());
    }

    /**
     * Get Z-score for a given confidence level
     */
    protected double getZScore(double confidenceLevel) {
        if (confidenceLevel == 0.95) return 1.96;
        if (confidenceLevel == 0.99) return 2.576;
        if (confidenceLevel == 0.90) return 1.645;
        return 1.96; // Default to 95%
    }

    /**
     * Two-tailed p-value for a Student's t statistic.
     *
     * Uses the exact relationship p = I_x(df/2, 1/2) with x = df / (df + t^2),
     * where I is the regularised incomplete beta function evaluated below via a
     * continued fraction. The previous heuristic approximation was inverted: it
     * returned small p-values for small t (reporting noise as significant) and
     * saturated to 1.0 for large t.
     */
    protected double calculatePValueFromTStatistic(double tStatistic, int degreesOfFreedom) {
        return twoTailedPValue(tStatistic, degreesOfFreedom);
    }

    /**
     * Two-tailed p-value for a t statistic, exposed so studies outside this
     * hierarchy use the same distribution code the metrics use rather than a
     * second, separately-trusted copy of it.
     */
    public static double twoTailedPValue(double tStatistic, int degreesOfFreedom) {
        if (degreesOfFreedom <= 0 || !Double.isFinite(tStatistic)) {
            return 1.0;
        }

        double t2 = tStatistic * tStatistic;
        double x = degreesOfFreedom / (degreesOfFreedom + t2);
        double pValue = regularizedIncompleteBeta(degreesOfFreedom / 2.0, 0.5, x);
        return Math.max(0.0, Math.min(1.0, pValue));
    }

    /**
     * Regularised incomplete beta function I_x(a, b).
     */
    private static double regularizedIncompleteBeta(double a, double b, double x) {
        if (x <= 0.0) return 0.0;
        if (x >= 1.0) return 1.0;

        double logBetaFactor = logGamma(a + b) - logGamma(a) - logGamma(b)
                + a * Math.log(x) + b * Math.log1p(-x);
        double front = Math.exp(logBetaFactor);

        // The continued fraction converges quickly only for x < (a+1)/(a+b+2)
        if (x < (a + 1.0) / (a + b + 2.0)) {
            return front * betaContinuedFraction(a, b, x) / a;
        }
        return 1.0 - front * betaContinuedFraction(b, a, 1.0 - x) / b;
    }

    /**
     * Continued fraction for the incomplete beta function (modified Lentz method).
     */
    private static double betaContinuedFraction(double a, double b, double x) {
        final double tiny = 1e-300;
        final double epsilon = 3e-14;
        final int maxIterations = 500;

        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;

        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.abs(d) < tiny) d = tiny;
        d = 1.0 / d;
        double h = d;

        for (int m = 1; m <= maxIterations; m++) {
            int m2 = 2 * m;

            // even step
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < tiny) d = tiny;
            c = 1.0 + aa / c;
            if (Math.abs(c) < tiny) c = tiny;
            d = 1.0 / d;
            h *= d * c;

            // odd step
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.abs(d) < tiny) d = tiny;
            c = 1.0 + aa / c;
            if (Math.abs(c) < tiny) c = tiny;
            d = 1.0 / d;
            double delta = d * c;
            h *= delta;

            if (Math.abs(delta - 1.0) < epsilon) {
                break;
            }
        }
        return h;
    }

    /**
     * Natural log of the gamma function (Lanczos approximation).
     */
    private static double logGamma(double x) {
        double[] coefficients = {
                76.18009172947146, -86.50532032941677, 24.01409824083091,
                -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5
        };

        double y = x;
        double tmp = x + 5.5;
        tmp -= (x + 0.5) * Math.log(tmp);

        double series = 1.000000000190015;
        for (double coefficient : coefficients) {
            series += coefficient / ++y;
        }
        return -tmp + Math.log(2.5066282746310005 * series / x);
    }

    /**
     * Round a value to the given number of decimal places.
     */
    protected double round(double value, int decimals) {
        if (!Double.isFinite(value)) return 0.0;
        double factor = Math.pow(10, decimals);
        return Math.round(value * factor) / factor;
    }

    /**
     * True when there is enough data to compute a meaningful metric.
     */
    protected boolean hasData() {
        return sampleCount() > 0;
    }

    /**
     * Abstract method - each child class will implement
     */
    public abstract Map<String, Object> calculateAllMetrics();

    /**
     * Abstract method for getting metric category
     */
    public abstract String getMetricCategory();
}
