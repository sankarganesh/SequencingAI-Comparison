package metrics;

import core.*;

import java.util.*;

/**
 * ComplexityMetrics - Calculates metrics 16-18.
 *
 *   Metric 16: Time Complexity   - measured growth of runtime with n
 *   Metric 17: Space Complexity  - measured growth of memory with n
 *   Metric 18: Energy Complexity - measured energy drawn by the run
 *
 * These previously quoted Big-O expressions written into the source. They are
 * now estimated from the run: each algorithm is trained at several fractions of
 * the dataset, and the exponent k in O(n^k) is the slope of log(cost) against
 * log(n), fitted by least squares.
 *
 * That makes the figure checkable and specific to the data at hand, with two
 * honest caveats stated in the output:
 *   - an exponent fitted from a handful of points is an estimate, not a proof.
 *     A true complexity bound is an analytical result, not an empirical one;
 *   - memory readings from a managed runtime are noisy, since the collector
 *     runs when it chooses. The space exponent is the weaker of the two.
 */
public class ComplexityMetrics extends MetricsCalculator {

    /** Average CPU draw assumed when converting runtime into energy, in watts. */
    private static final double CPU_WATTS = 100.0;

    /** Average memory draw assumed, in watts per gigabyte held. */
    private static final double MEMORY_WATTS_PER_GB = 5.0;

    /** Grid carbon intensity used for the CO2 estimate, in grams per kWh. */
    private static final double GRAMS_CO2_PER_KWH = 475.0;

    private List<ScalingSample> scalingSamples = Collections.emptyList();

    public ComplexityMetrics(List<Double> actualValues, List<Double> predictedValues,
                             String algorithmName, long executionTimeMs, long memoryUsedBytes) {
        super(actualValues, predictedValues, algorithmName, executionTimeMs, memoryUsedBytes);
    }

    /** Cost measured at several dataset sizes, the input to metrics 16 and 17. */
    public void setScalingSamples(List<ScalingSample> scalingSamples) {
        this.scalingSamples = scalingSamples == null ? Collections.emptyList() : scalingSamples;
    }

    @Override
    public String getMetricCategory() {
        return "Complexity Metrics (16-18)";
    }

    @Override
    public Map<String, Object> calculateAllMetrics() {
        Map<String, Object> results = new LinkedHashMap<>();
        results.put("16. Time Complexity", calculateTimeComplexity());
        results.put("17. Space Complexity", calculateSpaceComplexity());
        results.put("18. Energy Complexity", calculateEnergyComplexity());
        return results;
    }

    /**
     * 16. Time complexity: the fitted exponent k such that runtime grows as n^k.
     */
    public Object calculateTimeComplexity() {
        if (scalingSamples.size() < 2) {
            return NOT_APPLICABLE; // need at least two sizes to see a trend
        }

        double[] sizes = new double[scalingSamples.size()];
        double[] costs = new double[scalingSamples.size()];
        for (int i = 0; i < scalingSamples.size(); i++) {
            sizes[i] = scalingSamples.get(i).getSampleCount();
            costs[i] = Math.max(1.0, scalingSamples.get(i).getElapsedMs());
        }

        double exponent = fitLogLogSlope(sizes, costs);
        if (Double.isNaN(exponent)) {
            return NOT_APPLICABLE;
        }

        Map<String, Object> detail = new LinkedHashMap<>();
        detail.put("Summary", describe(exponent));
        detail.put("Fitted Exponent k", round(exponent, 3));
        detail.put("Interpretation", interpret(exponent));
        for (ScalingSample sample : scalingSamples) {
            detail.put("  n=" + sample.getSampleCount(), sample.getElapsedMs() + " ms");
        }
        detail.put("Measured Runtime (ms)", executionTimeMs);
        detail.put("Time per Sample (ms)", perSample(executionTimeMs));
        detail.put("Caveat", "exponent fitted from " + scalingSamples.size()
                + " sizes; an estimate, not an analytical bound");
        return detail;
    }

    /**
     * 17. Space complexity: the fitted exponent k such that memory grows as n^k.
     */
    public Object calculateSpaceComplexity() {
        if (scalingSamples.size() < 2) {
            return NOT_APPLICABLE;
        }

        List<Double> sizeList = new ArrayList<>();
        List<Double> costList = new ArrayList<>();
        for (ScalingSample sample : scalingSamples) {
            if (sample.getMemoryBytes() > 0) {
                sizeList.add((double) sample.getSampleCount());
                costList.add((double) sample.getMemoryBytes());
            }
        }
        if (sizeList.size() < 2) {
            return NOT_APPLICABLE; // memory readings were not usable
        }

        double[] sizes = sizeList.stream().mapToDouble(Double::doubleValue).toArray();
        double[] costs = costList.stream().mapToDouble(Double::doubleValue).toArray();
        double exponent = fitLogLogSlope(sizes, costs);
        if (Double.isNaN(exponent)) {
            return NOT_APPLICABLE;
        }

        Map<String, Object> detail = new LinkedHashMap<>();
        detail.put("Summary", describe(exponent));
        detail.put("Fitted Exponent k", round(exponent, 3));
        detail.put("Interpretation", interpret(exponent));
        for (ScalingSample sample : scalingSamples) {
            detail.put("  n=" + sample.getSampleCount(),
                    round(sample.getMemoryBytes() / (1024.0 * 1024.0), 2) + " MB");
        }
        detail.put("Measured Memory (MB)", round(memoryUsedBytes / (1024.0 * 1024.0), 2));
        detail.put("Memory per Sample (KB)", hasData()
                ? round(memoryUsedBytes / (1024.0 * sampleCount()), 2) : 0.0);
        detail.put("Caveat", "managed-runtime memory readings are noisy; weaker than the time fit");
        return detail;
    }

    /**
     * 18. Energy complexity: energy actually drawn by this run, from the
     * measured runtime and memory footprint.
     */
    public Object calculateEnergyComplexity() {
        double hours = executionTimeMs / 3600000.0;
        double memoryGb = Math.max(0, memoryUsedBytes) / (1024.0 * 1024.0 * 1024.0);
        double cpuEnergyWh = hours * CPU_WATTS;
        double memoryEnergyWh = hours * (MEMORY_WATTS_PER_GB * memoryGb);
        double kWh = (cpuEnergyWh + memoryEnergyWh) / 1000.0;

        double perSampleMicroJoules = hasData()
                ? (kWh * 3.6e12) / sampleCount() : 0.0;

        Map<String, Object> detail = new LinkedHashMap<>();
        detail.put("Summary", String.format("%.3f uJ/sample", perSampleMicroJoules));
        detail.put("Energy per Sample (microjoules)", round(perSampleMicroJoules, 3));
        detail.put("Total Energy (kWh)", String.format("%.9f", kWh));
        detail.put("CO2 Equivalent (g)", String.format("%.6f", kWh * GRAMS_CO2_PER_KWH));
        detail.put("From", executionTimeMs + " ms at " + (int) CPU_WATTS + " W CPU plus "
                + round(memoryGb * 1024, 2) + " MB at " + (int) MEMORY_WATTS_PER_GB + " W/GB");
        detail.put("Caveat", "CPU and memory draw are assumed rates, not instrument readings");
        return detail;
    }

    /**
     * Least-squares slope of log(cost) against log(size): the exponent k in
     * cost proportional to n^k.
     */
    private double fitLogLogSlope(double[] sizes, double[] costs) {
        int n = sizes.length;
        if (n < 2) {
            return Double.NaN;
        }

        double sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
        for (int i = 0; i < n; i++) {
            if (sizes[i] <= 0 || costs[i] <= 0) {
                return Double.NaN;
            }
            double x = Math.log(sizes[i]);
            double y = Math.log(costs[i]);
            sumX += x;
            sumY += y;
            sumXY += x * y;
            sumXX += x * x;
        }

        double denominator = (n * sumXX) - (sumX * sumX);
        if (Math.abs(denominator) < 1e-12) {
            return Double.NaN;
        }
        return ((n * sumXY) - (sumX * sumY)) / denominator;
    }

    /** Render the fitted exponent in the familiar notation. */
    private String describe(double exponent) {
        double k = round(exponent, 2);
        if (k <= 0.15) return "O(1) measured";
        if (k <= 0.6) return "O(n^" + k + ") measured, sub-linear";
        if (k <= 1.2) return "O(n) measured";
        if (k <= 1.6) return "O(n log n) measured";
        return "O(n^" + k + ") measured";
    }

    private String interpret(double exponent) {
        double k = round(exponent, 2);
        if (k <= 0.6) return "cost barely grows with the dataset";
        if (k <= 1.2) return "cost grows roughly in step with the dataset";
        if (k <= 1.6) return "cost grows a little faster than the dataset";
        if (k <= 2.3) return "cost grows about with the square of the dataset";
        return "cost grows steeply; doubling the data costs far more than double";
    }

    private double perSample(long total) {
        return hasData() ? round(total / (double) sampleCount(), 3) : 0.0;
    }
}
