package metrics;

/**
 * MetricsResult - Data container for ONE metric outcome of ONE algorithm.
 *
 * Fields (per project spec): metricName, value, status.
 *   status = "Calculated"      -> value holds the computed metric
 *   status = "Not Applicable"  -> the metric does not apply to this algorithm
 *
 * The full run produces 72 of these objects (4 algorithms x 18 metrics).
 *
 * `value` is typed as Object because the 18 metrics are not all numeric:
 * metrics 1-9 are numbers, 10-12 are design scores with labels, and 13-18 are
 * composite values (mean +/- std, confidence intervals, Big-O notation).
 */
public class MetricsResult {

    public static final String STATUS_CALCULATED = "Calculated";
    public static final String STATUS_NOT_APPLICABLE = "Not Applicable";

    private final String metricName;
    private final Object value;
    private final String status;

    public MetricsResult(String metricName, Object value, String status) {
        this.metricName = metricName;
        this.value = value;
        this.status = status;
    }

    /** Build a result, deriving the status from the value itself. */
    public static MetricsResult of(String metricName, Object value) {
        boolean notApplicable = value == null
                || STATUS_NOT_APPLICABLE.equals(value)
                || (value instanceof Double && !Double.isFinite((Double) value));

        return notApplicable
                ? new MetricsResult(metricName, STATUS_NOT_APPLICABLE, STATUS_NOT_APPLICABLE)
                : new MetricsResult(metricName, value, STATUS_CALCULATED);
    }

    public String getMetricName() {
        return metricName;
    }

    public Object getValue() {
        return value;
    }

    public String getStatus() {
        return status;
    }

    public boolean isApplicable() {
        return STATUS_CALCULATED.equals(status);
    }

    /** Printable form of the value ("Not Applicable" when the metric does not apply). */
    public String getDisplayValue() {
        return isApplicable() ? String.valueOf(value) : STATUS_NOT_APPLICABLE;
    }

    /** Numeric value when this metric is a plain number, otherwise NaN. */
    public double getNumericValue() {
        if (isApplicable() && value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        return Double.NaN;
    }

    @Override
    public String toString() {
        return metricName + " = " + getDisplayValue() + " [" + status + "]";
    }
}
