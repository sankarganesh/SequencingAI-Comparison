package core;

import java.io.IOException;

/**
 * Problem - one real-world task the four algorithms are compared on.
 * Each problem supplies its own data; the algorithms and metrics are shared,
 * which is what makes results comparable across problems.
 */
public interface Problem {

    String getName();

    /** Short note on the source of the data, printed in the report. */
    String getSource();

    Dataset load() throws IOException;

    /**
     * Value at or above which a record counts as the positive class for
     * metrics 4-6. Return NaN to split at the median instead.
     */
    double getClassificationThreshold();

    /** What the positive class means, for the report. */
    String getPositiveClassLabel();
}
