package core;

import java.util.List;

/**
 * SequencePredictor - the contract shared by the four sequencing AI algorithms
 * under study: SSD, Quiet-STaR, ReST-MCTS and Lookahead Decoding.
 *
 * One implementation of each is used for every problem, so a difference in
 * results reflects the problem and not a difference in the code.
 */
public interface SequencePredictor {

    String getName();

    void train(Dataset dataset);

    /** Predict the target for every record, using features only. */
    AlgorithmResult predict(Dataset dataset);

    long getTrainingTime();

    /** Per-epoch training objective, used by Metric 3. */
    List<Double> getLossHistory();

    int getEpochs();

    /** Reset learned state so the same instance can be reused on a new problem. */
    void reset();

    /**
     * Number of learned parameters the trained model holds. Used by Metric 10:
     * the fewer values a reader must inspect to follow a decision, the more
     * explainable the model. Counted from the structures actually allocated,
     * not declared.
     */
    int getParameterCount();

    /** Source file whose length Metric 11 measures. */
    default String getSourceFileName() {
        return getClass().getSimpleName() + ".java";
    }

    /**
     * Iteration at which the objective stopped moving by more than
     * RELATIVE_TOLERANCE for STABLE_EPOCHS_REQUIRED consecutive epochs,
     * or -1 if it never settled within the budget.
     */
    default int getConvergenceIteration() {
        List<Double> history = getLossHistory();
        if (history == null || history.size() < STABLE_EPOCHS_REQUIRED + 1) {
            return -1;
        }

        int stableEpochs = 0;
        for (int i = 1; i < history.size(); i++) {
            double previous = history.get(i - 1);
            double current = history.get(i);
            if (!Double.isFinite(previous) || !Double.isFinite(current)) {
                stableEpochs = 0;
                continue;
            }

            double denominator = Math.max(Math.abs(previous), 1e-12);
            if (Math.abs(previous - current) / denominator < RELATIVE_TOLERANCE) {
                stableEpochs++;
                if (stableEpochs >= STABLE_EPOCHS_REQUIRED) {
                    return i + 1;
                }
            } else {
                stableEpochs = 0;
            }
        }
        return -1;
    }

    double RELATIVE_TOLERANCE = 1e-4;
    int STABLE_EPOCHS_REQUIRED = 3;

    /**
     * Training budget shared by all four algorithms, so none is advantaged by
     * being given more passes over the data. At 100 epochs most algorithms were
     * still improving when the budget ran out, which made Metric 3 report
     * "not converged" for reasons of budget rather than behaviour.
     */
    int DEFAULT_EPOCHS = 500;
}
