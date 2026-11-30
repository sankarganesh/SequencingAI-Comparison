package algorithms;

import core.*;

import java.util.*;

/**
 * Lookahead Decoding.
 *
 * The answer is decoded in several passes rather than emitted at once. A beam
 * of candidate values is carried forward; at each pass every candidate is
 * nudged by a set of offsets whose size shrinks as decoding proceeds, giving a
 * coarse-to-fine refinement.
 *
 * The lookahead is what separates this from plain greedy refinement: before a
 * candidate is kept, the decoder simulates the passes still to come and scores
 * the best value reachable from it. A candidate that scores poorly now but
 * leads somewhere better is therefore retained.
 *
 * Scoring uses a linear model over the features, trained by gradient descent.
 */
public class LookaheadDecoding implements SequencePredictor {

    private static final int BEAM_WIDTH = 6;
    private static final int LOOKAHEAD_DEPTH = 4;
    private static final double LEARNING_RATE = 0.02;
    private static final int EPOCHS = DEFAULT_EPOCHS;
    private static final double[] OFFSET_FRACTIONS = {-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0};

    private double[] weights;
    private double bias;
    private double stepSize;

    /**
     * Per-sample updates are scaled by the feature count. Without this the
     * effective step grows with dimensionality and the weights diverge: on the
     * 22-feature fraud problem the model overflowed to infinity within the
     * training budget, while the 2-feature air quality problem was stable.
     */
    private double effectiveLearningRate;

    private final List<Double> lossHistory = new ArrayList<>();
    private long trainingStartTime;
    private long trainingEndTime;

    @Override
    public String getName() {
        return "Lookahead Decoding";
    }

    @Override
    public void reset() {
        weights = null;
        lossHistory.clear();
    }

    @Override
    public void train(Dataset dataset) {
        trainingStartTime = System.currentTimeMillis();
        lossHistory.clear();

        int dimensions = dataset.getFeatureCount();
        weights = new double[dimensions];
        bias = dataset.getMeanTarget();
        stepSize = Math.max(1e-6, dataset.getStdDevTarget());
        effectiveLearningRate = LEARNING_RATE / (1.0 + dimensions);

        List<DataRecord> records = new ArrayList<>(dataset.getRecords());

        Random order = new Random(97L);

        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            Collections.shuffle(records, order);
            double squaredError = 0;

            for (DataRecord record : records) {
                double[] features = record.getFeatures();
                double score = scoreOf(features);
                double error = clip(score - record.getTarget());
                squaredError += error * error;

                bias -= effectiveLearningRate * error;
                for (int d = 0; d < dimensions; d++) {
                    weights[d] -= effectiveLearningRate * error * features[d];
                }
            }

            lossHistory.add(squaredError / Math.max(1, records.size()));
        }

        trainingEndTime = System.currentTimeMillis();
    }

    @Override
    public AlgorithmResult predict(Dataset dataset) {
        AlgorithmResult result = new AlgorithmResult(getName());
        for (DataRecord record : dataset.getRecords()) {
            result.addPrediction(decode(record.getFeatures()), record.getTarget());
        }
        return result;
    }

    /** Beam search with lookahead over successively finer offsets. */
    private double decode(double[] features) {
        if (weights == null) {
            return bias;
        }

        double anchor = scoreOf(features);
        List<Double> beam = new ArrayList<>();
        beam.add(anchor);

        for (int pass = 0; pass < LOOKAHEAD_DEPTH; pass++) {
            double step = stepSize / Math.pow(2, pass);
            List<double[]> scored = new ArrayList<>();

            for (double candidate : beam) {
                for (double fraction : OFFSET_FRACTIONS) {
                    double value = candidate + fraction * step;
                    // Score this candidate by what the remaining passes could reach
                    double reachable = lookahead(value, anchor, pass + 1);
                    scored.add(new double[]{value, reachable});
                }
            }

            scored.sort((a, b) -> Double.compare(b[1], a[1]));
            beam.clear();
            for (int i = 0; i < Math.min(BEAM_WIDTH, scored.size()); i++) {
                beam.add(scored.get(i)[0]);
            }
        }

        double best = beam.isEmpty() ? anchor : beam.get(0);
        double bestScore = quality(best, anchor);
        for (double candidate : beam) {
            double candidateScore = quality(candidate, anchor);
            if (candidateScore > bestScore) {
                bestScore = candidateScore;
                best = candidate;
            }
        }
        return best;
    }

    /**
     * Best quality reachable from this value within the passes that remain.
     * This is the forward simulation the algorithm is named for.
     */
    private double lookahead(double value, double anchor, int pass) {
        double best = quality(value, anchor);
        double current = value;

        for (int remaining = pass; remaining < LOOKAHEAD_DEPTH; remaining++) {
            double step = stepSize / Math.pow(2, remaining);
            double bestNext = current;
            double bestNextQuality = quality(current, anchor);

            for (double fraction : OFFSET_FRACTIONS) {
                double candidate = current + fraction * step;
                double candidateQuality = quality(candidate, anchor);
                if (candidateQuality > bestNextQuality) {
                    bestNextQuality = candidateQuality;
                    bestNext = candidate;
                }
            }

            current = bestNext;
            best = Math.max(best, bestNextQuality);
        }
        return best;
    }

    /** How good a candidate looks against the learned score for these features. */
    private double quality(double value, double anchor) {
        double deviation = (value - anchor) / Math.max(1e-9, stepSize);
        return -deviation * deviation;
    }

    /** Keep a diverging update from running away to infinity. */
    private double clip(double error) {
        if (!Double.isFinite(error)) {
            return 0.0;
        }
        double bound = Math.max(1.0, 1000.0 * stepSize);
        return Math.max(-bound, Math.min(bound, error));
    }

    private double scoreOf(double[] features) {
        double score = bias;
        for (int d = 0; d < features.length && d < weights.length; d++) {
            score += weights[d] * features[d];
        }
        return Double.isFinite(score) ? score : bias;
    }

    @Override
    public int getParameterCount() {
        return weights == null ? 0 : weights.length + 1; // weights plus bias
    }

    @Override
    public long getTrainingTime() {
        return trainingEndTime - trainingStartTime;
    }

    @Override
    public List<Double> getLossHistory() {
        return lossHistory;
    }

    @Override
    public int getEpochs() {
        return EPOCHS;
    }
}
