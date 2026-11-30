package algorithms;

import core.*;

import java.util.*;

/**
 * Selective State Space Duality (SSD).
 *
 * The model keeps a bank of states. Each state holds a centroid in feature
 * space and an output value. A prediction is the selectively gated blend of
 * those state values: states lying near the query dominate, distant ones are
 * damped out by the selectivity term. That gating is the "selective" half; the
 * state bank evolving under training is the "state space" half.
 *
 * Training updates state values by gradient descent and drags each centroid a
 * little towards the inputs it answers for.
 */
public class SelectiveStateSpaceDuality implements SequencePredictor {

    private static final int STATE_COUNT = 64;
    private static final double SELECTIVITY = 1.0;
    private static final double VALUE_LEARNING_RATE = 0.20;
    private static final double CENTROID_LEARNING_RATE = 0.02;
    private static final int EPOCHS = DEFAULT_EPOCHS;

    /** Epochs after which the step size has halved; see QuietSTaR for the reason. */
    private static final double DECAY_EPOCHS = 60.0;
    private static final long SEED = 11L;

    private double[][] stateCentroids;
    private double[] stateValues;
    private final List<Double> lossHistory = new ArrayList<>();
    private long trainingStartTime;
    private long trainingEndTime;

    @Override
    public String getName() {
        return "SSD";
    }

    @Override
    public void reset() {
        stateCentroids = null;
        stateValues = null;
        lossHistory.clear();
    }

    @Override
    public void train(Dataset dataset) {
        trainingStartTime = System.currentTimeMillis();
        lossHistory.clear();

        List<DataRecord> records = new ArrayList<>(dataset.getRecords());
        int dimensions = dataset.getFeatureCount();
        // Cap capacity against sample count. With one state per record the model
        // becomes a lookup table and reports a perfect score that means nothing.
        int stateCount = Math.max(2, Math.min(STATE_COUNT, records.size() / 3));

        stateCentroids = new double[stateCount][dimensions];
        stateValues = new double[stateCount];

        // Seed each state from an actual observation, spread evenly through the data
        Random random = new Random(SEED);
        List<DataRecord> shuffled = new ArrayList<>(records);
        Collections.shuffle(shuffled, random);
        for (int s = 0; s < stateCount; s++) {
            DataRecord seed = shuffled.get(s % shuffled.size());
            stateCentroids[s] = seed.getFeatures().clone();
            stateValues[s] = seed.getTarget();
        }

        Random order = new Random(SEED + 1);

        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            // Fresh visiting order each epoch, so the records seen last do not
            // decide where the state values finish.
            Collections.shuffle(records, order);
            double squaredError = 0;
            double decay = 1.0 / (1.0 + epoch / DECAY_EPOCHS);
            double stepValue = VALUE_LEARNING_RATE * decay;
            double stepCentroid = CENTROID_LEARNING_RATE * decay;

            for (DataRecord record : records) {
                double[] gates = computeGates(record.getFeatures());
                double gateSum = 0;
                for (double gate : gates) {
                    gateSum += gate;
                }
                if (gateSum <= 0) {
                    continue;
                }

                double prediction = 0;
                for (int s = 0; s < stateValues.length; s++) {
                    prediction += gates[s] * stateValues[s];
                }
                prediction /= gateSum;

                double error = prediction - record.getTarget();
                if (!Double.isFinite(error)) {
                    continue; // skip a degenerate update rather than propagate it
                }
                squaredError += error * error;

                // Each state is corrected in proportion to how much it was used
                for (int s = 0; s < stateValues.length; s++) {
                    double share = gates[s] / gateSum;
                    stateValues[s] -= stepValue * error * share;

                    for (int d = 0; d < dimensions; d++) {
                        stateCentroids[s][d] += stepCentroid * share
                                * (record.getFeatures()[d] - stateCentroids[s][d]);
                    }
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
            result.addPrediction(predictOne(record.getFeatures()), record.getTarget());
        }
        return result;
    }

    private double predictOne(double[] features) {
        if (stateValues == null) {
            return 0.0;
        }

        double[] gates = computeGates(features);
        double gateSum = 0;
        double weighted = 0;
        for (int s = 0; s < stateValues.length; s++) {
            gateSum += gates[s];
            weighted += gates[s] * stateValues[s];
        }
        return gateSum > 0 ? weighted / gateSum : 0.0;
    }

    /** Selective gate: states close to the query in feature space stay open. */
    private double[] computeGates(double[] features) {
        double[] gates = new double[stateCentroids.length];
        int dimensions = features.length;

        for (int s = 0; s < stateCentroids.length; s++) {
            double squaredDistance = 0;
            for (int d = 0; d < dimensions; d++) {
                double difference = features[d] - stateCentroids[s][d];
                squaredDistance += difference * difference;
            }
            gates[s] = Math.exp(-SELECTIVITY * squaredDistance / Math.max(1, dimensions));
        }
        return gates;
    }

    @Override
    public int getParameterCount() {
        if (stateValues == null) {
            return 0;
        }
        // one output value per state, plus the coordinates of each centroid
        return stateValues.length + (stateCentroids.length * stateCentroids[0].length);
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
