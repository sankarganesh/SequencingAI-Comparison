package algorithms;

import core.*;

import java.util.*;

/**
 * Quiet-STaR (Self-Taught Reasoner).
 *
 * Two paths run over a shared hidden representation of the input. The direct
 * path pools the representation as the language model would; the quiet
 * reasoning path weighs the same representation through its own learned
 * weights, standing for the silent intermediate thought. The two are blended
 * and mapped onto the target scale by a learned output head.
 *
 * All weights, including the blend's output head, are trained by gradient
 * descent on the squared error.
 */
public class QuietSTaR implements SequencePredictor {

    private static final int HIDDEN_DIM = 32;
    private static final double ALPHA = 0.6;          // weight on the direct path
    private static final double LEARNING_RATE = 0.02;
    private static final double HEAD_LEARNING_RATE = 0.05;

    /**
     * Epochs after which the step size has halved. Without decay the per-sample
     * updates keep chasing whichever records come last, so the weights left at
     * the end of training depend on the order of the final few samples rather
     * than on the data as a whole. The accumulated epoch loss hides this,
     * because it is measured while the weights are still chasing.
     */
    private static final double DECAY_EPOCHS = 60.0;
    private static final int EPOCHS = DEFAULT_EPOCHS;
    private static final long SEED = 23L;

    private double[][] projection;   // hidden x features
    private double[] reasoningWeights;
    private double outputBias;
    private double outputScale;

    private final List<Double> lossHistory = new ArrayList<>();
    private long trainingStartTime;
    private long trainingEndTime;

    @Override
    public String getName() {
        return "Quiet-STaR";
    }

    @Override
    public void reset() {
        projection = null;
        reasoningWeights = null;
        lossHistory.clear();
    }

    @Override
    public void train(Dataset dataset) {
        trainingStartTime = System.currentTimeMillis();
        lossHistory.clear();

        int dimensions = dataset.getFeatureCount();
        Random random = new Random(SEED);

        projection = new double[HIDDEN_DIM][dimensions];
        reasoningWeights = new double[HIDDEN_DIM];
        for (int h = 0; h < HIDDEN_DIM; h++) {
            for (int d = 0; d < dimensions; d++) {
                projection[h][d] = (random.nextDouble() - 0.5) * 0.5;
            }
            reasoningWeights[h] = (random.nextDouble() - 0.5) * 0.5;
        }

        // Anchor the output head on the observed target distribution
        outputBias = dataset.getMeanTarget();
        outputScale = Math.max(1.0, dataset.getStdDevTarget());

        List<DataRecord> records = new ArrayList<>(dataset.getRecords());
        Random order = new Random(SEED);

        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            // Visit the records in a fresh order each epoch. Walking them in the
            // same sequence every time lets the last few records decide where the
            // weights finish, which is an artefact of ordering, not of the data.
            Collections.shuffle(records, order);
            double squaredError = 0;
            double decay = 1.0 / (1.0 + epoch / DECAY_EPOCHS);
            double stepWeights = LEARNING_RATE * decay;
            double stepHead = HEAD_LEARNING_RATE * decay;

            for (DataRecord record : records) {
                double[] features = record.getFeatures();
                double[] hidden = new double[HIDDEN_DIM];
                double directSignal = 0;
                double reasoningSignal = 0;

                for (int h = 0; h < HIDDEN_DIM; h++) {
                    double sum = 0;
                    for (int d = 0; d < dimensions; d++) {
                        sum += projection[h][d] * features[d];
                    }
                    hidden[h] = Math.tanh(sum);
                    directSignal += hidden[h];
                    reasoningSignal += hidden[h] * reasoningWeights[h];
                }
                directSignal /= HIDDEN_DIM;
                reasoningSignal /= HIDDEN_DIM;

                double blended = ALPHA * directSignal + (1 - ALPHA) * reasoningSignal;
                double prediction = outputBias + outputScale * blended;
                double error = clip(prediction - record.getTarget());
                squaredError += error * error;

                // Output head
                outputBias -= stepHead * error;
                outputScale -= stepHead * error * blended * 0.01;

                // Reasoning path and shared projection
                for (int h = 0; h < HIDDEN_DIM; h++) {
                    double dReasoning = error * outputScale * (1 - ALPHA) * hidden[h] / HIDDEN_DIM;
                    reasoningWeights[h] -= stepWeights * dReasoning;

                    double dHidden = error * outputScale
                            * (ALPHA + (1 - ALPHA) * reasoningWeights[h]) / HIDDEN_DIM;
                    double dPreActivation = dHidden * (1 - hidden[h] * hidden[h]);

                    for (int d = 0; d < dimensions; d++) {
                        projection[h][d] -= stepWeights * dPreActivation * features[d];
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
        if (projection == null) {
            return outputBias;
        }

        double directSignal = 0;
        double reasoningSignal = 0;
        for (int h = 0; h < HIDDEN_DIM; h++) {
            double sum = 0;
            for (int d = 0; d < features.length; d++) {
                sum += projection[h][d] * features[d];
            }
            double activation = Math.tanh(sum);
            directSignal += activation;
            reasoningSignal += activation * reasoningWeights[h];
        }
        directSignal /= HIDDEN_DIM;
        reasoningSignal /= HIDDEN_DIM;

        double prediction = outputBias
                + outputScale * (ALPHA * directSignal + (1 - ALPHA) * reasoningSignal);
        return Double.isFinite(prediction) ? prediction : outputBias;
    }

    private double clip(double error) {
        if (!Double.isFinite(error)) return 0.0;
        return Math.max(-1e6, Math.min(1e6, error));
    }

    @Override
    public int getParameterCount() {
        if (projection == null) {
            return 0;
        }
        // projection matrix + reasoning vector + the two output-head terms
        return (projection.length * projection[0].length) + reasoningWeights.length + 2;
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
