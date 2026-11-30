package core;

import java.util.*;

/**
 * Dataset - a problem's records in a form every algorithm can consume:
 * a numeric feature vector and one numeric target per record.
 */
public class Dataset {

    private final List<DataRecord> records = new ArrayList<>();
    private final String[] featureNames;
    private final String targetName;

    public Dataset(String[] featureNames, String targetName) {
        this.featureNames = featureNames;
        this.targetName = targetName;
    }

    public void addRecord(DataRecord record) {
        records.add(record);
    }

    public List<DataRecord> getRecords() {
        return records;
    }

    public int getSize() {
        return records.size();
    }

    public int getFeatureCount() {
        return featureNames.length;
    }

    public String[] getFeatureNames() {
        return featureNames;
    }

    public String getTargetName() {
        return targetName;
    }

    public List<Double> getTargets() {
        List<Double> targets = new ArrayList<>(records.size());
        for (DataRecord record : records) {
            targets.add(record.getTarget());
        }
        return targets;
    }

    public double getMeanTarget() {
        return records.isEmpty() ? 0.0
                : records.stream().mapToDouble(DataRecord::getTarget).average().orElse(0.0);
    }

    public double getStdDevTarget() {
        if (records.isEmpty()) return 0.0;
        double mean = getMeanTarget();
        double variance = records.stream()
                .mapToDouble(r -> Math.pow(r.getTarget() - mean, 2))
                .average().orElse(0.0);
        return Math.sqrt(variance);
    }

    public double getMinTarget() {
        return records.stream().mapToDouble(DataRecord::getTarget).min().orElse(0.0);
    }

    public double getMaxTarget() {
        return records.stream().mapToDouble(DataRecord::getTarget).max().orElse(0.0);
    }

    /**
     * Split into a training and a test set, stratified on the problem's own
     * class boundary so both halves carry the same proportion of positives.
     * A fixed seed makes the split reproducible.
     *
     * Returns {train, test}.
     */
    public Dataset[] splitStratified(double trainRatio, double threshold, long seed) {
        List<DataRecord> positive = new ArrayList<>();
        List<DataRecord> negative = new ArrayList<>();
        for (DataRecord record : records) {
            (record.getTarget() >= threshold ? positive : negative).add(record);
        }

        Random random = new Random(seed);
        Collections.shuffle(positive, random);
        Collections.shuffle(negative, random);

        Dataset train = new Dataset(featureNames, targetName);
        Dataset test = new Dataset(featureNames, targetName);

        for (List<DataRecord> stratum : Arrays.asList(positive, negative)) {
            int cut = (int) Math.round(stratum.size() * trainRatio);
            // keep at least one record on each side where the stratum allows it
            cut = Math.max(Math.min(cut, stratum.size() - 1), Math.min(1, stratum.size()));
            for (int i = 0; i < stratum.size(); i++) {
                (i < cut ? train : test).addRecord(stratum.get(i));
            }
        }
        return new Dataset[]{train, test};
    }

    /**
     * Column means and standard deviations of this dataset, for standardising
     * another one. The scaler must be fitted on the TRAINING set alone: fitting
     * it on everything would let the test set influence training.
     *
     * Returns {means, deviations}.
     */
    public double[][] computeScaler() {
        int dimensions = getFeatureCount();
        double[] means = new double[dimensions];
        double[] deviations = new double[dimensions];
        if (records.isEmpty()) {
            Arrays.fill(deviations, 1.0);
            return new double[][]{means, deviations};
        }

        for (int d = 0; d < dimensions; d++) {
            double sum = 0;
            for (DataRecord record : records) {
                sum += record.getFeatures()[d];
            }
            means[d] = sum / records.size();

            double squared = 0;
            for (DataRecord record : records) {
                squared += Math.pow(record.getFeatures()[d] - means[d], 2);
            }
            deviations[d] = Math.sqrt(squared / records.size());
            if (deviations[d] < 1e-12) {
                deviations[d] = 1.0;
            }
        }
        return new double[][]{means, deviations};
    }

    /** Apply a scaler fitted elsewhere to this dataset's features. */
    public void applyScaler(double[][] scaler) {
        double[] means = scaler[0];
        double[] deviations = scaler[1];
        for (DataRecord record : records) {
            double[] scaled = record.getFeatures().clone();
            for (int d = 0; d < scaled.length && d < means.length; d++) {
                scaled[d] = (scaled[d] - means[d]) / deviations[d];
            }
            record.setFeatures(scaled);
        }
    }

    /**
     * Standardise every feature column to zero mean and unit variance.
     *
     * This is required, not cosmetic: the financial problem mixes GDP per capita
     * in the tens of thousands with percentages capped at 100, and without
     * scaling the larger column would dominate every distance and gradient.
     * Targets are left in their natural units so predictions stay readable.
     */
    public void standardiseFeatures() {
        int dimensions = getFeatureCount();
        if (records.isEmpty() || dimensions == 0) {
            return;
        }

        double[] means = new double[dimensions];
        double[] deviations = new double[dimensions];

        for (int d = 0; d < dimensions; d++) {
            double sum = 0;
            for (DataRecord record : records) {
                sum += record.getFeatures()[d];
            }
            means[d] = sum / records.size();

            double squaredSum = 0;
            for (DataRecord record : records) {
                squaredSum += Math.pow(record.getFeatures()[d] - means[d], 2);
            }
            deviations[d] = Math.sqrt(squaredSum / records.size());
            if (deviations[d] < 1e-12) {
                deviations[d] = 1.0; // constant column: leave it at zero after centring
            }
        }

        for (DataRecord record : records) {
            double[] scaled = record.getFeatures().clone();
            for (int d = 0; d < dimensions; d++) {
                scaled[d] = (scaled[d] - means[d]) / deviations[d];
            }
            record.setFeatures(scaled);
        }
    }

    /** The first `size` records, used to measure how cost grows with n. */
    public Dataset subset(int size) {
        Dataset part = new Dataset(featureNames, targetName);
        int limit = Math.max(1, Math.min(size, records.size()));
        for (int i = 0; i < limit; i++) {
            part.addRecord(records.get(i));
        }
        return part;
    }

    /** A copy whose feature vectors carry added Gaussian noise (for Metric 8). */
    public Dataset withNoisyFeatures(double sigma, long seed) {
        Random random = new Random(seed);
        Dataset noisy = new Dataset(featureNames, targetName);
        for (DataRecord record : records) {
            double[] features = record.getFeatures().clone();
            for (int d = 0; d < features.length; d++) {
                features[d] += random.nextGaussian() * sigma;
            }
            noisy.addRecord(new DataRecord(record.getLabel(), features, record.getTarget()));
        }
        return noisy;
    }
}
