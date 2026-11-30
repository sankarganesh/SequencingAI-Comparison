package core;

import java.util.ArrayList;
import java.util.List;

/** Predictions produced by one algorithm on one problem, with error summaries. */
public class AlgorithmResult {

    private final String algorithmName;
    private final List<Double> predictions = new ArrayList<>();
    private final List<Double> actuals = new ArrayList<>();

    public AlgorithmResult(String algorithmName) {
        this.algorithmName = algorithmName;
    }

    public void addPrediction(double predicted, double actual) {
        predictions.add(predicted);
        actuals.add(actual);
    }

    public String getAlgorithmName() {
        return algorithmName;
    }

    public List<Double> getPredictions() {
        return predictions;
    }

    public List<Double> getActuals() {
        return actuals;
    }

    public int getSize() {
        return predictions.size();
    }

    public double getMSE() {
        if (predictions.isEmpty()) return 0;
        double sum = 0;
        for (int i = 0; i < predictions.size(); i++) {
            double error = predictions.get(i) - actuals.get(i);
            sum += error * error;
        }
        return sum / predictions.size();
    }

    public double getMAE() {
        if (predictions.isEmpty()) return 0;
        double sum = 0;
        for (int i = 0; i < predictions.size(); i++) {
            sum += Math.abs(predictions.get(i) - actuals.get(i));
        }
        return sum / predictions.size();
    }

    public double getRMSE() {
        return Math.sqrt(getMSE());
    }

    public double getR2Score() {
        if (predictions.isEmpty()) return 0;
        double meanActual = actuals.stream().mapToDouble(Double::doubleValue).average().orElse(0);
        double residualSum = 0;
        double totalSum = 0;
        for (int i = 0; i < predictions.size(); i++) {
            residualSum += Math.pow(actuals.get(i) - predictions.get(i), 2);
            totalSum += Math.pow(actuals.get(i) - meanActual, 2);
        }
        return totalSum == 0 ? 0 : 1 - (residualSum / totalSum);
    }
}
