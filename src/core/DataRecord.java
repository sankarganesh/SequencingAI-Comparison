package core;

import java.util.*;

/** One observation: a label for reporting, its features, and the value to predict. */
public class DataRecord {

    private final String label;
    private double[] features;
    private final double target;

    public DataRecord(String label, double[] features, double target) {
        this.label = label;
        this.features = features;
        this.target = target;
    }

    public String getLabel() {
        return label;
    }

    public double[] getFeatures() {
        return features;
    }

    public void setFeatures(double[] features) {
        this.features = features;
    }

    public double getTarget() {
        return target;
    }
}
