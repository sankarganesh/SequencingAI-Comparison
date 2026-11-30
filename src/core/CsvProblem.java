package core;

import java.io.*;
import java.util.*;

/**
 * CsvProblem - a problem whose data is already numeric in a CSV file.
 * Columns are found by header name, so column order does not matter.
 */
public class CsvProblem implements Problem {

    private final String name;
    private final String source;
    private final String filePath;
    private final String labelColumn;
    private final String targetColumn;
    private final String[] featureColumns;
    private final double classificationThreshold;
    private final String positiveClassLabel;

    public CsvProblem(String name, String source, String filePath,
                      String labelColumn, String targetColumn, String[] featureColumns,
                      double classificationThreshold, String positiveClassLabel) {
        this.classificationThreshold = classificationThreshold;
        this.positiveClassLabel = positiveClassLabel;
        this.name = name;
        this.source = source;
        this.filePath = filePath;
        this.labelColumn = labelColumn;
        this.targetColumn = targetColumn;
        this.featureColumns = featureColumns;
    }

    @Override
    public double getClassificationThreshold() {
        return classificationThreshold;
    }

    @Override
    public String getPositiveClassLabel() {
        return positiveClassLabel;
    }

    @Override
    public String getName() {
        return name;
    }

    @Override
    public String getSource() {
        return source;
    }

    @Override
    public Dataset load() throws IOException {
        Dataset dataset = new Dataset(featureColumns, targetColumn);

        try (BufferedReader reader = new BufferedReader(new FileReader(filePath))) {
            String headerLine = readNonEmptyLine(reader);
            if (headerLine == null) {
                throw new IOException(filePath + " is empty");
            }

            String[] header = CsvUtil.split(headerLine);
            int labelIndex = CsvUtil.indexOf(header, labelColumn);
            int targetIndex = CsvUtil.indexOf(header, targetColumn);
            int[] featureIndices = new int[featureColumns.length];
            for (int f = 0; f < featureColumns.length; f++) {
                featureIndices[f] = CsvUtil.indexOf(header, featureColumns[f]);
                if (featureIndices[f] < 0) {
                    throw new IOException("Column not found in " + filePath + ": " + featureColumns[f]);
                }
            }
            if (targetIndex < 0) {
                throw new IOException("Target column not found in " + filePath + ": " + targetColumn);
            }

            String line;
            while ((line = reader.readLine()) != null) {
                if (line.trim().isEmpty()) {
                    continue;
                }
                String[] parts = CsvUtil.split(line);

                try {
                    double target = Double.parseDouble(parts[targetIndex].trim());
                    double[] features = new double[featureIndices.length];
                    for (int f = 0; f < featureIndices.length; f++) {
                        features[f] = Double.parseDouble(parts[featureIndices[f]].trim());
                    }

                    String label = (labelIndex >= 0 && labelIndex < parts.length)
                            ? parts[labelIndex].trim() : "record";
                    dataset.addRecord(new DataRecord(label, features, target));
                } catch (NumberFormatException | ArrayIndexOutOfBoundsException e) {
                    // Row carries a blank or non-numeric value; skip it
                }
            }
        }

        return dataset;
    }

    private String readNonEmptyLine(BufferedReader reader) throws IOException {
        String line;
        while ((line = reader.readLine()) != null) {
            if (!line.trim().isEmpty()) {
                return line;
            }
        }
        return null;
    }
}
