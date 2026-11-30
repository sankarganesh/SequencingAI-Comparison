package problems.agentcomm;

import core.*;

import java.io.*;

/**
 * InsuranceProblem - agent communication quality in insurance, from real
 * customer reviews of French insurers (avis-assurance.fr).
 *
 * Each review is turned into numeric features by FrenchReviewFeatures; the
 * target is the rating the customer themselves gave, from 1 to 5.
 */
public class InsuranceProblem implements Problem {

    private final String filePath;
    private int skippedRows;

    public InsuranceProblem(String filePath) {
        this.filePath = filePath;
    }

    @Override
    public String getName() {
        return "Insurance Agent Communication";
    }

    @Override
    public String getSource() {
        return "avis-assurance.fr customer reviews of French insurers; "
                + "text features via a corpus-validated French lexicon";
    }

    @Override
    public double getClassificationThreshold() {
        return 4.0; // a rating of 4 or 5 counts as a satisfied customer
    }

    @Override
    public String getPositiveClassLabel() {
        return "satisfied customer (rating >= 4)";
    }

    public int getSkippedRows() {
        return skippedRows;
    }

    @Override
    public Dataset load() throws IOException {
        Dataset dataset = new Dataset(FrenchReviewFeatures.FEATURE_NAMES, "Rating");
        skippedRows = 0;

        try (BufferedReader reader = new BufferedReader(new FileReader(filePath))) {
            String headerLine = null;
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.trim().isEmpty()) {
                    headerLine = line;
                    break;
                }
            }
            if (headerLine == null) {
                throw new IOException(filePath + " is empty");
            }

            String[] header = CsvUtil.split(headerLine);
            int textIndex = CsvUtil.indexOf(header, "review_text");
            int ratingIndex = CsvUtil.indexOf(header, "rating");
            int insurerIndex = CsvUtil.indexOf(header, "insurer");

            if (textIndex < 0 || ratingIndex < 0) {
                throw new IOException("Expected review_text and rating columns in " + filePath);
            }

            while ((line = reader.readLine()) != null) {
                if (line.trim().isEmpty()) {
                    continue;
                }

                String[] parts = CsvUtil.split(line);
                if (parts.length <= Math.max(textIndex, ratingIndex)) {
                    skippedRows++;
                    continue;
                }

                try {
                    double rating = Double.parseDouble(parts[ratingIndex].trim());
                    String text = parts[textIndex].trim();
                    if (text.isEmpty()) {
                        skippedRows++;
                        continue;
                    }

                    String insurer = (insurerIndex >= 0 && insurerIndex < parts.length)
                            ? parts[insurerIndex].trim() : "insurer";
                    dataset.addRecord(new DataRecord(
                            insurer, FrenchReviewFeatures.extract(text), rating));
                } catch (NumberFormatException e) {
                    skippedRows++;
                }
            }
        }

        return dataset;
    }
}
