package problems.agentcomm;

import core.*;

import java.io.*;
import java.util.*;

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
        Dataset dataset = new Dataset(gridNames(), "Rating");
        List<DataRecord> loaded = new ArrayList<>();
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
                    loaded.add(new DataRecord(
                            insurer, gridSlice(FrenchReviewFeatures.extract(text)), rating));
                } catch (NumberFormatException e) {
                    skippedRows++;
                }
            }
        }

        for (DataRecord r : gridSubsample(loaded)) {
            dataset.addRecord(r);
        }

        return dataset;
    }

    /* ---- TEMPORARY grid harness: restore from InsuranceProblem.java.grid_bak ---- */

    private static int gridFeatureCount() {
        int all = FrenchReviewFeatures.FEATURE_NAMES.length;
        return Math.max(1, Math.min(all, Integer.getInteger("grid.features", all)));
    }

    private static String[] gridNames() {
        int n = gridFeatureCount();
        String[] out = new String[n];
        System.arraycopy(FrenchReviewFeatures.FEATURE_NAMES, 0, out, 0, n);
        return out;
    }

    private static double[] gridSlice(double[] full) {
        int n = gridFeatureCount();
        double[] out = new double[n];
        System.arraycopy(full, 0, out, 0, n);
        return out;
    }

    /** Even stride across the file so every insurer stays represented. */
    private static List<DataRecord> gridSubsample(List<DataRecord> all) {
        int want = Integer.getInteger("grid.records", all.size());
        if (want >= all.size() || want <= 0) {
            return all;
        }
        List<DataRecord> out = new ArrayList<>(want);
        for (int i = 0; i < want; i++) {
            out.add(all.get((int) ((long) i * all.size() / want)));
        }
        return out;
    }
}
