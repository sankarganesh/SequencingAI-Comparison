package core;

import java.io.*;
import java.nio.file.*;
import java.util.*;

/**
 * SourceMetrics - counts effective source lines of an algorithm's own file,
 * for Metric 11. Blank lines, line comments and block comments are excluded so
 * documentation does not inflate the count.
 *
 * Returns -1 when the source is not beside the compiled classes, in which case
 * Metric 11 reports Not Applicable rather than guessing.
 */
public final class SourceMetrics {

    private static final Map<String, Integer> CACHE = new HashMap<>();
    /**
     * Where to look for an algorithm's source. The sources live in packages
     * under src, so the package directory must be searched, not just the root.
     */
    private static final String[] SEARCH_PATHS = {
            "src/algorithms", "src/core", "src/metrics", "src/app",
            "src", ".", ".."
    };

    private SourceMetrics() {
    }

    public static int countCodeLines(String fileName) {
        Integer cached = CACHE.get(fileName);
        if (cached != null) {
            return cached;
        }

        int count = -1;
        for (String directory : SEARCH_PATHS) {
            Path path = Paths.get(directory, fileName);
            if (Files.isReadable(path)) {
                count = count(path);
                break;
            }
        }
        CACHE.put(fileName, count);
        return count;
    }

    private static int count(Path path) {
        int lines = 0;
        boolean inBlockComment = false;

        try (BufferedReader reader = Files.newBufferedReader(path)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String trimmed = line.trim();

                if (inBlockComment) {
                    if (trimmed.contains("*/")) {
                        inBlockComment = false;
                    }
                    continue;
                }
                if (trimmed.isEmpty() || trimmed.startsWith("//")) {
                    continue;
                }
                if (trimmed.startsWith("/*")) {
                    if (!trimmed.contains("*/")) {
                        inBlockComment = true;
                    }
                    continue;
                }
                lines++;
            }
        } catch (IOException e) {
            return -1;
        }
        return lines;
    }
}
