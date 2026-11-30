package core;

import java.util.*;

/** Small CSV helpers shared by the problem loaders. */
public final class CsvUtil {

    private CsvUtil() {
    }

    /** Split a CSV line, honouring double-quoted fields that contain commas. */
    public static String[] split(String line) {
        List<String> fields = new ArrayList<>();
        StringBuilder current = new StringBuilder();
        boolean inQuotes = false;

        for (char c : line.toCharArray()) {
            if (c == '"') {
                inQuotes = !inQuotes;
            } else if (c == ',' && !inQuotes) {
                fields.add(current.toString());
                current.setLength(0);
            } else {
                current.append(c);
            }
        }
        fields.add(current.toString());
        return fields.toArray(new String[0]);
    }

    /** Index of a column by header name, case-insensitive; -1 when absent. */
    public static int indexOf(String[] header, String name) {
        if (name == null) {
            return -1;
        }
        for (int i = 0; i < header.length; i++) {
            if (header[i].trim().replace("﻿", "").equalsIgnoreCase(name)) {
                return i;
            }
        }
        return -1;
    }
}
