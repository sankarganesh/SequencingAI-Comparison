package problems.aqi;

import core.*;

/**
 * Air Quality Index - this problem's definition.
 *
 * A problem is just its data file, its target column and its feature columns.
 * Holding that here rather than inside Main keeps each problem self-contained
 * and lets a reader see one problem without reading the runner.
 */
public final class AqiProblem {

    private AqiProblem() {
    }

    public static Problem create() {
        return new CsvProblem(
                "Air Quality Index",
                "Open-Meteo Air Quality API (CAMS), pulled 21 Nov 2026",
                "data/aqi/aqidata.csv", "CityName", "AQI",
                new String[]{"PM25", "PM10"},
                150.0, "unhealthy air (AQI >= 150)");
    }
}
