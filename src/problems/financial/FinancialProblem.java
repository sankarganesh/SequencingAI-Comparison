package problems.financial;

import core.*;

/**
 * Financial Inclusion - this problem's definition.
 *
 * A problem is just its data file, its target column and its feature columns.
 * Holding that here rather than inside Main keeps each problem self-contained
 * and lets a reader see one problem without reading the runner.
 */
public final class FinancialProblem {

    private FinancialProblem() {
    }

    public static Problem create() {
        return new CsvProblem(
                "Financial Inclusion",
                "World Bank Global Findex and World Development Indicators",
                "data/financial/financialdata.csv", "CountryName", "AccountOwnership",
                new String[]{"ATMsPer100k", "BranchesPer100k", "GDPPerCapita",
                        "MobileSubsPer100", "InternetUsersPct", "UrbanPopPct"},
                50.0, "majority of adults banked (>= 50%)");
    }
}
