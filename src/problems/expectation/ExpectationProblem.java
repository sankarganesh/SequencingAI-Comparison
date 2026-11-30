package problems.expectation;

import core.*;

/**
 * Insurance Customer Expectation - this problem's definition.
 *
 * A problem is just its data file, its target column and its feature columns.
 * Holding that here rather than inside Main keeps each problem self-contained
 * and lets a reader see one problem without reading the runner.
 */
public final class ExpectationProblem {

    private ExpectationProblem() {
    }

    public static Problem create() {
        return new CsvProblem(
                "Insurance Customer Expectation",
                "CoIL Challenge 2000 benchmark (Sentient Machine Research), real Dutch "
                        + "insurer customer records; 85 attributes, natural take-up rate 5.97%",
                "data/expectation/expectationdata.csv", "CustomerId", "PolicyTakeUp",
                new String[]{"MOSTYPE", "MAANTHUI", "MGEMOMV", "MGEMLEEF", "MOSHOOFD", "MGODRK",
                        "MGODPR", "MGODOV", "MGODGE", "MRELGE", "MRELSA", "MRELOV",
                        "MFALLEEN", "MFGEKIND", "MFWEKIND", "MOPLHOOG", "MOPLMIDD", "MOPLLAAG",
                        "MBERHOOG", "MBERZELF", "MBERBOER", "MBERMIDD", "MBERARBG", "MBERARBO",
                        "MSKA", "MSKB1", "MSKB2", "MSKC", "MSKD", "MHHUUR",
                        "MHKOOP", "MAUT1", "MAUT2", "MAUT0", "MZFONDS", "MZPART",
                        "MINKM30", "MINK3045", "MINK4575", "MINK7512", "MINK123M", "MINKGEM",
                        "MKOOPKLA", "PWAPART", "PWABEDR", "PWALAND", "PPERSAUT", "PBESAUT",
                        "PMOTSCO", "PVRAAUT", "PAANHANG", "PTRACTOR", "PWERKT", "PBROM",
                        "PLEVEN", "PPERSONG", "PGEZONG", "PWAOREG", "PBRAND", "PZEILPL",
                        "PPLEZIER", "PFIETS", "PINBOED", "PBYSTAND", "AWAPART", "AWABEDR",
                        "AWALAND", "APERSAUT", "ABESAUT", "AMOTSCO", "AVRAAUT", "AAANHANG",
                        "ATRACTOR", "AWERKT", "ABROM", "ALEVEN", "APERSONG", "AGEZONG",
                        "AWAOREG", "ABRAND", "AZEILPL", "APLEZIER", "AFIETS", "AINBOED",
                        "ABYSTAND"},
                0.5, "customer takes up the policy");
    }
}
