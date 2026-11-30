package problems.settlement;

import core.*;

/**
 * Claim Settlement Complaints - this problem's definition.
 *
 * A problem is just its data file, its target column and its feature columns.
 * Holding that here rather than inside Main keeps each problem self-contained
 * and lets a reader see one problem without reading the runner.
 */
public final class SettlementProblem {

    private SettlementProblem() {
    }

    public static Problem create() {
        return new CsvProblem(
                "Claim Settlement Complaints",
                "CFPB Consumer Complaint Database (public API); excludes the timely flag, "
                        + "which is recorded with the outcome and would leak it",
                "data/settlement/complaintsdata.csv", "ComplaintId", "ReliefGiven",
                new String[]{"ProductRank", "IssueRank", "StateRank", "ChannelRank",
                        "DaysToCompany", "MonthReceived", "CompanyVolume",
                        "HasSubIssue", "HasTags"},
                0.5, "complaint closed with relief");
    }
}
