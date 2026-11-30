package problems.fraud;

import core.*;

/**
 * Insurance Fraud Detection - this problem's definition.
 *
 * A problem is just its data file, its target column and its feature columns.
 * Holding that here rather than inside Main keeps each problem self-contained
 * and lets a reader see one problem without reading the runner.
 */
public final class FraudProblem {

    private FraudProblem() {
    }

    public static Problem create() {
        return new CsvProblem(
                "Insurance Fraud Detection",
                "Automobile insurance fraud benchmark (carclaims), 15,420 audited motor claims",
                "data/fraud/frauddata.csv", "PolicyNumber", "FraudFound",
                new String[]{"Age", "Deductible", "DriverRating", "WeekOfMonth",
                        "WeekOfMonthClaimed", "AddressChange-Claim", "AgeOfPolicyHolder",
                        "AgeOfVehicle", "Days:Policy-Accident", "Days:Policy-Claim",
                        "NumberOfCars", "NumberOfSuppliments", "PastNumberOfClaims",
                        "VehiclePrice", "AccidentArea", "AgentType", "Fault",
                        "PoliceReportFiled", "Sex", "WitnessPresent",
                        "BasePolicyCollision", "BasePolicyLiability"},
                0.5, "fraudulent claim");
    }
}
