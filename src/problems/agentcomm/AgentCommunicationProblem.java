package problems.agentcomm;

import core.*;

/**
 * Insurance Agent Communication - this problem's definition.
 *
 * Unlike the other five, this one does not read a numeric CSV. Its source is
 * French review text, which InsuranceProblem turns into numeric features
 * through FrenchReviewFeatures before any algorithm sees it.
 */
public final class AgentCommunicationProblem {

    private AgentCommunicationProblem() {
    }

    public static Problem create() {
        return new InsuranceProblem("data/agentcomm/insurance_reviews.csv");
    }
}
