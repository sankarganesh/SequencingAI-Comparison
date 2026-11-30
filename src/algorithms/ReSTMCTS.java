package algorithms;

import core.*;

import java.util.*;

/**
 * ReST-MCTS (Reinforced Self-Training with Monte Carlo Tree Search).
 *
 * The output range is searched as a tree. The root spans the whole target
 * range; each level splits its parent's interval into narrower children, so
 * descending the tree narrows the answer. Nodes accumulate reward statistics
 * and are chosen by UCT, balancing what has worked against what is unexplored.
 *
 * Self-training is the reinforcement half: during training the reward for a
 * visited interval is 1 / (1 + error) against the known target, and those
 * statistics are stored per region of feature space. At prediction time the
 * target is never consulted — the search is steered only by what training
 * stored for the region the query falls into.
 */
public class ReSTMCTS implements SequencePredictor {

    private static final int REGION_COUNT = 12;      // prototypes partitioning feature space
    private static final int BRANCHING = 5;          // children per node
    private static final int TREE_DEPTH = 3;         // refinement levels
    private static final int SIMULATIONS = 40;
    private static final double EXPLORATION = Math.sqrt(2);
    private static final int EPOCHS = DEFAULT_EPOCHS;
    private static final long SEED = 31L;

    private double[][] regionCentroids;
    private MctsNode[] regionRoots;
    private double targetLow;
    private double targetHigh;

    private final List<Double> lossHistory = new ArrayList<>();
    private final Random random = new Random(SEED);
    private long trainingStartTime;
    private long trainingEndTime;

    @Override
    public String getName() {
        return "ReST-MCTS";
    }

    @Override
    public void reset() {
        regionCentroids = null;
        regionRoots = null;
        lossHistory.clear();
    }

    @Override
    public void train(Dataset dataset) {
        trainingStartTime = System.currentTimeMillis();
        lossHistory.clear();

        List<DataRecord> records = dataset.getRecords();
        // Cap region count against sample count, so each region generalises over
        // several records instead of memorising one.
        int regions = Math.max(1, Math.min(REGION_COUNT, records.size() / 5));

        // Prototypes split feature space into regions; each keeps its own search tree
        List<DataRecord> shuffled = new ArrayList<>(records);
        Collections.shuffle(shuffled, new Random(SEED));
        regionCentroids = new double[regions][];
        for (int r = 0; r < regions; r++) {
            regionCentroids[r] = shuffled.get(r % shuffled.size()).getFeatures().clone();
        }

        double span = dataset.getMaxTarget() - dataset.getMinTarget();
        targetLow = dataset.getMinTarget() - span * 0.05;
        targetHigh = dataset.getMaxTarget() + span * 0.05;

        regionRoots = new MctsNode[regions];
        for (int r = 0; r < regions; r++) {
            regionRoots[r] = new MctsNode(null, targetLow, targetHigh, 0);
        }

        // Visit the records in a fresh order each epoch. The tree accumulates
        // reward statistics as it goes, so a fixed order lets the records seen
        // last carry more weight in the final statistics than the rest.
        List<DataRecord> order = new ArrayList<>(records);
        Random shuffler = new Random(SEED + 7);

        for (int epoch = 0; epoch < EPOCHS; epoch++) {
            double totalReward = 0;
            Collections.shuffle(order, shuffler);

            for (DataRecord record : order) {
                int region = nearestRegion(record.getFeatures());
                MctsNode root = regionRoots[region];

                // Reinforced self-training: roll out, score against the truth, back up
                for (int simulation = 0; simulation < SIMULATIONS; simulation++) {
                    MctsNode node = select(root);
                    double candidate = node.sampleValue(random);
                    double reward = 1.0 / (1.0 + Math.abs(candidate - record.getTarget()));
                    backpropagate(node, reward);
                }

                double prediction = bestValue(root);
                totalReward += 1.0 / (1.0 + Math.abs(prediction - record.getTarget()));
            }

            lossHistory.add(totalReward / Math.max(1, records.size()));
        }

        trainingEndTime = System.currentTimeMillis();
    }

    @Override
    public AlgorithmResult predict(Dataset dataset) {
        AlgorithmResult result = new AlgorithmResult(getName());
        for (DataRecord record : dataset.getRecords()) {
            result.addPrediction(predictOne(record.getFeatures()), record.getTarget());
        }
        return result;
    }

    /** Search the region's learned tree. The target plays no part here. */
    private double predictOne(double[] features) {
        if (regionRoots == null) {
            return 0.0;
        }
        return bestValue(regionRoots[nearestRegion(features)]);
    }

    private int nearestRegion(double[] features) {
        int best = 0;
        double bestDistance = Double.MAX_VALUE;
        for (int r = 0; r < regionCentroids.length; r++) {
            double distance = 0;
            for (int d = 0; d < features.length && d < regionCentroids[r].length; d++) {
                double difference = features[d] - regionCentroids[r][d];
                distance += difference * difference;
            }
            if (distance < bestDistance) {
                bestDistance = distance;
                best = r;
            }
        }
        return best;
    }

    /** Descend by UCT, expanding the first unexplored child encountered. */
    private MctsNode select(MctsNode node) {
        while (node.depth < TREE_DEPTH) {
            node.expandIfNeeded();
            MctsNode next = node.selectChild(EXPLORATION);
            if (next == null) {
                break;
            }
            node = next;
        }
        return node;
    }

    private void backpropagate(MctsNode node, double reward) {
        while (node != null) {
            node.visits++;
            node.totalReward += reward;
            node = node.parent;
        }
    }

    /** Follow the highest average reward down to a leaf and take its centre. */
    private double bestValue(MctsNode root) {
        MctsNode node = root;
        while (node.children != null && !node.children.isEmpty()) {
            MctsNode best = null;
            double bestAverage = Double.NEGATIVE_INFINITY;
            for (MctsNode child : node.children) {
                if (child.visits > 0 && child.averageReward() > bestAverage) {
                    bestAverage = child.averageReward();
                    best = child;
                }
            }
            if (best == null) {
                break;
            }
            node = best;
        }
        return node.centre();
    }

    @Override
    public int getParameterCount() {
        if (regionRoots == null) {
            return 0;
        }
        int nodes = 0;
        for (MctsNode root : regionRoots) {
            nodes += countNodes(root);
        }
        // each node stores a visit count and an accumulated reward
        int centroidValues = regionCentroids.length
                * (regionCentroids.length > 0 ? regionCentroids[0].length : 0);
        return (nodes * 2) + centroidValues;
    }

    private int countNodes(MctsNode node) {
        if (node == null) {
            return 0;
        }
        int total = 1;
        if (node.children != null) {
            for (MctsNode child : node.children) {
                total += countNodes(child);
            }
        }
        return total;
    }

    @Override
    public long getTrainingTime() {
        return trainingEndTime - trainingStartTime;
    }

    @Override
    public List<Double> getLossHistory() {
        return lossHistory;
    }

    @Override
    public int getEpochs() {
        return EPOCHS;
    }

    /** A node owns an interval of the target range; children subdivide it. */
    private static class MctsNode {
        final MctsNode parent;
        final double low;
        final double high;
        final int depth;
        List<MctsNode> children;
        int visits;
        double totalReward;

        MctsNode(MctsNode parent, double low, double high, int depth) {
            this.parent = parent;
            this.low = low;
            this.high = high;
            this.depth = depth;
        }

        double centre() {
            return (low + high) / 2.0;
        }

        double sampleValue(Random random) {
            return low + random.nextDouble() * (high - low);
        }

        double averageReward() {
            return visits > 0 ? totalReward / visits : 0.0;
        }

        void expandIfNeeded() {
            if (children != null) {
                return;
            }
            children = new ArrayList<>(BRANCHING);
            double width = (high - low) / BRANCHING;
            for (int b = 0; b < BRANCHING; b++) {
                children.add(new MctsNode(this, low + b * width, low + (b + 1) * width, depth + 1));
            }
        }

        MctsNode selectChild(double exploration) {
            if (children == null || children.isEmpty()) {
                return null;
            }

            MctsNode best = null;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (MctsNode child : children) {
                if (child.visits == 0) {
                    return child; // try every option once before comparing
                }
                double uct = child.averageReward()
                        + exploration * Math.sqrt(Math.log(Math.max(1, visits)) / child.visits);
                if (uct > bestScore) {
                    bestScore = uct;
                    best = child;
                }
            }
            return best;
        }
    }
}
