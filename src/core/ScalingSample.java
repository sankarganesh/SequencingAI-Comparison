package core;

/**
 * ScalingSample - cost of one training run at a given dataset size.
 * Several of these, taken at different fractions of the data, let metrics
 * 16-18 estimate how an algorithm's cost actually grows with n, instead of
 * quoting a Big-O expression decided in advance.
 */
public class ScalingSample {

    private final int sampleCount;
    private final long elapsedMs;
    private final long memoryBytes;

    public ScalingSample(int sampleCount, long elapsedMs, long memoryBytes) {
        this.sampleCount = sampleCount;
        this.elapsedMs = elapsedMs;
        this.memoryBytes = memoryBytes;
    }

    public int getSampleCount() {
        return sampleCount;
    }

    public long getElapsedMs() {
        return elapsedMs;
    }

    public long getMemoryBytes() {
        return memoryBytes;
    }
}
