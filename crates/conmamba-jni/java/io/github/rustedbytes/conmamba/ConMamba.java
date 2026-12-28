package io.github.rustedbytes.conmamba;

/**
 * ConMamba-uk speech recognition for Ukrainian, Russian and English, backed by the native
 * library {@code libconmamba_jni.so}.
 *
 * <pre>{@code
 * try (ConMamba model = ConMamba.load(new File(getFilesDir(), "conmamba.bpk").getPath())) {
 *     String text = model.transcribe(pcm16);  // "<uk> Добрий день ..."
 * }
 * }</pre>
 *
 * <p>Input is 16 kHz mono audio, as {@code float} samples in {@code [-1, 1]} or as 16-bit PCM
 * ({@code AudioRecord} with {@code ENCODING_PCM_16BIT}), at least 0.1 s long. Long
 * recordings are cut into pieces of at most 30 s at quiet points.
 *
 * <p>Loading and transcribing take seconds: call them off the main thread. Calls on one
 * instance run one at a time; {@link #close()} waits for a running call.
 */
public final class ConMamba implements AutoCloseable {
    /** Burn's CPU backend (multithreaded). */
    public static final int DEVICE_CPU = 0;
    /** GPU through wgpu (Vulkan); only in builds with the {@code wgpu} feature. */
    public static final int DEVICE_GPU = 1;

    /** Sample rate the model expects, in Hz. */
    public static final int SAMPLE_RATE = 16000;

    /** Output classes per frame: the length of {@link #labels()} and of a row of {@link #logProbs}. */
    public static final int VOCAB_SIZE = 1804;

    /** Index of the CTC blank ({@code <pad>}) in {@link #labels()}. */
    public static final int BLANK_INDEX = 0;

    /** Duration of one output frame, in seconds. */
    public static final float FRAME_SECONDS = 0.04f;

    static {
        System.loadLibrary("conmamba_jni");
    }

    private long handle;

    private ConMamba(long handle) {
        this.handle = handle;
    }

    /** Loads the weights ({@code conmamba.bpk}) on the CPU with the bundled tokenizer. */
    public static ConMamba load(String weightsPath) {
        return load(weightsPath, null, DEVICE_CPU, 30f);
    }

    /**
     * Loads the weights.
     *
     * @param weightsPath     path of {@code conmamba.bpk} (a file, not an APK asset)
     * @param tokenizerPath   a SentencePiece model, or {@code null} for the bundled one
     * @param device          {@link #DEVICE_CPU} or {@link #DEVICE_GPU}
     * @param maxPieceSeconds longest piece fed to the model at once; {@code 0} feeds whole
     *                        inputs (memory grows with the length)
     * @throws ConMambaException if a file cannot be read or the device is not built in
     */
    public static ConMamba load(
            String weightsPath, String tokenizerPath, int device, float maxPieceSeconds) {
        return new ConMamba(nativeLoad(weightsPath, tokenizerPath, device, maxPieceSeconds));
    }

    /** Whether this build of the native library has {@code device}. */
    public static boolean hasDevice(int device) {
        return nativeHasDevice(device);
    }

    /** Transcribes 16 kHz float samples; returns e.g. {@code "<uk> Добрий день <en> Hello"}. */
    public synchronized String transcribe(float[] samples) {
        return nativeTranscribeFloat(live(), samples, false);
    }

    /** Transcribes 16 kHz 16-bit PCM; returns e.g. {@code "<uk> Добрий день <en> Hello"}. */
    public synchronized String transcribe(short[] samples) {
        return nativeTranscribePcm16(live(), samples, false);
    }

    /**
     * Transcribes 16 kHz float samples to JSON:
     * {@code {"segments":[{"language":"uk","text":"...","start":0.0,"end":1.2}],"duration":1.5}}.
     * {@code language} is {@code null} for text before the first language tag.
     */
    public synchronized String transcribeJson(float[] samples) {
        return nativeTranscribeFloat(live(), samples, true);
    }

    /** Like {@link #transcribeJson(float[])}, for 16 kHz 16-bit PCM. */
    public synchronized String transcribeJson(short[] samples) {
        return nativeTranscribePcm16(live(), samples, true);
    }

    /**
     * The model's raw CTC output for 16 kHz float samples, for a beam search with a language
     * model (e.g. KenLM): {@link #VOCAB_SIZE} natural-log probabilities per 40 ms frame,
     * row-major ({@code frame0_label0, frame0_label1, ..., frame1_label0, ...}), in the
     * order of {@link #labels()}. The number of frames is {@code result.length / VOCAB_SIZE}.
     *
     * <p>Long recordings are cut into the same pieces as for {@link #transcribe(float[])} and
     * their frames are concatenated. The array takes about 180 KB per second of audio.
     */
    public synchronized float[] logProbs(float[] samples) {
        return nativeLogProbsFloat(live(), samples);
    }

    /** Like {@link #logProbs(float[])}, for 16 kHz 16-bit PCM. */
    public synchronized float[] logProbs(short[] samples) {
        return nativeLogProbsPcm16(live(), samples);
    }

    /**
     * Names of the {@link #VOCAB_SIZE} output classes, in the order of {@link #logProbs}:
     * the SentencePiece pieces as the tokenizer stores them ({@code "<pad>"} at
     * {@link #BLANK_INDEX} is the CTC blank; {@code ▁} (U+2581) at the start of a
     * piece marks the start of a word), then the language tags {@code "<uk>"},
     * {@code "<ru>"}, {@code "<en>"}.
     */
    public synchronized String[] labels() {
        return nativeLabels(live());
    }

    /** Frees the native model. Further calls throw {@link ConMambaException}. */
    @Override
    public synchronized void close() {
        long h = handle;
        handle = 0;
        nativeFree(h);
    }

    private long live() {
        if (handle == 0) {
            throw new ConMambaException("the model is closed");
        }
        return handle;
    }

    private static native long nativeLoad(
            String weights, String tokenizer, int device, float maxPieceSeconds);

    private static native void nativeFree(long handle);

    private static native String nativeTranscribeFloat(long handle, float[] samples, boolean json);

    private static native String nativeTranscribePcm16(long handle, short[] samples, boolean json);

    private static native float[] nativeLogProbsFloat(long handle, float[] samples);

    private static native float[] nativeLogProbsPcm16(long handle, short[] samples);

    private static native String[] nativeLabels(long handle);

    private static native boolean nativeHasDevice(int device);
}
