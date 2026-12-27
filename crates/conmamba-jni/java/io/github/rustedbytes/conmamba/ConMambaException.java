package io.github.rustedbytes.conmamba;

/** An error from the native recogniser: unreadable files, bad audio, a missing backend. */
public class ConMambaException extends RuntimeException {
    public ConMambaException(String message) {
        super(message);
    }
}
