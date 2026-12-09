package com.enterprise.ragcache;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class UtilsTest {

    @Test
    void alignVector_returnsExactArrayWhenAlreadyTargetDimensions() {
        float[] exact = new float[1024];
        exact[0] = 0.42f;
        exact[1023] = -0.88f;

        float[] aligned = Utils.alignVector(exact);

        assertSame(exact, aligned);
        assertEquals(1024, aligned.length);
        assertEquals(0.42f, aligned[0]);
        assertEquals(-0.88f, aligned[1023]);
    }

    @Test
    void alignVector_zeroPadsSmallerDimensionsLosslessly() {
        float[] small = new float[]{0.15f, -0.25f, 0.75f};

        float[] aligned = Utils.alignVector(small);

        assertEquals(1024, aligned.length);
        assertEquals(0.15f, aligned[0]);
        assertEquals(-0.25f, aligned[1]);
        assertEquals(0.75f, aligned[2]);
        for (int i = 3; i < 1024; i++) {
            assertEquals(0.0f, aligned[i]);
        }
    }

    @Test
    void alignVector_throwsOnNullOrOversizedVectors() {
        assertThrows(IllegalArgumentException.class, () -> Utils.alignVector(null));
        assertThrows(IllegalArgumentException.class, () -> Utils.alignVector(new float[1025]));
    }

    @Test
    void getStringHash_producesDeterministicUrlSafeSha256() {
        String h1 = Utils.getStringHash("Apollo 11 Moon landing");
        String h2 = Utils.getStringHash("Apollo 11 Moon landing");
        String h3 = Utils.getStringHash("Apollo 12 Moon landing");

        assertEquals(h1, h2);
        assertNotEquals(h1, h3);
        assertEquals(43, h1.length()); // 256-bit Base64 URL-safe without padding
        assertFalse(h1.contains("+"));
        assertFalse(h1.contains("/"));
        assertFalse(h1.contains("="));
    }
}

