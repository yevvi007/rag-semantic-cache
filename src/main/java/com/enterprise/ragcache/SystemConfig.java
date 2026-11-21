package com.enterprise.ragcache;

import io.github.cdimascio.dotenv.Dotenv;

public class SystemConfig {
    private static final Dotenv dotenv =
        Dotenv.configure().ignoreIfMissing().load();

    public static String getString(String key, String defaultValue) {
        return dotenv.get(key, defaultValue);
    }

    public static String getRequiredString(String key) {
        String val = dotenv.get(key);
        if (val == null || val.isBlank()) {
            throw new IllegalStateException(
                "Missing required environment varable: " + key);
        }
        return val;
    }

    public static int getInt(String key, int defaultValue) {
        try {
            String s = getString(key, null);
            return s != null ? Integer.parseInt(s) : defaultValue;
        } catch(NumberFormatException ex) {
            throw new IllegalStateException(
                "Invalid integer value for environment variable " + key);
        }
    }

    public static int getRequiredInt(String key) {
        try {
            return Integer.parseInt(getRequiredString(key));
        } catch(NumberFormatException ex) {
            throw new IllegalStateException(
                "Invalid integer value for required environment variable " +
                key);
        }
    }

        public static double getDouble(String key, double defaultValue) {
        try {
            String s = getString(key, null);
            return s != null ? Double.parseDouble(s) : defaultValue;
        } catch(NumberFormatException ex) {
            throw new IllegalStateException(
                "Invalid double value for environment variable " + key);
        }
    }

    public static double getRequiredDouble(String key) {
        try {
            return Double.parseDouble(getRequiredString(key));
        } catch(NumberFormatException ex) {
            throw new IllegalStateException(
                "Invalid double value for required environment variable " +
                key);
        }
    }

}
