package com.gold.prediction.training;

import java.util.*;
import java.io.*;
import java.nio.file.*;
import java.lang.reflect.*;

/** Predicts the next period's gold-price log return using XGBoost4J. */
final class XGBoostPriceChangeModel implements PriceChangeModelFactory.PriceChangePredictor {
    // Reflection keeps the core compilable without installing the XGBoost4J
    // library.
    private static final String PKG = "ml.dmlc.xgboost4j.java.";
    // Persist model bytes, while rebuilding the native booster lazily after a
    // snapshot reload.
    private final byte[] bytes;
    private transient Object booster;

    private XGBoostPriceChangeModel(byte[] bytes, Object booster) {
        this.bytes = bytes;
        this.booster = booster;
    }

    static boolean available() {
        try {
            Class.forName(PKG + "XGBoost", false, XGBoostPriceChangeModel.class.getClassLoader());
            return true;
        } catch (ClassNotFoundException | LinkageError e) {
            return false;
        }
    }

    static Class<?> type(String n) throws ClassNotFoundException {
        return Class.forName(PKG + n);
    }

    static Object matrix(double[][] x) throws ReflectiveOperationException {
        int d = x[0].length;
        float[] a = new float[x.length * d];
        for (int i = 0; i < x.length; i++)
            for (int j = 0; j < d; j++)
                a[i * d + j] = (float) x[i][j];
        return type("DMatrix").getConstructor(float[].class, int.class, int.class, float.class).newInstance(a, x.length,
                d, Float.NaN);
    }

    static void dispose(Object obj) {
        if (obj != null)
            try {
                obj.getClass().getMethod("dispose").invoke(obj);
            } catch (ReflectiveOperationException ignored) {
            }
    }

    // Train 40 boosting rounds on log-return targets and serialize the resulting
    // native model.
    static PriceChangeModelFactory.PriceChangePredictor fit(double[][] x, double[] y) {
        Object m = null, b = null;
        Path tmp = null;
        try {
            m = matrix(x);
            float[] labels = new float[y.length];
            for (int i = 0; i < y.length; i++)
                labels[i] = (float) y[i];
            type("DMatrix").getMethod("setLabel", float[].class).invoke(m, (Object) labels);
            Map<String, Object> params = new HashMap<>();
            params.put("objective", "reg:squarederror");
            params.put("max_depth", 2);
            params.put("eta", .08);
            params.put("nthread", 1);
            params.put("seed", 42);
            params.put("verbosity", 0);
            b = type("XGBoost").getMethod("train", type("DMatrix"), Map.class, int.class, Map.class, type("IObjective"),
                    type("IEvaluation")).invoke(null, m, params, 40, Map.of(), null, null);
            tmp = Files.createTempFile("gold-xgb-", ".ubj");
            b.getClass().getMethod("saveModel", String.class).invoke(b, tmp.toString());
            return new XGBoostPriceChangeModel(Files.readAllBytes(tmp), b);
        } catch (Exception | LinkageError e) {
            dispose(b);
            throw new IllegalStateException("XGBoost4J failed (check native runtime): " + e, e);
        } finally {
            dispose(m);
            if (tmp != null)
                try {
                    Files.deleteIfExists(tmp);
                } catch (IOException ignored) {
                }
        }
    }

    public synchronized double predict(double[] x) {
        Object m = null;
        Path tmp = null;
        try {
            if (booster == null) {
                tmp = Files.createTempFile("gold-xgb-", ".ubj");
                Files.write(tmp, bytes);
                booster = type("XGBoost").getMethod("loadModel", String.class).invoke(null, tmp.toString());
            }
            m = matrix(new double[][] { x });
            return ((float[][]) booster.getClass().getMethod("predict", type("DMatrix")).invoke(booster, m))[0][0];
        } catch (Exception | LinkageError e) {
            throw new IllegalStateException("XGBoost prediction failed", e);
        } finally {
            dispose(m);
            if (tmp != null)
                try {
                    Files.deleteIfExists(tmp);
                } catch (IOException ignored) {
                }
        }
    }

    public synchronized void close() {
        dispose(booster);
        booster = null;
    }
}
