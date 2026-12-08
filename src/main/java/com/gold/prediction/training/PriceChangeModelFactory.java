package com.gold.prediction.training;

import java.io.*;
import java.util.*;

/** Small educational implementations; no ML dependency needed for the core. */
public final class PriceChangeModelFactory {
    // Each LinearRegressionModel Regression fit makes 2,000 complete passes over its training
    // examples.
    public static final int LINEAR_EPOCHS = 2000;

    public interface PriceChangePredictor extends Serializable, AutoCloseable {
        double predict(double[] x);

        default void close() {
        }
    }

    public static List<String> names() {
        var a = new ArrayList<>(
                List.of("Random Walk", "Linear Regression", "KNN", "Random Forest", "Gradient Boosting"));
        if (XGBoostPriceChangeModel.available())
            a.add("XGBoost");
        return a;
    }

    // All algorithms predict next-period log returns, not the price directly.
    public static PriceChangePredictor fit(String name, double[][] x, double[] y) {
        return switch (name) {
            case "Random Walk" -> new RandomWalkModel(0);
            case "Linear Regression" -> linear(x, y);
            case "KNN" -> new KNearestNeighborsModel(x, y);
            case "Random Forest" -> forest(x, y);
            case "Gradient Boosting" -> boosting(x, y);
            case "XGBoost" -> XGBoostPriceChangeModel.fit(x, y);
            default -> throw new IllegalArgumentException("Unknown model: " + name);
        };
    }

    // Random Walk predicts zero return, so the next price equals the last price.
    record RandomWalkModel(double value) implements PriceChangePredictor {
        public double predict(double[] x) {
            return value;
        }
    }

    record LinearRegressionModel(double[] weights, double intercept) implements PriceChangePredictor {
        public double predict(double[] x) {
            double v = intercept;
            for (int i = 0; i < x.length; i++)
                v += x[i] * weights[i];
            return v;
        }
    }

    static PriceChangePredictor linear(double[][] x, double[] y) {
        int d = x[0].length;
        double[] w = new double[d];
        double b = Arrays.stream(y).average().orElse(0);
        // Batch gradient descent; input features are standardized by GoldPriceForecastEngine.
        for (int epoch = 0; epoch < LINEAR_EPOCHS; epoch++) {
            double[] g = new double[d];
            double gb = 0;
            for (int i = 0; i < y.length; i++) {
                double e = b - y[i];
                for (int j = 0; j < d; j++)
                    e += w[j] * x[i][j];
                gb += e;
                for (int j = 0; j < d; j++)
                    g[j] += e * x[i][j];
            }
            b -= .03 * gb / y.length;
            for (int j = 0; j < d; j++)
                w[j] -= .03 * (g[j] / y.length + .05 * w[j]);
        }
        return new LinearRegressionModel(w, b);
    }

    // Store training examples and average returns from the five closest
    // standardized feature vectors.
    record KNearestNeighborsModel(double[][] x, double[] y) implements PriceChangePredictor {
        public double predict(double[] q) {
            Integer[] idx = new Integer[y.length];
            for (int i = 0; i < idx.length; i++)
                idx[i] = i;
            Arrays.sort(idx, Comparator.comparingDouble(i -> distance(x[i], q)));
            int k = Math.min(5, y.length);
            double s = 0;
            for (int i = 0; i < k; i++)
                s += y[idx[i]];
            return s / k;
        }
    }

    static double distance(double[] a, double[] b) {
        double s = 0;
        for (int i = 0; i < a.length; i++)
            s += Math.pow(a[i] - b[i], 2);
        return s;
    }

    record RegressionTreeNode(int feature, double split, double value, RegressionTreeNode left, RegressionTreeNode right) implements Serializable {
        double predict(double[] x) {
            return left == null ? value : (x[feature] <= split ? left : right).predict(x);
        }
    }

    // Choose the split that minimizes squared error; stop at the depth or
    // sample-size limit.
    static RegressionTreeNode tree(double[][] x, double[] y, int[] idx, int depth, Random rnd, boolean randomFeatures) {
        double mean = 0;
        for (int i : idx)
            mean += y[i];
        mean /= idx.length;
        if (depth == 0 || idx.length < 8)
            return new RegressionTreeNode(-1, 0, mean, null, null);
        int d = x[0].length;
        var features = new ArrayList<Integer>();
        for (int j = 0; j < d; j++)
            features.add(j);
        Collections.shuffle(features, rnd);
        double best = Double.POSITIVE_INFINITY, cut = 0;
        int f = -1;
        for (int j : features.subList(0, randomFeatures ? Math.max(1, (int) Math.sqrt(d)) : d)) {
            Integer[] order = Arrays.stream(idx).boxed().toArray(Integer[]::new);
            Arrays.sort(order, Comparator.comparingDouble(i -> x[i][j]));
            double total = 0, total2 = 0;
            for (int i : order) {
                total += y[i];
                total2 += y[i] * y[i];
            }
            double s = 0, s2 = 0;
            for (int a = 0; a < order.length - 1; a++) {
                double v = y[order[a]];
                s += v;
                s2 += v * v;
                int l = a + 1, r = order.length - l;
                if (l < 4 || r < 4 || x[order[a]][j] == x[order[a + 1]][j])
                    continue;
                double err = s2 - s * s / l + total2 - s2 - (total - s) * (total - s) / r;
                if (err < best) {
                    best = err;
                    f = j;
                    cut = (x[order[a]][j] + x[order[a + 1]][j]) / 2;
                }
            }
        }
        if (f < 0)
            return new RegressionTreeNode(-1, 0, mean, null, null);
        final int ff = f;
        final double cc = cut;
        int[] l = Arrays.stream(idx).filter(i -> x[i][ff] <= cc).toArray(),
                r = Arrays.stream(idx).filter(i -> x[i][ff] > cc).toArray();
        return new RegressionTreeNode(f, cut, mean, tree(x, y, l, depth - 1, rnd, randomFeatures),
                tree(x, y, r, depth - 1, rnd, randomFeatures));
    }

    record RandomForestModel(List<RegressionTreeNode> trees) implements PriceChangePredictor {
        public double predict(double[] x) {
            return trees.stream().mapToDouble(t -> t.predict(x)).average().orElse(0);
        }
    }

    // Average 24 trees fitted on bootstrap samples; maximum depth is 4. Seed 42
    // makes fits reproducible.
    static PriceChangePredictor forest(double[][] x, double[] y) {
        Random rnd = new Random(42);
        List<RegressionTreeNode> trees = new ArrayList<>();
        for (int i = 0; i < 24; i++) {
            int[] idx = rnd.ints(y.length, 0, y.length).toArray();
            trees.add(tree(x, y, idx, 4, rnd, true));
        }
        return new RandomForestModel(trees);
    }

    record GradientBoostingModel(double base, List<RegressionTreeNode> trees) implements PriceChangePredictor {
        public double predict(double[] x) {
            return base + .08 * trees.stream().mapToDouble(t -> t.predict(x)).sum();
        }
    }

    // Fit 24 shallow trees to residual errors, adding each correction at learning
    // rate 0.08.
    static PriceChangePredictor boosting(double[][] x, double[] y) {
        double base = Arrays.stream(y).average().orElse(0);
        double[] p = new double[y.length];
        Arrays.fill(p, base);
        int[] idx = java.util.stream.IntStream.range(0, y.length).toArray();
        List<RegressionTreeNode> trees = new ArrayList<>();
        Random r = new Random(42);
        for (int n = 0; n < 24; n++) {
            double[] residual = new double[y.length];
            for (int i = 0; i < y.length; i++)
                residual[i] = y[i] - p[i];
            RegressionTreeNode t = tree(x, residual, idx, 2, r, false);
            trees.add(t);
            for (int i = 0; i < y.length; i++)
                p[i] += .08 * t.predict(x[i]);
        }
        return new GradientBoostingModel(base, trees);
    }
}
