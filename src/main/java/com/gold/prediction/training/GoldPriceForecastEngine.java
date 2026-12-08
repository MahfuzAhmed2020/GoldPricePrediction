package com.gold.prediction.training;

import java.io.*;
import java.nio.file.*;
import java.time.*;
import java.util.*;

// Coordinates feature preparation, evaluation, saved models and forecasts.
public final class GoldPriceForecastEngine {
    // Five earlier periods are needed to calculate every input feature.
    private static final int LAGS = 5;
    public static final int MAX_FORECAST_YEARS = 99;

    // MAE is mean absolute error; RMSE gives larger errors more weight. Both use
    // USD/g.
    public record ModelEvaluationMetrics(String model, double validationMAE, double validationRMSE, double testMAE, double testRMSE)
            implements Serializable {
    }

    public record AnnualPriceForecast(int year, String model, double price, String unit, int observedMonths, int forecastMonths,
            String lastObservation, String warning) {
    }

    public record ForecastEngineStatus(String source, String frequency, int records, String firstObservation, String lastObservation,
            String selectedModel, int firstForecastYear, int lastForecastYear, List<ModelEvaluationMetrics> metrics,
            List<String> warnings) {
    }

    // Learn scaling statistics only from the training examples to avoid future-data
    // leakage.
    record FeatureStandardizer(double[] mean, double[] sd) implements Serializable {
        double[] apply(double[] x) {
            double[] z = x.clone();
            for (int j = 0; j < z.length; j++)
                z[j] = (z[j] - mean[j]) / sd[j];
            return z;
        }

        static FeatureStandardizer fit(double[][] x) {
            int d = x[0].length;
            double[] m = new double[d], s = new double[d];
            for (double[] a : x)
                for (int j = 0; j < d; j++)
                    m[j] += a[j] / x.length;
            for (double[] a : x)
                for (int j = 0; j < d; j++)
                    s[j] += Math.pow(a[j] - m[j], 2) / x.length;
            for (int j = 0; j < d; j++)
                s[j] = Math.max(1e-8, Math.sqrt(s[j]));
            return new FeatureStandardizer(m, s);
        }
    }

    // Apply the training scaler before prediction; clip log returns to limit
    // numerical growth.
    record TrainedPriceChangeModel(FeatureStandardizer scaler, PriceChangeModelFactory.PriceChangePredictor model) implements Serializable, AutoCloseable {
        double predict(double[] x) {
            double v = model.predict(scaler.apply(x));
            if (!Double.isFinite(v))
                throw new IllegalStateException("Non-finite model prediction");
            return Math.max(-.5, Math.min(.5, v));
        }

        public void close() {
            model.close();
        }
    }

    // Persist the data, models, scalers and scores together, plus the epoch setting
    // for cache checks.
    record SavedForecastState(int featureVersion, EconomicIndicatorFeatures indicators, int linearEpochs, GoldPriceDataLoader.GoldPriceHistory series, List<ModelEvaluationMetrics> metrics, String best,
            Map<String, TrainedPriceChangeModel> fitted, List<String> warnings) implements Serializable {
    }

    private SavedForecastState snapshot;
    public static final Path MODEL = Path.of("models/gold-model.bin");

    // Five price-return features, plus four lagged economic inputs when downloaded and aligned.
    private static double[] features(List<Double> p, int end, EconomicIndicatorFeatures indicators) {
        double[] macro = indicators.at(end);
        double[] x = new double[5+macro.length];
        System.arraycopy(macro,0,x,5,macro.length);
        for (int j = 0; j < 3; j++)
            x[j] = Math.log(p.get(end - j) / p.get(end - j - 1));
        x[3] = Math.log(p.get(end) / p.get(end - 3)) / 3;
        x[4] = Math.log(p.get(end) / p.get(end - 5)) / 5;
        return x;
    }

    // Create examples through end: features at t predict the next-period log return
    // at t+1.
    private static TrainedPriceChangeModel fit(String name, List<Double> p, int end, EconomicIndicatorFeatures indicators) {
        int n = end - LAGS;
        double[][] x = new double[n][];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            int t = i + LAGS;
            x[i] = features(p, t, indicators);
            y[i] = Math.log(p.get(t + 1) / p.get(t));
        }
        FeatureStandardizer s = FeatureStandardizer.fit(x);
        for (int i = 0; i < n; i++)
            x[i] = s.apply(x[i]);
        return new TrainedPriceChangeModel(s, PriceChangeModelFactory.fit(name, x, y));
    }

    private static List<Double> prices(GoldPriceDataLoader.GoldPriceHistory series) {
        return new ArrayList<>(series.points().stream().map(GoldPriceDataLoader.GoldPriceObservation::price).toList());
    }

    // Walk forward through observed prices. Refit with expanding history, never
    // future observations.
    private static double[] evaluate(String name, List<Double> p, int from, int to, int refit, EconomicIndicatorFeatures indicators) {
        double ae = 0, se = 0;
        TrainedPriceChangeModel f = null;
        try {
            for (int i = from; i < to; i++) {
                if (f == null || (i - from) % refit == 0) {
                    if (f != null)
                        f.close();
                    f = fit(name, p, i - 1, indicators);
                }
                // Convert the predicted log return to a price, then accumulate absolute and
                // squared errors.
                double pred = p.get(i - 1) * Math.exp(f.predict(features(p, i - 1, indicators)));
                double error = pred - p.get(i);
                ae += Math.abs(error);
                se += error * error;
            }
        } finally {
            if (f != null)
                f.close();
        }
        return new double[] { ae / (to - from), Math.sqrt(se / (to - from)) };
    }

    public synchronized ForecastEngineStatus train(GoldPriceDataLoader.GoldPriceHistory series) throws IOException {
        var prepared=EconomicIndicatorFeatures.prepare(series);
        return trainPrepared(prepared);
    }

    private ForecastEngineStatus trainPrepared(EconomicIndicatorFeatures.Prepared prepared)throws IOException{
        var series=prepared.history();
        var indicators=prepared.indicators();
        // Chronological split: initial 70% training, next 20% validation, last 10%
        // testing.
        // Refit every 12 months for monthly data, or every period for annual data.
        var p = prices(series);
        int n = p.size(), validation = (int) (n * .7), test = (int) (n * .9);
        int refit = series.monthly() ? 12 : 1;
        List<ModelEvaluationMetrics> metrics = new ArrayList<>();
        Map<String, TrainedPriceChangeModel> fitted = new LinkedHashMap<>();
        List<String> warnings = new ArrayList<>();
        for (String name : PriceChangeModelFactory.names())
            try {
                // Evaluate each split separately, then fit a production model on the complete
                // history.
                double[] v = evaluate(name, p, validation, test, refit, indicators), t = evaluate(name, p, test, n, refit, indicators);
                TrainedPriceChangeModel f = fit(name, p, n - 1, indicators);
                metrics.add(new ModelEvaluationMetrics(name, v[0], v[1], t[0], t[1]));
                fitted.put(name, f);
            } catch (RuntimeException | LinkageError e) {
                warnings.add(name + " unavailable: " + e.getMessage());
            }
        if (!XGBoostPriceChangeModel.available())
            warnings.add(
                    "XGBoost4J not on the classpath; run with Maven to include it. Pure Java Gradient Boosting is a separate model.");
        if (series.points().size() < (series.monthly() ? 12 : 1) * GoldPriceDataLoader.HISTORY_YEARS)
            warnings.add(
                    "Less than 100 years of history available; using all available observations. Download monthly history for the full training window.");
        warnings.add(prepared.explanation());
        // Choose using validation MAE only; test scores do not influence model
        // selection.
        String best = metrics.stream().min(Comparator.comparingDouble(ModelEvaluationMetrics::validationMAE)).orElseThrow().model();
        SavedForecastState next = new SavedForecastState(1, indicators, PriceChangeModelFactory.LINEAR_EPOCHS, series, List.copyOf(metrics), best, fitted,
                List.copyOf(warnings));
        try {
            save(next);
        } catch (IOException e) {
            fitted.values().forEach(TrainedPriceChangeModel::close);
            throw e;
        }
        if (snapshot != null)
            snapshot.fitted.values().forEach(TrainedPriceChangeModel::close);
        snapshot = next;
        writeReport();
        return status();
    }

    // Write a temporary snapshot first so serialization failure leaves the previous
    // model intact.
    private static void save(SavedForecastState s) throws IOException {
        Files.createDirectories(MODEL.getParent());
        Path tmp = Files.createTempFile(MODEL.getParent(), "gold-", ".tmp");
        try {
            try (var out = new ObjectOutputStream(Files.newOutputStream(tmp))) {
                out.writeObject(s);
            }
            Files.move(tmp, MODEL, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    // Reuse the saved snapshot only when data, epoch count and available algorithms
    // match.
    public synchronized ForecastEngineStatus loadOrTrain() throws IOException {
        var prepared=EconomicIndicatorFeatures.prepare(GoldPriceDataLoader.load());
        var data=prepared.history();
        if (Files.exists(MODEL))
            try (var in = new ObjectInputStream(Files.newInputStream(MODEL))) {
                // Restrict deserialization classes and object sizes; load only trusted local
                // model files.
                in.setObjectInputFilter(info -> {
                    if (info.depth() > 100 || info.references() > 2_000_000 || info.arrayLength() > 2_000_000)
                        return ObjectInputFilter.Status.REJECTED;
                    Class<?> c = info.serialClass();
                    if (c == null)
                        return ObjectInputFilter.Status.UNDECIDED;
                    while (c.isArray())
                        c = c.getComponentType();
                    String name = c.getName();
                    return c.isPrimitive() || name.startsWith("com.gold.prediction.") || name.startsWith("java.lang.")
                            || name.startsWith("java.util.") ? ObjectInputFilter.Status.ALLOWED
                                    : ObjectInputFilter.Status.REJECTED;
                });
                SavedForecastState s = (SavedForecastState) in.readObject();
                if (s.featureVersion==1 && s.indicators.equals(prepared.indicators()) && s.linearEpochs == PriceChangeModelFactory.LINEAR_EPOCHS && s.series.equals(data)
                        && s.fitted.keySet().containsAll(PriceChangeModelFactory.names())
                        && PriceChangeModelFactory.names().containsAll(s.fitted.keySet())) {
                    snapshot = s;
                    return status();
                }
            } catch (IOException | ClassNotFoundException | RuntimeException ignored) {
            }
        return trainPrepared(prepared);
    }

    // A partly observed year can be forecast; the maximum year is 99 years after
    // the last observation.
    public synchronized ForecastEngineStatus status() {
        var s = snapshot;
        var p = s.series.points();
        String first = p.getFirst().date(), last = p.getLast().date();
        int y = Integer.parseInt(last.substring(0, 4));
        int start = s.series.monthly() && !last.endsWith("-12") ? y : y + 1;
        return new ForecastEngineStatus(s.series.source(), s.series.monthly() ? "monthly" : "annual", p.size(), first, last, s.best,
                start, y + MAX_FORECAST_YEARS, s.metrics, s.warnings);
    }

    public synchronized List<GoldPriceDataLoader.GoldPriceObservation> history() {
        return snapshot.series.points();
    }

    public synchronized AnnualPriceForecast predict(int year, String name) {
        var status = status();
        if (year < status.firstForecastYear || year > status.lastForecastYear)
            throw new IllegalArgumentException(
                    "Year must be between " + status.firstForecastYear + " and " + status.lastForecastYear);
        if (name == null || name.equalsIgnoreCase("auto"))
            name = snapshot.best;
        TrainedPriceChangeModel f = snapshot.fitted.get(name);
        if (f == null)
            throw new IllegalArgumentException("Unknown or unavailable model: " + name);
        // Copy prices so recursive forecasts do not modify the saved historical
        // observations.
        List<Double> p = prices(snapshot.series);
        double total = 0;
        int observed = 0, forecast = 0;
        double result;
        if (snapshot.series.monthly()) {
            // Include already observed months when the requested year is only partly
            // complete.
            YearMonth last = YearMonth.parse(status.lastObservation);
            for (var pt : snapshot.series.points())
                if (pt.date().startsWith(year + "-")) {
                    total += pt.price();
                    observed++;
                }
            // Predict missing months in sequence, feeding each predicted price into the
            // next step.
            for (YearMonth month = last.plusMonths(1); month.getYear() <= year; month = month.plusMonths(1)) {
                double next = p.getLast() * Math.exp(f.predict(features(p, p.size() - 1, snapshot.indicators)));
                p.add(next);
                if (month.getYear() == year) {
                    total += next;
                    forecast++;
                }
            }
            // The requested annual estimate is the average of its observed and forecast
            // monthly prices.
            result = total / (observed + forecast);
        } else {
            int last = Integer.parseInt(status.lastObservation);
            for (int y = last + 1; y <= year; y++)
                p.add(p.getLast() * Math.exp(f.predict(features(p, p.size() - 1, snapshot.indicators))));
            result = p.getLast();
        }
        return new AnnualPriceForecast(year, name, result, "USD/g", observed, forecast, status.lastObservation,
                "Experimental annual average, not a live quote. Recursive long-horizon forecasts are highly uncertain; evaluation measures one-period-ahead errors."+(snapshot.indicators.enabled()?" Future economic indicators are held constant at their last usable values.":""));
    }

    // Export validation and test metrics for inspection; all error columns are USD
    // per gram.
    private void writeReport() throws IOException {
        Files.createDirectories(Path.of("reports"));
        StringBuilder b = new StringBuilder("model,validation_mae,validation_rmse,test_mae,test_rmse\n");
        for (var m : snapshot.metrics)
            b.append(String.format(Locale.US, "%s,%.6f,%.6f,%.6f,%.6f%n", m.model, m.validationMAE, m.validationRMSE,
                    m.testMAE, m.testRMSE));
        Files.writeString(Path.of("reports/model_evaluation.csv"), b);
    }
}
