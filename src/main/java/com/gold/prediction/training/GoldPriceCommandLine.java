package com.gold.prediction.training;

import java.util.*;

public final class GoldPriceCommandLine {
    // Commands: train, download, indicators, or a forecast year followed by an
    // optional model name.
    public static void main(String[] args) throws Exception {
        GoldPriceForecastEngine engine = new GoldPriceForecastEngine();
        if (args.length > 0 && args[0].equals("download")) {
            GoldPriceDataLoader.downloadGold();
            engine.train(GoldPriceDataLoader.load());
        } else if (args.length > 0 && args[0].equals("indicators")) {
            GoldPriceDataLoader.downloadIndicators();
            System.out.println("Economic indicator files downloaded (research only).");
            return;
        } else if (args.length > 0 && args[0].equals("train")) {
            engine.train(GoldPriceDataLoader.load());
        } else
            engine.loadOrTrain();
        var s = engine.status();
        System.out.printf("%s | %d %s observations | %s to %s%n", s.source(), s.records(), s.frequency(),
                s.firstObservation(), s.lastObservation());
        for (var m : s.metrics())
            System.out.printf(Locale.US, "%-20s validation MAE %8.2f USD/g | test MAE %8.2f USD/g%n", m.model(),
                    m.validationMAE(), m.testMAE());
        System.out.println("Selected: " + s.selectedModel());
        s.warnings().forEach(System.out::println);
        if (args.length > 0 && args[0].matches("\\d{4}")) {
            var e = engine.predict(Integer.parseInt(args[0]), args.length > 1 ? args[1] : "auto");
            System.out.printf(Locale.US, "%d annual average: $%,.2f/g (%s)%n", e.year(), e.price(), e.model());
        }
    }
}
