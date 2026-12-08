package com.gold.prediction;

import com.gold.prediction.training.GoldPriceForecastEngine;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;

@SpringBootApplication
public class GoldPricePredictionApplication {
    public static void main(String[] args) {
        SpringApplication.run(GoldPricePredictionApplication.class, args);
    }

    // Prepare one shared engine at startup by loading the saved models or training
    // new ones.
    @Bean
    GoldPriceForecastEngine engine() throws Exception {
        GoldPriceForecastEngine engine = new GoldPriceForecastEngine();
        engine.loadOrTrain();
        return engine;
    }
}
