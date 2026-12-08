package com.gold.prediction.api;

import com.gold.prediction.training.GoldPriceDataLoader;
import com.gold.prediction.training.GoldPriceForecastEngine;

import org.springframework.web.bind.annotation.*;
import org.springframework.http.*;
import java.util.*;
import io.swagger.v3.oas.annotations.OpenAPIDefinition;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.Parameter;
import io.swagger.v3.oas.annotations.info.Info;
import io.swagger.v3.oas.annotations.tags.Tag;

@OpenAPIDefinition(info = @Info(title = "GoldScope API", version = "1.0", description = "Historical gold prices, model evaluation and experimental annual forecasts. All prices and error metrics are USD per gram."))
@Tag(name = "Gold forecasting", description = "Inspect data, predict annual prices and retrain forecasting models")
@RestController
@RequestMapping("/api")
public class GoldPriceApiController {
    // REST endpoints use the shared engine initialized by GoldPricePredictionApplication.
    private final GoldPriceForecastEngine engine;

    public GoldPriceApiController(GoldPriceForecastEngine engine) {
        this.engine = engine;
    }

    @Operation(summary = "Get dataset status and available models")
    @GetMapping({ "/status", "/models" })
    public GoldPriceForecastEngine.ForecastEngineStatus status() {
        return engine.status();
    }

    @Operation(summary = "Get validation and test errors in USD per gram")
    @GetMapping("/evaluate")
    public List<GoldPriceForecastEngine.ModelEvaluationMetrics> evaluate() {
        return engine.status().metrics();
    }

    @Operation(summary = "Get historical prices in USD per gram")
    @GetMapping("/history")
    public List<GoldPriceDataLoader.GoldPriceObservation> history() {
        return engine.history();
    }

    @Operation(summary = "Get the model selected using validation MAE")
    @GetMapping("/best-model")
    public Map<String, String> best() {
        return Map.of("model", engine.status().selectedModel());
    }

    @Operation(summary = "Predict an annual average price in USD per gram")
    @GetMapping("/predict")
    public GoldPriceForecastEngine.AnnualPriceForecast predict(
            @Parameter(description = "Forecast year within /api/status firstForecastYear and lastForecastYear; the maximum is the last observed year plus 99", example = "2027") @RequestParam int year,
            @Parameter(description = "Model name from /api/status, or auto to use the selected model", example = "auto") @RequestParam(defaultValue = "auto") String model) {
        return engine.predict(year, model);
    }

    @Operation(summary = "Retrain models using local data")
    @PostMapping("/train")
    public synchronized GoldPriceForecastEngine.ForecastEngineStatus train() throws Exception {
        return engine.train(GoldPriceDataLoader.load());
    }

    @Operation(summary = "Download monthly gold history and retrain models")
    @PostMapping({ "/download", "/retrain" })
    public synchronized GoldPriceForecastEngine.ForecastEngineStatus download() throws Exception {
        return engine.train(GoldPriceDataLoader.downloadGold());
    }

    @Operation(summary = "Download economic indicators and retrain with economic inputs")
    @PostMapping("/indicators")
    public synchronized GoldPriceForecastEngine.ForecastEngineStatus indicators() throws Exception {
        GoldPriceDataLoader.downloadIndicators();
        return engine.train(GoldPriceDataLoader.load());
    }

    // Invalid forecast years or model names return HTTP 400 with an error message.
    @ExceptionHandler(IllegalArgumentException.class)
    public ResponseEntity<Map<String, String>> bad(Exception e) {
        return ResponseEntity.badRequest().body(Map.of("error", e.getMessage()));
    }

    @ExceptionHandler(Exception.class)
    public ResponseEntity<Map<String, String>> failure(Exception e) {
        return ResponseEntity.internalServerError().body(Map.of("error", String.valueOf(e.getMessage())));
    }
}
