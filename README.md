# How to run: `mvn spring-boot:run` (open http://localhost:8080)

## 1. Requirements
- Java 21 (JDK) and Maven 3.6.3 or later. Internet is needed the first time Maven resolves dependencies.
- Extract the ZIP, open the `GoldPricePrediction` folder in VS Code, and open its terminal.

```powershell
java -version
mvn -version
mvn clean install
mvn spring-boot:run
```

Open http://localhost:8080. No database, API key, LLM or Docker is required. The app binds to localhost only. The bundled annual CSV works without a data download. Choose a year and model, then Predict. Click **Download monthly data + retrain** to refresh the monthly series; the number of observations depends on the source history. The first forecast year is calculated from the available history.

### Genuine XGBoost
XGBoost4J is included in the default Maven build. Start the application normally:

```powershell
mvn clean install
mvn spring-boot:run
```

The adapter uses 40 boosting rounds and the same historical-price features as the other models. XGBoost participates in automatic selection based on validation MAE; it is not automatically chosen simply because it is installed. A compatible native runtime is required. Loading or training failures are shown on the dashboard while the other methods remain available. Pure Java Gradient Boosting is a separate model. The dependency-free CLI instructions below omit XGBoost because they do not load Maven dependencies.

## 2. Run the core without Maven
From the project root, with Java 21, use PowerShell:

```powershell
New-Item -ItemType Directory -Force out | Out-Null
$files = Get-ChildItem src/main/java/com/gold/prediction/training/*.java
javac -d out $files.FullName
java -cp out com.gold.prediction.training.GoldPriceCommandLine 2027
java -cp out com.gold.prediction.training.GoldPriceCommandLine 2030 "Random Forest"
java -cp out com.gold.prediction.training.GoldPriceCommandLine download
```

The last command needs internet and downloads monthly prices, validates them and retrains. `GoldPriceCommandLine train` retrains from local data; `GoldPriceCommandLine indicators` downloads four FRED series for future research. On Bash: `mkdir -p out; javac -d out src/main/java/com/gold/prediction/training/*.java`.

## 3. Data sources and units
- Bundled `data/raw/gold_annual.csv`: 50 observations (1976–2025), transcribed from https://raw.githubusercontent.com/datasets/gold-prices/main/data/annual.csv (DataHub / World Bank historical mirror, retrieved December 8, 2026). USD per troy ounce, nominal annual average. The mirror may round values; not live spot/retail quotes.
- Monthly source: https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv ; upstream description: https://datahub.io/core/gold-prices ; underlying modern data: https://www.worldbank.org/en/research/commodity-markets . The app keeps the latest 100 years ending at the newest completed observation (up to 1,200 monthly or 100 annual observations), excludes the current incomplete month, validates positive values, rejects gaps/duplicates, and preserves the existing data when validation/download fails. The local monthly file, when present, is used automatically; the download button refreshes it.
- Optional FRED series: CPIAUCSL (CPI index, not inflation rate), FEDFUNDS, UNRATE and GS10. These are saved as raw CSVs for research; **this version uses only gold-price features**. Silver/oil, dollar index and macroeconomic feature joining are future work. Add those only after aligning release dates and accounting for unknown future values.

## 4. Training and prediction
The core learns next-period log returns from five features: the last three log returns, mean 3-period return and mean 5-period return. Features are standardized with training-only statistics. Linear Regression uses regularized batch gradient descent for 2,000 epochs per fit; KNN averages 5 nearest neighbors; Random Forest uses 24 bootstrap regression trees; Gradient Boosting fits 24 residual trees; Random Walk forecasts zero return. XGBoost uses 40 boosting rounds. Returns are clipped to +/-0.5 log units per period to avoid numerical blow-ups; this is a modeling constraint, not a confidence bound.

The first 70% of observations form the initial training history, the next 20% form validation and the final 10% are the held-out test. Expanding-window evaluation refits yearly for annual data and every 12 observations for monthly data. It uses only prices already observed at each forecast origin. Earlier validation or test observations become available to subsequent predictions as evaluation moves forward; test targets are unseen at their own forecast origin. The chosen model minimizes validation MAE; test scores are reported separately, not used in selection. Hyperparameters are fixed educational defaults, not optimized. After evaluation, all models are fitted on the selected 100-year history window. If the source contains less than 100 years, all available observations are used and a warning is shown. The bundled annual fallback contains only 50 years; use monthly history for the full window. One-step MAE/RMSE do **not** establish accuracy for multiyear forecasts.

Annual input: recursively forecast each year's average from the previous annual average. Monthly input: recursively forecast missing months and average all months in the requested year (including actual observations for a partly observed year). All forecasts, displayed history, evaluation errors and report metrics are USD per gram. Raw source CSVs remain USD per troy ounce and are converted on load using 31.1034768 grams per troy ounce. No uncertainty intervals or macroeconomic scenarios are modeled. The maximum forecast year is the last observed year plus 99 (including a partly observed current year when monthly data is available). This 99-year horizon is a software limit, not an accuracy claim. Do not treat these experimental forecasts as investment advice.

### Training flow

```text
Historical gold-price CSV
(monthly preferred; annual fallback)
             |
             v
Validate and prepare data
- Keep latest 100 years available
- Reject invalid prices, duplicates and gaps
- Convert USD/troy ounce -> USD/gram
             |
             v
Create training examples
- Inputs: 3 recent log returns
          mean 3-period and 5-period returns
- Target: next-period log return
             |
             v
Split data chronologically
+----------------+------------------+------------------+
| First 70%      | Next 20%         | Final 10%        |
| Initial train  | Validation       | Held-out test    |
+----------------+------------------+------------------+
             |
             v
Evaluate each model by walking forward
- Fit scaler using training examples only
- Train using prices available at that time
- Predict the next period and measure error
- Refit as historical observations become available
             |
             v
Compare forecasting methods
|-- Random Walk
|-- Linear Regression: 2,000 epochs per fit
|-- KNN: 5 neighbors
|-- Random Forest: 24 trees
|-- Gradient Boosting: 24 rounds
`-- XGBoost: 40 rounds (Maven build)
             |
             v
Calculate validation and test MAE/RMSE
             |
             v
Select lowest VALIDATION MAE
(test results are not used for selection)
             |
             v
Fit every available model on full history
             |
             v
Save models, scalers, data and scores
-> models/gold-model.bin
-> reports/model_evaluation.csv
             |
             v
Ready to predict in USD per gram
```

### Package organization

This is one Spring Boot project with separate Java packages:

```text
com.gold.prediction
|-- GoldPricePredictionApplication     Starts and wires the application
|-- training
|   |-- GoldPriceDataLoader            Loads and validates historical data
|   |-- GoldPriceForecastEngine        Trains, evaluates, saves and predicts
|   |-- PriceChangeModelFactory        Creates the forecasting algorithms
|   |-- XGBoostPriceChangeModel        Native XGBoost adapter
|   `-- GoldPriceCommandLine           Terminal training and predictions
`-- api
    `-- GoldPriceApiController         REST endpoints and API documentation
```

The API calls the training package. The training package has no Spring Web dependency. CSV data stays in `data/`, trained snapshots in `models/`, and evaluation reports in `reports/`. The dashboard stays in `src/main/resources/static/`.

### Java class guide

| Class | Purpose |
|---|---|
| `GoldPricePredictionApplication` | Starts Spring Boot and initializes the shared forecasting engine. |
| `GoldPriceApiController` | Handles HTTP requests for forecasts, history and training. |
| `GoldPriceForecastEngine` | Builds features, evaluates and trains models, saves state and generates forecasts. |
| `GoldPriceDataLoader` | Loads, validates and downloads historical gold prices. |
| `PriceChangeModelFactory` | Creates the forecasting algorithms, each predicting next-period log returns. |
| `XGBoostPriceChangeModel` | Trains and runs the native XGBoost algorithm. |
| `GoldPriceCommandLine` | Runs training and predictions from a terminal. |

## 5. Model files and reports
`models/gold-model.bin` is a local Java-serialized snapshot of the dataset, trained models, scalers and scores. It is reloaded at startup if data, Linear Regression epoch count and available algorithms match, otherwise regenerated. Renaming serialized classes also causes older snapshots to be retrained. Never replace it with untrusted serialized files. Delete it to force retraining. `reports/model_evaluation.csv` contains validation and test errors. The `data/processed/` folder is reserved for future feature exports; current feature matrices are constructed in memory. Training writes the active dataset into the snapshot and regenerates the report; an explicit training run with another dataset replaces both.

## 6. REST API
After starting the app, open [Swagger UI](http://localhost:8080/swagger-ui.html) to browse and try the endpoints. The OpenAPI JSON is at [ `/v3/api-docs`](http://localhost:8080/v3/api-docs). Training and download requests execute the same actions as the dashboard buttons.

| Method | Endpoint | Action |
|---|---|---|
| GET | `/api/status` or `/api/models` | Data summary and available models |
| GET | `/api/evaluate` | Validation and test metrics |
| GET | `/api/history` | Observations in USD per gram |
| GET | `/api/best-model` | Selected model |
| GET | `/api/predict?year=2027&model=auto` | Annual estimate in USD per gram (`price`, `unit: "USD/g"`) |
| POST | `/api/train` | Retrain on local data |
| POST | `/api/download` or `/api/retrain` | Download monthly gold data and retrain |
| POST | `/api/indicators` | Download FRED indicators for research |

For example, `curl.exe http://localhost:8080/api/predict?year=2027` in PowerShell. For local use only; no authentication is implemented.

## 7. Verification
The dependency-free engine and CLI were compiled with JDK 21 and retrained on the local monthly dataset: 1,200 observations from December 1926 through November 2026. Predictions and evaluation errors are USD per gram. The Maven test suite also passes with XGBoost enabled: native training, prediction, model serialization/reload, engine evaluation and Swagger UI endpoints were checked.

`reports/verification.txt` is an archived log from the original annual-data version, with ounce-based output and no XGBoost. It is retained as historical evidence; use `reports/model_evaluation.csv` for the latest training metrics and `target/surefire-reports/` for Maven test results.
