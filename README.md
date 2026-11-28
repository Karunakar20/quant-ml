# Quant ML

Quant ML is a modular monolith for collecting Indian stock-market data, engineering technical and market-relative features, training machine-learning models, running walk-forward evaluation, and building toward backtesting and FastAPI-based prediction services.

The project is intended for quantitative research and education. Predictions and historical backtests do not guarantee future returns and should not be treated as financial advice or investment recommendations.

## Technology Stack

- Python 3.12
- FastAPI and Uvicorn
- PostgreSQL 16
- SQLAlchemy
- Pandas and NumPy
- yfinance
- TA
- Scikit-learn
- XGBoost
- SHAP
- Docker and Docker Compose
- Pytest
- Pydantic Settings
- Alembic

## Architecture

The project follows a modular monolith architecture:

```text
Market Data Providers
        ↓
Validated OHLCV Candles
        ↓
PostgreSQL Database
        ↓
Feature Engineering
        ↓
ML Dataset Preparation
        ↓
Training and Time-Series Evaluation
        ↓
Saved Models and Reports
        ↓
Future Prediction and Backtesting APIs
```

This keeps services, data ingestion, database operations, features, ML, backtesting, and configuration separated while remaining simple to develop and deploy.

## Project Structure

```text
quant-ml/
├── app/
│   ├── main.py
│   ├── api/
│   │   └── v1/
│   │       ├── stocks.py
│   │       ├── predictions.py
│   │       ├── backtests.py
│   │       └── models.py
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── security.py
│   ├── data/
│   │   ├── providers/
│   │   │   ├── fyers.py
│   │   │   ├── nse.py
│   │   │   └── yahoo.py
│   │   ├── ingestion.py
│   │   └── validation.py
│   ├── features/
│   │   ├── technical.py
│   │   ├── market_features.py
│   │   ├── relative_features.py
│   │   ├── target_generator.py
│   │   ├── feature_pipeline.py
│   │   └── calculate_eda_metrics.py
│   ├── ml/
│   │   ├── datasets.py
│   │   ├── targets.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   ├── calibration.py
│   │   ├── optimization.py
│   │   └── models/
│   │       ├── xgboost_model.py
│   │       ├── random_forest.py
│   │       └── lstm_model.py
│   ├── backtesting/
│   │   ├── engine.py
│   │   ├── execution.py
│   │   ├── risk.py
│   │   ├── strategies.py
│   │   └── metrics.py
│   ├── services/
│   │   ├── prediction_service.py
│   │   └── screening_service.py
│   ├── database/
│   │   ├── models.py
│   │   ├── session.py
│   │   └── repositories/
│   ├── tasks/
│   │   ├── ingestion_tasks.py
│   │   └── training_tasks.py
│   ├── routers/
│   │   └── pipline.py
│   ├── schema/
│   │   └── pipline_schema.py
│   └── tests/
├── artifacts/
│   ├── week4_results.json
│   ├── classification/
│   ├── regression/
│   └── week4_tuning/
├── logs/
├── notebooks/
├── scripts/
│   ├── nifty50_symbols.csv
│   ├── tune_from_historical_candles.py
│   ├── tune_reliance_historical_v2.py
│   ├── resume_week4_tuning.py
│   └── resume_week4_tuning_v2.py
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Application Entry Point

`app/main.py` creates and configures the FastAPI application.

It provides:

- `GET /` — API welcome response
- `GET /health` — health check
- HTTP request timing and failure logging
- The ingestion router under `/api/v1`

The API currently exposes:

```text
POST /api/v1/ingestion/run
```

The endpoint can load the stock universe and ingest one or more years of daily Yahoo Finance candle data.

## Data Flow

1. Stock symbols are loaded from `scripts/nifty50_symbols.csv`.
2. `yfinance` downloads historical OHLCV data.
3. Candle values are validated and cleaned.
4. Data is inserted or updated in PostgreSQL.
5. Technical and relative features are calculated.
6. Forward returns and three-class targets are generated.
7. Models are trained using chronological splits.
8. Walk-forward validation and tuning measure out-of-time performance.
9. Trained models and JSON reports are saved in `artifacts/`.

## Database Schema

### `stocks`

Stores the stock universe:

- Symbol
- Company name
- Exchange
- Active status
- Creation timestamp

### `historical_candles`

Stores historical OHLCV data:

- Stock reference
- Timeframe
- Timestamp
- Open, high, low, and close
- Volume

Each stock, timeframe, and timestamp combination is unique.

### `ingestion_logs`

Tracks ingestion runs:

- Symbol
- Start time
- Completion time
- Status
- Records inserted
- Error message

## Feature Engineering

### Technical Features

`app/features/technical.py` creates:

- 1-, 2-, 5-, 10-, and 20-period returns
- Log returns
- Short-, medium-, long-, and volatility-period returns volatility
- Candle body and price range
- Close-to-high and close-to-low features
- RSI 14
- EMA 12, 26, and 50
- Normalized EMA distances
- MACD and normalized MACD components
- ATR and normalized ATR
- Bollinger Band width and percentage
- Volume change, Z-score, and ratio

### Market-Relative Features

`app/features/relative_features.py` compares stocks with NIFTY 50 and sector indices.

It creates:

- Market-relative returns
- Sector-relative returns
- Market beta
- Sector beta
- Market correlation
- Sector correlation

Features use historical returns only. They do not look into the future while calculating each row.

### Prediction Targets

`app/features/target_generator.py` creates three-class daily or weekly targets:

- `1`: Bullish
- `0`: Sideways
- `-1`: Bearish

Daily neutral bands:

- 1 day: 0.5%
- 5 days: 1.5%
- 10 days: 2.0%

Weekly neutral bands:

- 1 week: 1.0%
- 2 weeks: 2.0%
- 4 weeks: 3.0%

The forward-return and target values for the last candles are missing because future prices are unavailable.

## Machine Learning

### Dataset Preparation

`app/ml/datasets.py`:

- Selects numeric model features
- Excludes raw OHLCV columns and targets
- Creates feature combinations
- Removes infinite and missing values
- Performs chronological train/test splits

Available feature combinations include:

- All features
- Technical features
- Relative features

No random shuffle is used for primary model evaluation.

### Classification Models

- Logistic Regression baseline
- Random Forest classifier
- XGBoost multiclass classifier

Logistic Regression uses standard scaling and balanced class weights.

XGBoost encodes labels internally as:

- `-1` → `0`
- `0` → `1`
- `1` → `2`

Predictions are then converted back to the original three-class format.

### Regression Model

XGBoost regression predicts continuous forward returns.

Regression evaluation includes:

- Mean absolute error
- Root mean squared error
- R²
- Direction accuracy

### Walk-Forward Validation

`app/ml/evaluate.py` and `app/ml/optimization.py` use expanding chronological windows.

For every fold:

1. Train on earlier rows.
2. Predict a later test window.
3. Record fold metrics.
4. Expand the training history.
5. Repeat for subsequent windows.

This is more appropriate for financial time series than a random train/test split.

### Hyperparameter Tuning

Tuning uses `TimeSeriesSplit` and bounded parameter grids.

Classification tuning optimizes balanced accuracy.

Regression tuning optimizes negative mean absolute error.

Tune-and-evaluation reports are written to `artifacts/week4_tuning/`.

### Probability Calibration

`app/ml/calibration.py` supports:

- Sigmoid calibration
- Isotonic calibration

The module can also extract native feature importance and calculate SHAP importance when SHAP is installed.

## Logging

The application writes logs to:

```text
logs/quant_ml.log
```

Logging includes:

- HTTP request start and completion
- HTTP failures
- Database configuration
- Data ingestion stages
- Per-stock ingestion status
- Database setup and errors
- SQL statements when explicitly enabled

File logging uses rotation:

- Maximum size: 10 MB
- Backup count: 5

| Environment Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Logging severity |
| `LOG_FILE` | `logs/quant_ml.log` | Log file path |
| `LOG_MAX_BYTES` | `10485760` | Maximum log size |
| `LOG_BACKUP_COUNT` | `5` | Rotating backup count |
| `SQL_ECHO` | `false` | Enable SQL logging |

## Environment Configuration

Create a `.env` file in the project root:

```dotenv
DATABASE_URL=postgresql://quant_ml:quant_ml_password@localhost:5432/quant_ml
LOG_LEVEL=INFO
LOG_FILE=logs/quant_ml.log
SQL_ECHO=false
HISTORY_START_DATE=2021-01-01
HISTORY_END_DATE=
DATA_RESOLUTION=D
```

`HISTORY_END_DATE` can be left empty to use the current date.

## Installation

### Option 1: Docker Compose

Start PostgreSQL and the API:

```bash
docker compose up --build
```

The API is available at:

```text
http://localhost:8000
```

Documentation is available at:

```text
http://localhost:8000/docs
```

Stop the containers:

```bash
docker compose down
```

### Option 2: Local Python Environment

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Start PostgreSQL separately or through Docker:

```bash
docker compose up postgres
```

Set `DATABASE_URL` for localhost:

```dotenv
DATABASE_URL=postgresql://quant_ml:quant_ml_password@localhost:5432/quant_ml
```

Start the API:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Database Initialization

The ingestion endpoint loads the SQLAlchemy models and uses PostgreSQL tables.

The SQLAlchemy table creation logic should be executed during application startup or through an Alembic migration before ingestion in a complete deployment setup.

## Running Data Ingestion

Start the API, then call:

```bash
curl -X POST "http://localhost:8000/api/v1/ingestion/run" \
  -H "Content-Type: application/json" \
  -d '{"resolution":"D"}'
```

You may specify dates:

```json
{
  "start_date": "2021-01-01",
  "end_date": "2026-11-28",
  "resolution": "D"
}
```

Only daily resolution is currently accepted by the router.

## Running Tests

```bash
pytest
```

Tests cover:

- Technical indicators
- Relative features
- Target generation
- Chronological dataset splitting
- ML metrics
- Walk-forward validation
- Volatility regime evaluation
- Yahoo Finance connectivity

Run a specific test file:

```bash
pytest app/tests/test_ml_week4.py -v
```

## Running Tuning Scripts

Tune one symbol using PostgreSQL candle data:

```bash
python scripts/tune_from_historical_candles.py --symbol RELIANCE.NS
```

Run the RELIANCE.NS tuning workflow:

```bash
python scripts/tune_reliance_historical_v2.py
```

Run tuning with synthetic or processed data:

```bash
python scripts/resume_week4_tuning_v2.py
python scripts/resume_week4_tuning_v2.py --input path/to/dataset.csv
```

Reports are saved as JSON under:

```text
artifacts/week4_tuning/
```

## Model Artifacts

The classifier artifacts contain:

- Trained joblib models
- Feature JSON files
- Experiment results JSON

Typical locations:

```text
artifacts/classification/target_1d/
artifacts/regression/forward_return_1d/
```

## Eight-Week Implementation Roadmap

The project is intended to develop in incremental phases.

### Week 1 — Data Engineering and Collection

Objectives:

- Set up Python and PostgreSQL
- Integrate the FYERS or Yahoo market-data provider
- Collect NIFTY 50 OHLCV history
- Implement ingestion and storage
- Validate missing, duplicated, and invalid candles

Deliverable:

- Automated historical market-data pipeline

### Week 2 — Exploratory Data Analysis and Feature Engineering

Objectives:

- Analyze stock returns, volatility, volume, and price movement
- Generate RSI, EMA, MACD, ATR, and Bollinger Band features
- Generate NIFTY 50 and sector-relative features
- Generate forward-return targets
- Create an ML-ready dataset

Deliverable:

- Reusable feature pipeline and EDA outputs

### Week 3 — Machine Learning Model Development

Objectives:

- Create a Logistic Regression baseline
- Train Random Forest and XGBoost classifiers
- Train XGBoost regression
- Compare feature combinations
- Evaluate models with suitable metrics

Deliverable:

- Initial trend and return-estimation models

### Week 4 — Model Evaluation and Optimization

Objectives:

- Implement time-series-aware walk-forward validation
- Perform hyperparameter tuning
- Evaluate classification and regression performance
- Implement probability calibration
- Analyze native feature importance
- Use SHAP for model interpretability
- Evaluate performance across market volatility regimes

Deliverable:

- Optimized and evaluated ML models with documented performance results

### Week 5 — Backtesting and Risk Management

Objectives:

- Build a historical backtesting engine
- Implement prediction-based trading strategies
- Define entry and exit conditions
- Implement stop-loss and trailing stop-loss logic
- Implement position sizing and capital allocation
- Add brokerage, taxes, slippage, and other transaction costs
- Calculate risk-adjusted metrics
- Compare against benchmarks

Deliverable:

- Functional backtesting engine and historical reports

### Week 6 — Deep Learning Implementation

Objectives:

- Learn neural network fundamentals
- Implement an LSTM model
- Create sequence datasets
- Experiment with sequence lengths and architectures
- Compare LSTM with XGBoost
- Evaluate across market regimes

Deliverable:

- Trained LSTM model and ML-versus-DL comparison

### Week 7 — Backend Development and ML Integration

Objectives:

- Add stock, prediction, backtesting, and model APIs
- Integrate Redis caching
- Integrate Celery background tasks
- Integrate MLflow experiment tracking
- Add prediction and stock-screening services
- Add model metadata endpoints

Deliverable:

- Integrated FastAPI and ML backend

### Week 8 — Production Readiness and Deployment

Objectives:

- Add final Docker configuration
- Add migrations and automated tests
- Improve logging and error handling
- Monitor data quality and model performance
- Build a dashboard for screening and backtesting
- Publish API documentation
- Publish source code and deployment documentation
- Deploy to a suitable host

Deliverable:

- Production-oriented end-to-end system

## Implementation Status

### Implemented

- FastAPI application shell
- HTTP middleware logging
- PostgreSQL SQLAlchemy models
- Yahoo Finance ingestion
- OHLCV validation
- NIFTY 50 universe loading
- Technical indicators
- Market and sector relative features
- Forward-return targets
- Chronological train/test datasets
- Logistic Regression
- Random Forest
- XGBoost classification and regression
- Walk-forward validation
- Market regime metrics
- Hyperparameter tuning scripts
- Model artifact generation
- Docker Compose deployment
- Unit tests

### Placeholder or Future Work

- LSTM implementation
- Live prediction service
- Prediction API routes
- Stock API routes
- Backtesting API routes
- Backtesting engine
- Trade execution simulation
- Risk management
- Trading strategies
- Performance metrics
- Celery tasks
- Redis caching
- MLflow tracking
- FYERS provider implementation
- NSE provider implementation
- Authentication and security
- Database repositories
- Alembic migration files
- Dashboard
- Data-quality monitoring

## Known Integration Notes

- `app/features/feature_pipeline.py` contains older `src.*` imports. It should be aligned with the `app.*` package structure before use.
- `app/features/calculate_eda_metrics.py` should import NumPy and Pandas explicitly.
- The API route module is named `pipline.py`; this is currently consistent across imports but may be renamed to `pipeline.py` with corresponding route updates later.
- The `app/api/v1` route files are currently placeholders.
- The LSTM file is currently a placeholder and no TensorFlow or PyTorch dependency is included yet.
- Alembic is listed in requirements, but migration files are not yet visible in the workspace.

## Major Milestones

| Timeline | Major Milestone |
|---|---|
| Week 1 | Historical market-data pipeline |
| Week 2 | Feature engineering and dataset preparation |
| Week 3 | Initial machine-learning models |
| Week 4 | Model evaluation and optimization |
| Week 5 | Backtesting and risk management |
| Week 6 | Deep-learning implementation |
| Week 7 | FastAPI and ML integration |
| Week 8 | Production readiness and deployment |

## Important Disclaimer

All machine-learning predictions and backtesting results are experimental.

Historical performance does not guarantee future returns. The system is for research, engineering, data analysis, and educational purposes rather than guaranteed trading recommendations.
