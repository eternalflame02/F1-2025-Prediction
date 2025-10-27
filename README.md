# F1 2025 World Champion & Race Winner Prediction

## Project Overview

This machine learning project predicts:
1. **2025 F1 World Champion** - Based on current standings and predicted race outcomes
2. **Race Winners** for the remaining 2025 Formula 1 races:
   - Brazilian GP (São Paulo) - Nov 7-9
   - Las Vegas GP - Nov 20-22
   - Qatar GP (Lusail) - Nov 28-30
   - Abu Dhabi GP (Yas Marina) - Dec 5-7

## Features

- **Data Loading**: Automated download and preparation of F1 datasets from GitHub
- **Feature Engineering**: Comprehensive features including:
  - Recent form metrics (last 5 races)
  - Weighted recent performance
  - Season statistics
  - Qualifying performance
  - Team/Constructor performance
  - Circuit-specific features
- **Machine Learning Models**:
  - **Classification**: Logistic Regression, Random Forest, XGBoost
  - **Regression**: Linear Regression, Random Forest, XGBoost
- **Visualizations**: Feature importance, model comparisons, predictions
- **Comprehensive Analysis**: Jupyter notebook with step-by-step execution

## Installation

### Prerequisites
- Python 3.11+
- pip

### Setup

1. Clone or download this project

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Project Structure

```
ML PROJECT/
├── data/                          # Data directory
│   ├── f1_prepared_data.csv      # Processed race data
│   └── f1_features.csv           # Engineered features
├── notebooks/                     # Jupyter notebooks
│   └── F1_Prediction_Analysis.ipynb  # Main analysis notebook
├── outputs/                       # Model outputs and visualizations
│   ├── classification_results.csv
│   ├── regression_results.csv
│   ├── feature_importance_*.png
│   └── prediction_summary.txt
├── src/                          # Source code
│   ├── data_loader.py           # Data loading and preparation
│   ├── feature_engineering.py   # Feature creation
│   └── models.py                # ML models training
├── requirements.txt             # Python dependencies
├── prompt.md                    # Project requirements
└── README.md                    # This file
```

## Usage

### Option 1: Run the Complete Jupyter Notebook (Recommended)

1. Open Jupyter notebook:
```bash
jupyter notebook notebooks/F1_Prediction_Analysis.ipynb
```

2. Run all cells sequentially to:
   - Load and explore data
   - Engineer features
   - Train models
   - Generate predictions
   - Create visualizations

### Option 2: Run Individual Scripts

1. **Data Loading**:
```bash
python src/data_loader.py
```

2. **Feature Engineering**:
```bash
python src/feature_engineering.py
```

3. **Model Training**:
```bash
python src/models.py
```

## Methodology

### Data Source
- Formula 1 datasets from [toUpperCase78/formula1-datasets](https://github.com/toUpperCase78/formula1-datasets)
- Covers 2024 and 2025 seasons
- Includes race results, qualifying, sprint races, drivers, and teams

### Feature Engineering

**Recent Form Features (Last 5 Races)**:
- Average finishing position
- Average points scored
- Podium rate (top 3 finishes)
- Win rate
- DNF (Did Not Finish) rate

**Weighted Form Score**:
- Last 3 races: 50% weight
- Next 2 races: 30% weight
- Earlier races: 20% weight

**Season Statistics**:
- Cumulative points
- Total wins and podiums
- Win rate and podium rate
- Races completed

**Qualifying Features**:
- Current qualifying position
- Average qualifying position (last 5 races)

**Constructor/Team Features**:
- Team average points (last 5 races)
- Team average position
- Team DNF rate

**Circuit-Specific Features**:
- Driver's historical performance at each circuit
- Best position at circuit
- Experience at circuit (number of previous races)

### Machine Learning Models

**Classification Models (Race Winner Prediction)**:
- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

**Regression Models (Championship Points)**:
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

**Evaluation Metrics**:
- Classification: Accuracy, Precision, Recall, F1-Score
- Regression: RMSE, MAE, R² Score

## Results

### Model Performance

**Classification (Race Winner Prediction)**:
- Best Model: Logistic Regression
- Accuracy: ~95%
- Strong precision in identifying race winners

**Regression (Points Prediction)**:
- Challenges in predicting exact point values
- RMSE: ~7 points
- Better suited for relative ranking than absolute values

### Key Insights

1. **Most Important Features**:
   - Recent form (last 5 races)
   - Qualifying position
   - Season statistics
   - Weighted performance score
   - Team reliability

2. **Prediction Limitations**:
   - Cannot predict unexpected events (crashes, mechanical failures)
   - Weather conditions not included
   - Strategic decisions (pit stops, tire choices) not modeled
   - Team mid-season upgrades not captured

## Visualizations

The project generates several visualizations:
- **Feature Importance**: Shows which features most influence predictions
- **Model Comparisons**: Compares performance across different models
- **Win Probabilities**: Probability of each driver winning
- **Championship Projection**: Current vs predicted final standings
- **Race Winner Predictions**: Predicted winners for remaining races

## Future Improvements

1. **Additional Data Sources**:
   - Weather conditions
   - Track characteristics (length, corners, altitude)
   - Pit stop strategies
   - Tire compound choices

2. **Advanced Features**:
   - Team development trajectory
   - Driver-team combination performance
   - Head-to-head driver comparisons
   - Safety car and red flag impacts

3. **Model Enhancements**:
   - Ensemble methods
   - Deep learning approaches (LSTM for sequential data)
   - Multi-output models (predict full race order)
   - Bayesian approaches for uncertainty quantification

4. **Broader Analysis**:
   - Include more historical seasons
   - Analyze driver career trajectories
   - Team performance evolution
   - Circuit characteristic clustering

## Data Attribution

This project uses F1 datasets from:
- **Source**: [toUpperCase78/formula1-datasets](https://github.com/toUpperCase78/formula1-datasets)
- **Original Data**: Formula 1 Official Website
- **License**: GNU General Public License v3.0

Please give credit to the original repository owner (toUpperCase78) when using these datasets.

## License

This project is for educational and demonstration purposes.

## Contact

For questions or suggestions, please open an issue in the repository.

---

**Note**: F1 race predictions are inherently uncertain due to the many unpredictable factors in motorsport. These predictions should be viewed as probabilistic estimates based on historical data and current form, not as definitive forecasts.
