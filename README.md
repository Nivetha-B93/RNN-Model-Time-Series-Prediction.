# RNN-Model-Time-Series-Prediction.
# Household Electricity Consumption Prediction Using RNN and LSTM

A time-series forecasting project that compares a **Simple Recurrent Neural Network (RNN)** and a **Long Short-Term Memory (LSTM)** model to predict household electricity consumption from historical usage patterns.

> **Project type:** Machine Learning / Deep Learning / Time-Series Forecasting  
> **Status:** Completed academic project  
> **Notebook:** `RNN_Model_–_Time_Series_Prediction.ipynb`

## Project Overview

Electricity consumption changes over time and can contain recurring usage patterns. In this project, historical household electricity consumption data is prepared and used to train two recurrent neural network models.

The target variable is **Global Active Power**, measured in kilowatts (kW). The models use the previous **24 hourly observations** to predict the next hour's consumption.

The main objective is to compare Simple RNN and LSTM performance using regression evaluation metrics and visualizations.

## Objectives

- Load and inspect household electricity consumption data.
- Clean missing values and prepare the datetime index.
- Resample minute-level observations into hourly averages.
- Normalize the target variable and create time-series sequences.
- Build and train Simple RNN and LSTM models.
- Compare model predictions using regression metrics.
- Understand how LSTM gating mechanisms help reduce the vanishing gradient problem.

## Dataset

**Dataset:** Individual Household Electric Power Consumption  
**Target column:** `Global_active_power`  
**Target unit:** kilowatts (kW)

The original dataset contains minute-level measurements and household power-related variables, including:

- Global active power
- Global reactive power
- Voltage
- Global intensity
- Sub-metering 1, 2 and 3

The notebook loads the ZIP dataset from the project owner's dataset repository:

[Dataset ZIP file](https://github.com/Nivetha-B93/data-sets/raw/refs/heads/main/individual+household+electric+power+consumption.zip)

The original data is semicolon-separated, and missing values are represented by `?`.

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Jupyter Notebook / Google Colab

## Project Workflow

### 1. Data Loading and Exploration

- Loaded the ZIP dataset using Pandas.
- Used `sep=';'` to read the semicolon-separated file.
- Converted `?` values into missing values.
- Inspected the dataset shape, data types, summary statistics and missing values.

### 2. Data Preprocessing

- Combined the `Date` and `Time` columns into a single `Datetime` column.
- Set `Datetime` as the index and sorted the observations chronologically.
- Converted measurement columns to numeric data types.
- Handled missing values using time-based interpolation, backward filling and forward filling.
- Selected `Global_active_power` as the target variable.

### 3. Resampling

The original dataset contains minute-level observations. The target variable was resampled into **hourly average consumption** to reduce the data volume and make the forecasting task more manageable.

### 4. Train-Test Split and Scaling

- Split the time series chronologically: 80% for training and 20% for testing.
- Used `MinMaxScaler` to scale the target values between 0 and 1.
- Fit the scaler on the training data and applied the same transformation to the test data.

### 5. Sequence Creation

A sliding-window approach was used to prepare the data for recurrent neural networks.

- **Input window:** Previous 24 hours
- **Prediction target:** Next hour
- **Input format:** `(samples, time steps, features)`

This is a univariate forecasting task because only `Global_active_power` is used as the input feature and prediction target.

### 6. Model Development

Both models use a similar overall structure to support comparison:

| Layer | Configuration |
|---|---|
| Recurrent layer | 50 units |
| Dropout | 0.2 |
| Output layer | Dense(1) |
| Optimizer | Adam |
| Loss function | Mean Squared Error |
| Epochs | 10 |
| Batch size | 32 |
| Validation split | 10% |

**Simple RNN:** Uses a `SimpleRNN` layer to learn sequential patterns.

**LSTM:** Uses an `LSTM` layer with memory cells and gates to help retain relevant information over longer sequences.

### 7. Evaluation

The models were evaluated on the test set using:

- **MSE (Mean Squared Error):** Average squared prediction error. Lower is better.
- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted values. Lower is better.
- **RMSE (Root Mean Squared Error):** Square root of MSE, expressed in the target's unit. Lower is better.
- **R² Score:** Indicates how much variation in the target is explained by the model. Higher is generally better.

## Results

| Model | MSE | MAE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Simple RNN | 0.269162 | 0.378985 | 0.518808 | 0.492067 |
| LSTM | **0.252779** | **0.361077** | **0.502771** | **0.522984** |

### Key Findings

- LSTM achieved lower MSE, MAE and RMSE than Simple RNN.
- LSTM achieved a higher R² score (0.523 compared with 0.492).
- The actual-versus-predicted plot shows that both models follow the broad consumption pattern, while some prediction differences remain, particularly around peaks.
- In this experiment, LSTM performed slightly better overall. This result is specific to the selected data preparation, model architecture and training settings; it does not mean LSTM will always outperform RNN.

## Visualizations

The notebook includes three visualizations:

1. **Actual vs. Predicted Consumption:** Compares actual electricity usage with Simple RNN and LSTM predictions.
2. **RNN Training and Validation Loss:** Shows how the Simple RNN loss changes over training epochs.
3. **LSTM Training and Validation Loss:** Shows how the LSTM training and validation loss changes over epochs.

## Understanding the Vanishing Gradient Problem

During Backpropagation Through Time (BPTT), a Simple RNN can experience vanishing gradients. Gradients may become very small as they are propagated through many time steps, making it difficult for the network to learn relationships involving earlier observations.

LSTM helps reduce this problem through a memory cell and three gates:

- **Forget gate:** Controls which information should be removed from the cell state.
- **Input gate:** Controls which new information should be stored.
- **Output gate:** Controls which information is passed to the next hidden state.

These mechanisms help LSTM preserve useful information over longer sequences. They reduce the impact of vanishing gradients but do not eliminate every possible training difficulty.

## How to Run the Project

1. Clone or download this repository.
2. Open the notebook in Jupyter Notebook or Google Colab.
3. Install the required libraries if they are not already available.
4. Run the notebook cells from top to bottom.

### Install dependencies

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow notebook
```

### Files

```text
project/
├── RNN_Model_–_Time_Series_Prediction.ipynb
└── README.md
```

The notebook downloads the dataset from the GitHub dataset link above, so a separate local dataset file is not required when the link is accessible.

## Limitations and Future Improvements

- The experiment uses only one variable (`Global_active_power`), so other useful household measurements are not included as input features.
- The models were trained for 10 epochs with a basic architecture and limited hyperparameter tuning.
- The R² scores indicate that there is still room to improve predictive performance.
- Future work could test longer input windows, additional relevant features, more training epochs, hyperparameter tuning, and alternative forecasting approaches.
- A more rigorous time-series validation strategy and comparison against simple baseline forecasts would strengthen the evaluation.

## What I Learned

Through this project, I practised:

- Preparing and exploring time-series data.
- Handling missing values and datetime-based data.
- Resampling and normalizing sequential observations.
- Creating sliding-window sequences for forecasting.
- Building and training Simple RNN and LSTM models using TensorFlow/Keras.
- Evaluating regression models and interpreting visualizations.
- Understanding the vanishing gradient problem and the role of LSTM gates.

## Author

**Nivetha B.**  
Aspiring Data Scientist | Data Analytics | Machine Learning | Deep Learning

- GitHub: [Nivetha-B93](https://github.com/Nivetha-B93)

---

If you find this project useful, feel free to explore the notebook and share feedback.
