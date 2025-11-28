import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns

# تنظیمات نمودار
sns.set(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
# توجه: برای نمایش فارسی در نمودارها ممکن است نیاز به تنظیم فونت فارسی داشته باشید
# مثلا: plt.rcParams['font.family'] = 'B Nazanin'

def load_data():
    """
    Load all necessary Excel files.
    """
    print("Loading data...")
    try:
        df_piezo = pd.read_excel('piezometric_data.xlsx')
        df_extract = pd.read_excel('extraction_data.xlsx')
        df_clim_hist = pd.read_excel('climate_historical.xlsx')
        df_clim_ssp = pd.read_excel('climate_ssp.xlsx')

        # Ensure dates are datetime objects
        df_piezo['Date'] = pd.to_datetime(df_piezo['Date'])
        df_extract['Date'] = pd.to_datetime(df_extract['Date'])
        df_clim_hist['Date'] = pd.to_datetime(df_clim_hist['Date'])
        df_clim_ssp['Date'] = pd.to_datetime(df_clim_ssp['Date'])

        print("Data loaded successfully.")
        return df_piezo, df_extract, df_clim_hist, df_clim_ssp
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure all Excel files are in the directory.")
        return None, None, None, None

def preprocess_and_merge(df_piezo, df_extract, df_clim_hist):
    """
    Merge datasets into a single dataframe for training.
    Since piezo data is per well, we might want to model the 'average' aquifer level
    or model specific representative wells. Here we model the AVERAGE aquifer level
    for simplicity, but this can be adapted.
    """
    print("Preprocessing data...")

    # Aggregate piezometric data to monthly average across the plain
    # (Or keep it per well if you add Well_ID as a categorical feature)
    # Here we calculate the plain's average GW level per month.
    df_gw_avg = df_piezo.groupby('Date')['GW_Level'].mean().reset_index()

    # Merge with Climate and Extraction
    # We assume data is monthly. If daily, we should resample to monthly.
    # df_clim_hist = df_clim_hist.resample('M', on='Date').mean().reset_index()

    df_merged = pd.merge(df_gw_avg, df_clim_hist, on='Date', how='inner')
    df_merged = pd.merge(df_merged, df_extract, on='Date', how='inner')

    return df_merged

def create_lag_features(df, lags=3):
    """
    Create lagged features because groundwater reacts slowly to rain/extraction.
    """
    df_processed = df.copy()
    feature_cols = ['Precipitation', 'Temperature', 'Extraction_Volume']

    for col in feature_cols:
        if col in df.columns:
            for i in range(1, lags + 1):
                df_processed[f'{col}_lag_{i}'] = df_processed[col].shift(i)

    # Add previous month's GW level (autoregressive term)
    # Very important for physical consistency
    for i in range(1, lags + 1):
        df_processed[f'GW_Level_lag_{i}'] = df_processed['GW_Level'].shift(i)

    df_processed = df_processed.dropna()
    return df_processed

def train_model(df_train):
    """
    Train a Random Forest Regressor.
    """
    print("Training Random Forest model...")

    # Define features and target
    target = 'GW_Level'
    # Drop Date and Target from features
    features = [c for c in df_train.columns if c not in ['Date', target]]

    X = df_train[features]
    y = df_train[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Model Performance (Test Set):")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    # Plot Actual vs Predicted for Test Set
    plt.figure(figsize=(10, 6))
    plt.plot(X_test.index, y_test, label='Actual', marker='o')
    plt.plot(X_test.index, y_pred, label='Predicted', linestyle='--')
    plt.title('Test Set: Actual vs Predicted Groundwater Levels')
    plt.legend()
    plt.savefig('test_validation.png')
    plt.close()

    return model, features

def predict_future_scenarios(model, feature_names, last_historical_data, df_ssp, df_extract_future=None):
    """
    Predict future GW levels recursively.
    Note: We need future extraction data. If not provided, we assume average of last year or trend.
    """
    print("Predicting future scenarios...")

    scenarios = df_ssp['Scenario'].unique()
    results = {}

    # If no future extraction provided, assume constant extraction based on last known mean
    # In a real thesis, you should model future demand too.
    avg_extraction = last_historical_data['Extraction_Volume'].mean()

    for scn in scenarios:
        df_scn = df_ssp[df_ssp['Scenario'] == scn].copy().sort_values('Date')

        # Initialize the simulation with the last known historical state
        current_state = last_historical_data.iloc[-1:].copy() # The last row of training data

        predictions = []
        dates = []

        for idx, row in df_scn.iterrows():
            # Construct input vector for current step
            input_row = {}

            # Current climate from scenario
            input_row['Precipitation'] = row['Precipitation']
            input_row['Temperature'] = row['Temperature']
            input_row['Extraction_Volume'] = avg_extraction # Assumption

            # Lags need to be updated dynamically!
            # This is complex in a simple script.
            # Simplified approach: We need to maintain a history buffer to compute lags.

            # To make it properly recursive, we append the new prediction to a running dataframe
            # and re-calculate lags.

            # For this simplified script, we will simulate a simpler non-recursive approach
            # OR we implement a loop that updates the lags. Let's do the loop for lag 1 at least.

            # NOTE: Standard RF models with strict lag features are hard to run recursively
            # over long periods without error accumulation.
            # Here we will try to construct the feature vector based on the *simulation history*.

            # ... (Implementation detail: Handling lags recursively is tricky without a dedicated class)
            # For simplicity in this template, we will ignore dynamic updating of MULTIPLE lags
            # and just use the previous step's prediction for Lag 1.

            # Let's rebuild the features required by the model
            # We need to map `input_row` + `history` -> `model_input`
            pass

        # REVISED APPROACH FOR SIMULATION:
        # Instead of row-by-row, let's prepare the full dataframe and fill it iteratively.

        df_sim = df_scn.copy()
        df_sim['Extraction_Volume'] = avg_extraction
        df_sim['GW_Level'] = np.nan

        # Combine with historical tail to calculate initial lags
        lookback = 12 # sufficient for lags
        history = last_historical_data.tail(lookback).copy()

        # Add columns to history to match df_sim if needed
        cols_to_use = ['Date', 'Precipitation', 'Temperature', 'Extraction_Volume', 'GW_Level']
        full_seq = pd.concat([history[cols_to_use], df_sim[cols_to_use]], ignore_index=True)

        # Iterate through the future part
        start_future_idx = len(history)

        for i in range(start_future_idx, len(full_seq)):
            # Calculate Lags based on full_seq up to i-1
            # We need to reconstruct the row 'i' with all lag features used in training

            row_features = {}

            # 1. Direct features (current time step)
            row_features['Precipitation'] = full_seq.at[i, 'Precipitation']
            row_features['Temperature'] = full_seq.at[i, 'Temperature']
            row_features['Extraction_Volume'] = full_seq.at[i, 'Extraction_Volume']

            # 2. Lagged features
            # We look at feature_names to see what the model expects
            # e.g., 'Precipitation_lag_1', 'GW_Level_lag_1'

            valid = True
            for feat in feature_names:
                if '_lag_' in feat:
                    base_feat = feat.split('_lag_')[0]
                    lag_num = int(feat.split('_lag_')[1])

                    if i - lag_num >= 0:
                        val = full_seq.at[i - lag_num, base_feat]
                        row_features[feat] = val
                    else:
                        valid = False # Should not happen given lookback
                elif feat not in row_features:
                    # It might be a direct feature already added
                    pass

            if not valid:
                continue

            # Create DataFrame for prediction (single row)
            X_curr = pd.DataFrame([row_features])

            # Ensure column order matches training
            X_curr = X_curr[feature_names]

            # Predict
            pred_gw = model.predict(X_curr)[0]

            # Update the sequence
            full_seq.at[i, 'GW_Level'] = pred_gw

        # Extract just the future part
        results[scn] = full_seq.iloc[start_future_idx:]

    return results

def plot_results(results):
    plt.figure(figsize=(12, 6))

    for scn, df in results.items():
        plt.plot(df['Date'], df['GW_Level'], label=f'Scenario {scn}')

    plt.xlabel('Date')
    plt.ylabel('Groundwater Level (m)')
    plt.title('Projected Groundwater Levels under SSP Scenarios')
    plt.legend()
    plt.grid(True)
    plt.savefig('future_projection.png')
    print("Future projection plot saved to 'future_projection.png'")


def main():
    # 1. Load
    df_piezo, df_extract, df_clim_hist, df_clim_ssp = load_data()
    if df_piezo is None:
        return

    # 2. Preprocess
    df_merged = preprocess_and_merge(df_piezo, df_extract, df_clim_hist)

    # 3. Feature Engineering
    df_train_ready = create_lag_features(df_merged, lags=3)

    # 4. Train
    model, feature_names = train_model(df_train_ready)

    # 5. Predict Future
    # We pass the full historical merged data to provide context for lags
    results = predict_future_scenarios(model, feature_names, df_merged, df_clim_ssp)

    # 6. Plot
    plot_results(results)

    print("Simulation completed successfully.")

if __name__ == "__main__":
    main()
