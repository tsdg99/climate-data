import pandas as pd
import numpy as np
import os

def generate_dates(start, end, freq='M'):
    return pd.date_range(start=start, end=end, freq=freq)

def create_dummy_data():
    print("Generating dummy data files...")

    # Common Date Range for Historical Data
    hist_dates = generate_dates('2010-01-01', '2023-12-31')
    n_months = len(hist_dates)

    # 1. Climate Historical
    # Seasonal patterns: Temp high in summer, Precip high in winter/spring
    months = hist_dates.month
    temp = 15 + 10 * np.sin((months - 5) * np.pi / 6) + np.random.normal(0, 2, n_months)
    precip = 30 + 20 * np.cos((months - 1) * np.pi / 6) + np.random.normal(0, 5, n_months)
    precip = np.maximum(precip, 0) # No negative rain

    df_climate_hist = pd.DataFrame({
        'Date': hist_dates,
        'Temperature': temp,
        'Precipitation': precip
    })
    df_climate_hist.to_excel('climate_historical.xlsx', index=False)
    print("- climate_historical.xlsx created.")

    # 2. Extraction Data
    # Higher extraction in summer (when temp is high)
    extraction = 1000 + 500 * np.sin((months - 5) * np.pi / 6) + np.random.normal(0, 100, n_months)
    extraction = np.maximum(extraction, 0)

    df_extraction = pd.DataFrame({
        'Date': hist_dates,
        'Extraction_Volume': extraction
    })
    df_extraction.to_excel('extraction_data.xlsx', index=False)
    print("- extraction_data.xlsx created.")

    # 3. Piezometric Data
    # GW Level depends on accumulative rain and extraction (simplified physics for dummy data)
    # Let's just make a correlated random walk
    gw_level = np.zeros(n_months)
    gw_level[0] = 1300 # Initial head in meters

    for i in range(1, n_months):
        recharge = precip[i-1] * 0.1
        withdrawal = extraction[i-1] * 0.01
        change = recharge - withdrawal + np.random.normal(0, 0.5)
        gw_level[i] = gw_level[i-1] + change

    # Create multiple wells
    wells = ['Well_A', 'Well_B', 'Well_C']
    all_piezo_data = []

    for well in wells:
        # Add some local variation per well
        local_gw = gw_level + np.random.normal(0, 2, n_months)
        temp_df = pd.DataFrame({
            'Date': hist_dates,
            'Well_ID': well,
            'GW_Level': local_gw
        })
        all_piezo_data.append(temp_df)

    df_piezo = pd.concat(all_piezo_data)
    df_piezo.to_excel('piezometric_data.xlsx', index=False)
    print("- piezometric_data.xlsx created.")

    # 4. Climate SSP Scenarios (Future)
    future_dates = generate_dates('2024-01-01', '2030-12-31')
    n_future = len(future_dates)
    f_months = future_dates.month

    scenarios = ['ssp126', 'ssp245', 'ssp585']
    all_ssp = []

    for scn in scenarios:
        # Simply add offsets for scenarios
        offset_temp = 1 if scn == 'ssp126' else (2 if scn == 'ssp245' else 3)
        offset_precip = -2 if scn == 'ssp126' else (-5 if scn == 'ssp245' else -10)

        f_temp = 15 + offset_temp + 10 * np.sin((f_months - 5) * np.pi / 6)
        f_precip = np.maximum(0, 30 + offset_precip + 20 * np.cos((f_months - 1) * np.pi / 6))

        temp_df = pd.DataFrame({
            'Date': future_dates,
            'Scenario': scn,
            'Temperature': f_temp,
            'Precipitation': f_precip
        })
        all_ssp.append(temp_df)

    df_ssp = pd.concat(all_ssp)
    df_ssp.to_excel('climate_ssp.xlsx', index=False)
    print("- climate_ssp.xlsx created.")

if __name__ == "__main__":
    create_dummy_data()
