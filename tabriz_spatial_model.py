"""
Tabriz Plain Groundwater Spatial Interpolation and Calibration Model
====================================================================

This script performs spatial interpolation of groundwater levels for the Tabriz Plain aquifer.
It uses historical piezometric data (Solar Hijri 1380-1403) to calibrate and validate
the interpolation model (Ordinary Kriging or IDW) and generates raster maps and plots.

Author: Jules (AI Assistant)
Date: 2024
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box, Point
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Try to import scientific spatial libraries
try:
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.mask import mask
    from pykrige.ok import OrdinaryKriging
except ImportError as e:
    print(f"Error importing required spatial libraries: {e}")
    print("Please install: rasterio, pykrige")
    sys.exit(1)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ==============================================================================
# CONFIGURATION
# ==============================================================================

class Config:
    # --- File Paths ---
    # Adjust these paths to match your actual file locations
    BOUNDARY_SHP = "data/tabriz_plain_boundary.shp"
    RIVER_SHP = "data/tabriz_river.shp"
    PIEZO_EXCEL = "data/tabriz_piezometric_wells.xlsx"
    PUMPING_EXCEL = "data/tabriz_pumping_wells.xlsx"

    # Output Directory
    OUTPUT_DIR = "output_tabriz_model"

    # --- Data Column Names ---
    # Piezometric Excel columns
    COL_WELL_ID = "Well ID"
    COL_X = "X"          # Longitude or Easting
    COL_Y = "Y"          # Latitude or Northing
    COL_GW_LEVEL = "Groundwater Level" # Water table elevation
    COL_DATE = "Date"    # Date column (e.g., '1380/01/15' or datetime)

    # Pumping Excel columns
    COL_PUMP_ID = "Well ID"
    COL_PUMP_X = "X"
    COL_PUMP_Y = "Y"
    COL_DISCHARGE = "Discharge"

    # --- Coordinate Reference System (CRS) ---
    # Target CRS for analysis (e.g., UTM Zone 38N for Tabriz).
    # EPSG:32638 is WGS 84 / UTM zone 38N.
    CRS_PROJECTED = "EPSG:32638"

    # --- Model Settings ---
    GRID_RES = 500.0  # Grid resolution in meters

    # Calibration Settings
    # Range of Solar Hijri years for calibration and validation
    # Note: 1380 to 1403 (inclusive)
    CALIB_START_YEAR = 1380
    CALIB_END_YEAR = 1392
    VALID_START_YEAR = 1393
    VALID_END_YEAR = 1403

    # Set to False to skip calibration and use BEST_VARIOGRAM_MODEL
    RUN_CALIBRATION = True

    # Pre-calibrated model to use if RUN_CALIBRATION is False
    # Options: 'linear', 'power', 'gaussian', 'spherical', 'exponential'
    BEST_VARIOGRAM_MODEL = 'linear'

    # Kriging Parameters for Calibration Search
    # We will search for the best variogram model
    VARIOGRAM_MODELS = ['linear', 'power', 'gaussian', 'spherical', 'exponential']


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def parse_solar_hijri_date(df, date_col):
    """
    Parses a Solar Hijri date column.
    Assumes format 'YYYY/MM/DD' or similar string.
    Returns Year and Month columns as integers.
    """
    # Ensure string format
    df[date_col] = df[date_col].astype(str)

    # Extract Year and Month.
    # Adjust splitting logic based on actual format (e.g., '1380/01/15' vs '1380-01-15')
    # We assume standard '/' or '-' separator or fixed width.
    try:
        # Regex to find 4 digit year and 1-2 digit month
        # This is robust to different separators
        df['Year_SH'] = df[date_col].str.extract(r'(\d{4})').astype(int)
        df['Month_SH'] = df[date_col].str.extract(r'\d{4}[^\d](\d{1,2})').astype(int)

        # Create a comparable integer key for sorting: YYYYMM
        df['TimeStep_ID'] = df['Year_SH'] * 100 + df['Month_SH']
    except Exception as e:
        print(f"Error parsing dates: {e}")
        print("Attempting to read 'Year' and 'Month' columns directly if they exist...")
        if 'Year' in df.columns and 'Month' in df.columns:
            df['Year_SH'] = df['Year'].astype(int)
            df['Month_SH'] = df['Month'].astype(int)
            df['TimeStep_ID'] = df['Year_SH'] * 100 + df['Month_SH']
        else:
            raise ValueError("Could not parse date. Please check date column format.")

    return df

def load_and_clean_data(config):
    """
    Loads shapefiles and Excel data, reprojects to projected CRS, and cleans well data.
    """
    print("Loading data...")

    # 1. Load Shapefiles
    try:
        boundary_gdf = gpd.read_file(config.BOUNDARY_SHP)
        river_gdf = gpd.read_file(config.RIVER_SHP)

        # Reproject
        boundary_gdf = boundary_gdf.to_crs(config.CRS_PROJECTED)
        river_gdf = river_gdf.to_crs(config.CRS_PROJECTED)
    except Exception as e:
        print(f"Error loading shapefiles: {e}")
        sys.exit(1)

    # 2. Load Piezometric Data
    try:
        df_piezo = pd.read_excel(config.PIEZO_EXCEL)
        df_piezo = parse_solar_hijri_date(df_piezo, config.COL_DATE)

        # Remove invalid GW levels or coords
        df_piezo = df_piezo.dropna(subset=[config.COL_X, config.COL_Y, config.COL_GW_LEVEL])

        # Convert to GeoDataFrame
        gdf_piezo = gpd.GeoDataFrame(
            df_piezo,
            geometry=gpd.points_from_xy(df_piezo[config.COL_X], df_piezo[config.COL_Y]),
            crs="EPSG:4326" # Assuming input Lat/Lon WGS84, if different change here!
            # If input is already projected, change to config.CRS_PROJECTED or appropriate EPSG
        )

        # Reproject to target CRS
        if gdf_piezo.crs != config.CRS_PROJECTED:
            gdf_piezo = gdf_piezo.to_crs(config.CRS_PROJECTED)
            # Update X and Y columns with projected coordinates for Kriging
            gdf_piezo['X_proj'] = gdf_piezo.geometry.x
            gdf_piezo['Y_proj'] = gdf_piezo.geometry.y

        # Clip to Aquifer Boundary
        # Using spatial join or clip
        gdf_piezo = gpd.clip(gdf_piezo, boundary_gdf)

    except Exception as e:
        print(f"Error loading piezometric data: {e}")
        sys.exit(1)

    # 3. Load Pumping Data (for visualization)
    try:
        df_pump = pd.read_excel(config.PUMPING_EXCEL)
        gdf_pump = gpd.GeoDataFrame(
            df_pump,
            geometry=gpd.points_from_xy(df_pump[config.COL_PUMP_X], df_pump[config.COL_PUMP_Y]),
            crs="EPSG:4326" # Assuming WGS84
        )
        if gdf_pump.crs != config.CRS_PROJECTED:
            gdf_pump = gdf_pump.to_crs(config.CRS_PROJECTED)

        # Clip pumping wells
        gdf_pump = gpd.clip(gdf_pump, boundary_gdf)
    except Exception as e:
        print(f"Warning: Could not load pumping wells ({e}). Continuing without them.")
        gdf_pump = None

    print(f"Data loaded. Total piezometric records: {len(gdf_piezo)}")
    return boundary_gdf, river_gdf, gdf_piezo, gdf_pump

def create_interpolation_grid(boundary_gdf, resolution):
    """
    Creates a regular grid over the boundary bbox.
    Returns grid coordinates and the mask for the polygon.
    """
    minx, miny, maxx, maxy = boundary_gdf.total_bounds

    x = np.arange(minx, maxx, resolution)
    y = np.arange(miny, maxy, resolution) # rasterio usually expects top-down, but np.arange is increasing

    # We create meshgrid
    # Note: For Kriging input, we usually want X and Y vectors or 2D arrays.
    # PyKrige 'execute' method takes (style, xpoints, ypoints).
    # If style='grid', xpoints and ypoints are 1D arrays defining the grid.

    return x, y

def evaluate_kriging(params, X, y, X_val, y_val):
    """
    Train Kriging with params on X, y and predict on X_val to compare with y_val.
    params: dict with 'variogram_model', etc.
    """
    try:
        ok = OrdinaryKriging(
            X[:, 0], X[:, 1], y,
            variogram_model=params['variogram_model'],
            verbose=False,
            enable_plotting=False
        )

        # Execute on validation points
        # 'points' style expects x and y as arrays of points
        z_pred, ss_pred = ok.execute('points', X_val[:, 0], X_val[:, 1])

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_val, z_pred))
        mae = mean_absolute_error(y_val, z_pred)
        r2 = r2_score(y_val, z_pred)

        return {'rmse': rmse, 'mae': mae, 'r2': r2, 'model': ok}
    except Exception as e:
        # Some variograms might fail to converge
        return None

def calibrate_model(gdf_piezo, config):
    """
    Calibrate Kriging parameters using historical data (Config.CALIB_YEARS).
    Uses a time-split approach or random sampling from calibration years.
    """
    if not config.RUN_CALIBRATION:
        print(f"\nSkipping calibration. Using configured BEST_VARIOGRAM_MODEL: {config.BEST_VARIOGRAM_MODEL}")
        return config.BEST_VARIOGRAM_MODEL

    print("\n--- Starting Calibration ---")

    # Filter for calibration years
    calib_data = gdf_piezo[
        (gdf_piezo['Year_SH'] >= config.CALIB_START_YEAR) &
        (gdf_piezo['Year_SH'] <= config.CALIB_END_YEAR)
    ]

    if len(calib_data) == 0:
        print("No data found for calibration years.")
        return config.BEST_VARIOGRAM_MODEL

    print(f"Calibration samples: {len(calib_data)}")

    # We will pick a few representative time steps to speed up calibration
    # or pool all residuals. Here, let's pick 3 random months to test parameters on.
    unique_timesteps = calib_data['TimeStep_ID'].unique()
    selected_steps = np.random.choice(unique_timesteps, size=min(5, len(unique_timesteps)), replace=False)

    best_score = float('inf')
    best_variogram = config.BEST_VARIOGRAM_MODEL

    results = []

    for v_model in config.VARIOGRAM_MODELS:
        avg_rmse = 0
        count = 0

        for ts in selected_steps:
            step_data = calib_data[calib_data['TimeStep_ID'] == ts]
            if len(step_data) < 5: continue # Skip if too few points

            coords = np.column_stack((step_data['X_proj'], step_data['Y_proj']))
            values = step_data[config.COL_GW_LEVEL].values

            # Split for validation within this step
            X_train, X_test, y_train, y_test = train_test_split(coords, values, test_size=0.3, random_state=42)

            metrics = evaluate_kriging({'variogram_model': v_model}, X_train, y_train, X_test, y_test)

            if metrics:
                avg_rmse += metrics['rmse']
                count += 1

        if count > 0:
            final_rmse = avg_rmse / count
            results.append((v_model, final_rmse))
            print(f"Variogram: {v_model:<12} | Avg RMSE: {final_rmse:.4f}")

            if final_rmse < best_score:
                best_score = final_rmse
                best_variogram = v_model

    print(f"Best Variogram Model: {best_variogram} (RMSE: {best_score:.4f})")
    print(f"NOTE: Update 'BEST_VARIOGRAM_MODEL' in Config to '{best_variogram}' to reuse this result.")
    return best_variogram

def validate_model(gdf_piezo, best_variogram, config):
    """
    Validate the model on the validation set (Config.VALID_YEARS).
    """
    print("\n--- Starting Validation ---")

    valid_data = gdf_piezo[
        (gdf_piezo['Year_SH'] >= config.VALID_START_YEAR) &
        (gdf_piezo['Year_SH'] <= config.VALID_END_YEAR)
    ]

    if len(valid_data) == 0:
        print("No data for validation.")
        return

    unique_timesteps = valid_data['TimeStep_ID'].unique()

    all_y_true = []
    all_y_pred = []

    print(f"Validating over {len(unique_timesteps)} time steps...")

    for ts in unique_timesteps:
        step_data = valid_data[valid_data['TimeStep_ID'] == ts]
        if len(step_data) < 5: continue

        coords = np.column_stack((step_data['X_proj'], step_data['Y_proj']))
        values = step_data[config.COL_GW_LEVEL].values

        # Leave-One-Out or K-Fold could be done here.
        # To measure mapping accuracy, let's do 5-Fold CV for each timestep and aggregate.
        kf = KFold(n_splits=5, shuffle=True, random_state=42)

        for train_index, test_index in kf.split(coords):
            X_train, X_test = coords[train_index], coords[test_index]
            y_train, y_test = values[train_index], values[test_index]

            try:
                ok = OrdinaryKriging(
                    X_train[:, 0], X_train[:, 1], y_train,
                    variogram_model=best_variogram,
                    verbose=False, enable_plotting=False
                )
                z_pred, _ = ok.execute('points', X_test[:, 0], X_test[:, 1])

                all_y_true.extend(y_test)
                all_y_pred.extend(z_pred)
            except:
                continue

    if not all_y_true:
        print("Validation failed (not enough data or convergence issues).")
        return

    # Compute overall metrics
    rmse = np.sqrt(mean_squared_error(all_y_true, all_y_pred))
    mae = mean_absolute_error(all_y_true, all_y_pred)
    r2 = r2_score(all_y_true, all_y_pred)

    print(f"Validation Metrics (Years {config.VALID_START_YEAR}-{config.VALID_END_YEAR}):")
    print(f"RMSE: {rmse:.4f} m")
    print(f"MAE:  {mae:.4f} m")
    print(f"R2:   {r2:.4f}")

    # Plot Scatter
    plt.figure(figsize=(6, 6))
    plt.scatter(all_y_true, all_y_pred, alpha=0.5)
    plt.plot([min(all_y_true), max(all_y_true)], [min(all_y_true), max(all_y_true)], 'r--')
    plt.xlabel("Observed GW Level (m)")
    plt.ylabel("Predicted GW Level (m)")
    plt.title(f"Validation Scatter Plot (R2={r2:.2f})")
    plt.savefig(os.path.join(config.OUTPUT_DIR, "validation_scatter.png"))
    plt.close()

def interpolate_and_map(gdf_piezo, boundary_gdf, river_gdf, gdf_pump, best_variogram, config):
    """
    Interpolates for all time steps, saves GeoTIFFs, and creates maps.
    """
    print("\n--- Generating Maps and Rasters ---")

    # Grid coordinates
    grid_x, grid_y = create_interpolation_grid(boundary_gdf, config.GRID_RES)

    unique_timesteps = sorted(gdf_piezo['TimeStep_ID'].unique())

    # Transform for Rasterio
    # from_origin(west, north, xsize, ysize)
    # Note: grid_y from create_interpolation_grid (np.arange) goes from min to max (bottom to top).
    # Rasterio expects top-left origin usually.
    # PyKrige 'grid' mode output Z usually follows the order of ypoints.
    # If ypoints is ascending (min->max), Z[0,:] corresponds to y_min (Bottom).

    transform = from_origin(grid_x[0], grid_y[-1], config.GRID_RES, config.GRID_RES)

    for ts in unique_timesteps:
        # Format date string
        ts_str = str(ts)
        year = ts_str[:4]
        month = ts_str[4:]
        label = f"{year}_{month}"

        print(f"Processing {label}...", end='\r')

        step_data = gdf_piezo[gdf_piezo['TimeStep_ID'] == ts]
        if len(step_data) < 5: continue

        # Interpolate
        try:
            ok = OrdinaryKriging(
                step_data['X_proj'], step_data['Y_proj'], step_data[config.COL_GW_LEVEL],
                variogram_model=best_variogram,
                verbose=False, enable_plotting=False
            )

            # Execute on grid
            z, ss = ok.execute('grid', grid_x, grid_y)

            # Z is (ny, nx). y is ascending.
            # We need to flip Z upside down to match Top-Left origin if we use from_origin(minx, maxy...)
            z = np.flipud(z)

            # --- Masking ---
            # To mask, we save the file temporarily and use rasterio.mask
            # Or creating a mask array in memory using features.rasterize
            # For simplicity and correctness with vector shape, we write temp then mask.

            temp_tif = os.path.join(config.OUTPUT_DIR, f"temp_{label}.tif")
            out_tif = os.path.join(config.OUTPUT_DIR, f"tabriz_gw_level_{label}.tif")

            # Write unmasked file
            with rasterio.open(
                temp_tif,
                'w',
                driver='GTiff',
                height=z.shape[0],
                width=z.shape[1],
                count=1,
                dtype=z.dtype,
                crs=config.CRS_PROJECTED,
                transform=transform,
                nodata=-9999
            ) as dst:
                dst.write(z, 1)

            # Open and Mask
            with rasterio.open(temp_tif) as src:
                # Mask using the boundary geometry
                out_image, out_transform = mask(src, boundary_gdf.geometry, crop=True, nodata=-9999)
                out_meta = src.meta.copy()

            out_meta.update({
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "nodata": -9999
            })

            with rasterio.open(out_tif, "w", **out_meta) as dest:
                dest.write(out_image)

            # Cleanup temp
            os.remove(temp_tif)

            # Prepare masked array for plotting (convert nodata to nan)
            z_masked = out_image[0]
            z_masked = np.where(z_masked == -9999, np.nan, z_masked)

            # --- Plot Map ---
            # We'll plot every 12th month (once a year) or first month to save time
            if int(month) == 1:
                fig, ax = plt.subplots(figsize=(10, 8))

                # Plot boundary
                boundary_gdf.plot(ax=ax, facecolor='none', edgecolor='black', linewidth=2)

                # Plot River
                river_gdf.plot(ax=ax, color='blue', linewidth=1, label='River')

                # Plot Interpolated Surface (Imshow)
                # Extent from transforms
                # We can use rasterio plotting or just extent
                # transform[2] is west, transform[5] is north
                # We need [west, east, south, north]

                west = out_transform[2]
                north = out_transform[5]
                east = west + (out_image.shape[2] * out_transform[0])
                south = north + (out_image.shape[1] * out_transform[4]) # 4 is usually negative

                img = ax.imshow(
                    z_masked,
                    extent=[west, east, south, north],
                    origin='upper',
                    cmap='viridis',
                    alpha=0.6,
                    vmin=gdf_piezo[config.COL_GW_LEVEL].min(),
                    vmax=gdf_piezo[config.COL_GW_LEVEL].max()
                )
                plt.colorbar(img, ax=ax, label='GW Level (m)')

                # Plot Wells
                step_data.plot(ax=ax, color='red', markersize=10, alpha=0.5, label='Obs. Wells')

                if gdf_pump is not None:
                    gdf_pump.plot(ax=ax, color='k', marker='^', markersize=15, label='Pumping Wells')

                ax.set_title(f"Tabriz Plain GW Level - {year}/{month}")
                ax.legend(loc='upper right')

                plot_path = os.path.join(config.OUTPUT_DIR, f"tabriz_gw_map_{label}.png")
                plt.savefig(plot_path)
                plt.close()

        except Exception as e:
            print(f"Failed to interpolate {label}: {e}")

    print("\nProcessing complete.")

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

def main():
    print("Initializing Tabriz Groundwater Model...")
    config = Config()
    ensure_dir(config.OUTPUT_DIR)

    # 1. Load Data
    boundary, river, piezo, pump = load_and_clean_data(config)

    # 2. Calibrate
    best_variogram = calibrate_model(piezo, config)

    # 3. Validate
    validate_model(piezo, best_variogram, config)

    # 4. Interpolate All Time Steps
    interpolate_and_map(piezo, boundary, river, pump, best_variogram, config)

    print("\nAll tasks finished successfully.")

if __name__ == "__main__":
    main()
