import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Needed for Random Forest Regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Needed for Particle Swarm Optimization / Genetic Algorithm
from sko.PSO import PSO
from sko.GA import GA

# 1. Read the Excel file and convert "ML_Ready_Dataset" to a pandas DataFrame
df0 = pd.read_excel('data/Data_MoS2_latest.xlsx', sheet_name='Sheet4')

# Fix Q_score if Excel formula wasn't cached as a number
if df0['Q_score'].isna().all():
    df0['Q_score'] = df0['Raw_Score_12'] / 12.0

# 2. Convert and save as CSV
df0.to_csv('data/Data_MoS2_latest.csv', index=False)

# 3. Read directly from CSV
df1 = pd.read_csv('data/Data_MoS2_latest.csv')

# Ensure numeric columns are properly typed
numeric_cols = [
    'Q_score', 'Is_monolayer', 'del_MoS2_cmi', 'grain_size_micron',
    'thickness_nm', 'is_continuos', 'Mo_precur_T_Cel', 'S_precur_T_Cel',
    'growth_T_highest_Cel', 'growth_time_mins', 'growth_P_torr',
    'PL_eV', 'Carrier_Flow_rate_growth_sccm'
]
for col in numeric_cols:
    df1[col] = pd.to_numeric(df1[col], errors='coerce')

# 4. View the first 5 rows
print(df1.head())
print(f"\nLoaded {len(df1)} rows | Valid Q_score values: {df1['Q_score'].notna().sum()}")



# FIGURE 1: 2D Scatter Plots vs. Q_score (Filtered Per Plot to Keep All Data)

fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(12, 9))
fig.suptitle('CVD Parameters & Characterization vs. Q_score', fontsize=14)

plot_specs_1 = [
    (axes[0, 0], 'grain_size_micron', (df1['grain_size_micron'] > 0) & (df1['grain_size_micron'] < 1000), 'blue', 'Grain size (μm) vs Q_score'),
    (axes[0, 1], 'PL_eV', df1['PL_eV'] > 0, 'green', 'PL Bandgap (eV) vs Q_score'),
    (axes[0, 2], 'del_MoS2_cmi', df1['del_MoS2_cmi'] > 0, 'red', 'Raman Peak Diff (cm⁻¹) vs Q_score'),
    (axes[1, 0], 'growth_time_mins', (df1['growth_time_mins'] > 0) & (df1['growth_time_mins'] < 1500), 'purple', 'Growth Time (min) vs Q_score'),
    (axes[1, 1], 'Mo_precur_T_Cel', df1['Mo_precur_T_Cel'] > 0, 'orange', 'Mo Prec. T (°C) vs Q_score'),
    (axes[1, 2], 'S_precur_T_Cel', df1['S_precur_T_Cel'] > 0, 'black', 'S Prec. T (°C) vs Q_score'),
    (axes[2, 0], 'growth_T_highest_Cel', df1['growth_T_highest_Cel'] > 0, 'gray', 'Highest Growth T (°C) vs Q_score'),
    (axes[2, 1], 'growth_P_torr', df1['growth_P_torr'] > 200, 'magenta', 'Growth Pressure (>200 Torr) vs Q_score'),
]

for ax, col, mask, color, title in plot_specs_1:
    sub = df1[mask & df1['Q_score'].notna()]
    #sub.plot(kind='scatter', x=col, y='Q_score', ax=ax, color=color, alpha=0.75, title=f"{title} ")
    sub.plot(kind='scatter', x=col, y='Q_score', ax=ax, color=color, alpha=0.75, title=f"{title} (n={len(sub)})")
    ax.grid(True, linestyle='--', alpha=0.4)

axes[2, 2].axis('off')  # Hide unused 9th subplot
plt.tight_layout()
plt.show()



# FIGURE 2: 2D Input-Variable Correlation Plots (Filtered Per Pair)

fig2, axes2 = plt.subplots(nrows=2, ncols=3, figsize=(13, 7))
fig2.suptitle('Input Variable Correlations', fontsize=14)

plot_specs_2 = [
    (axes2[0, 0], 'grain_size_micron', 'PL_eV', (df1['grain_size_micron'] > 0) & (df1['grain_size_micron'] < 1000) & (df1['PL_eV'] > 0), 'teal', 'Grain Size (μm) vs PL (eV)'),
    (axes2[0, 1], 'Mo_precur_T_Cel', 'PL_eV', (df1['Mo_precur_T_Cel'] > 0) & (df1['PL_eV'] > 0), 'darkorange', 'Mo Prec. T (°C) vs PL (eV)'),
    (axes2[0, 2], 'S_precur_T_Cel', 'PL_eV', (df1['S_precur_T_Cel'] > 0) & (df1['PL_eV'] > 0), 'brown', 'S Prec. T (°C) vs PL (eV)'),
    (axes2[1, 0], 'Mo_precur_T_Cel', 'S_precur_T_Cel', (df1['Mo_precur_T_Cel'] > 0) & (df1['S_precur_T_Cel'] > 0), 'navy', 'Mo Prec. T vs S Prec. T (°C)'),
    (axes2[1, 1], 'growth_T_highest_Cel', 'PL_eV', (df1['growth_T_highest_Cel'] > 0) & (df1['PL_eV'] > 0), 'crimson', 'Highest Growth T (°C) vs PL (eV)'),
    (axes2[1, 2], 'grain_size_micron', 'del_MoS2_cmi', (df1['grain_size_micron'] > 0) & (df1['grain_size_micron'] < 1000) & (df1['del_MoS2_cmi'] > 0), 'olive', 'Grain Size (μm) vs Raman Diff'),
]

for ax, x_col, y_col, mask, color, title in plot_specs_2:
    sub = df1[mask]
    sub.plot(kind='scatter', x=x_col, y=y_col, ax=ax, color=color, alpha=0.75, title=f"{title}")
    #sub.plot(kind='scatter', x=x_col, y=y_col, ax=ax, color=color, alpha=0.75, title=f"{title} (n={len(sub)})")
    ax.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.show()

'''
# ==============================================================================
# BASELINE RANDOM FOREST REGRESSION (Ready to Run)
# ==============================================================================
feature_cols = [
    'Is_monolayer', 'del_MoS2_cmi', 'grain_size_micron', 'thickness_nm',
    'grain_geometry', 'is_continuos', 'Mo_precursor', 'Mo_precur_T_Cel',
    'S_precursor', 'S_precur_T_Cel', 'substrate', 'growth_T_highest_Cel',
    'growth_time_mins', 'growth_P_torr', 'PL_eV', 'Carrier_gas',
    'Carrier_Flow_rate_growth_sccm', 'Carrier_use'
]

# One-hot encode text/categorical columns and fill any remaining NaNs with -1
X = pd.get_dummies(df1[feature_cols].fillna(-1), drop_first=True)
y = df1['Q_score']

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train RandomForestRegressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate performance
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nRandom Forest Results:")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared Score (R2):     {r2:.4f}")
'''