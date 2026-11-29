import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

## Needed for Random Forest Regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

## Needed for Particle Swarm Optimization/Genetic Algorithm
from sko.PSO import PSO
from sko.GA import GA


# 1. Read the Excel file and convert its "Sheet1" to pandas dataframe
df0 = pd.read_excel('data/Data_MoS2_latest.xlsx', sheet_name='Sheet4')
# 2. Convert and save as CSV
df0.to_csv('data/Data_MoS2_latest.csv', index=False)

#3. Read directly from csv and convert into pandad dataframe
df1 = pd.read_csv('data/Data_MoS2_latest.csv')




#4. View the first 5 rows
print(df1.head())


# Separate features (X) and target variable (y)
X = df1[['Reference', 'Is_monolayer', 'del_MoS2_cmi', 'grain_size_micron', 'thickness_nm', 'grain_geometry', 'is_continuos', 'Mo_precursor', 'Mo_precur_T_Cel', 'S_precursor', 'S_precur_T_Cel', 'substrate', 'growth_T_highest_Cel', 'growth_time_mins', 'growth_P_torr', 'PL_eV', 'Carrier_gas', 'Carrier_Flow_rate_growth_sccm', 'Carrier_use']]
y = df1['Q_score']

## Filtering of points before making 2D Scatter plots
cond1 = df1['grain_size_micron'] > 0
cond2 = df1['grain_size_micron'] < 1000
cond3 = df1['PL_eV'] > 0
cond4 = df1['del_MoS2_cmi'] > 0
cond5 = df1['growth_time_mins'] > 0
cond5a = df1['growth_time_mins'] < 1500
cond6 = df1['Mo_precur_T_Cel'] > 0
cond7 = df1['S_precur_T_Cel'] > 0
cond8 = df1['growth_P_torr'] > 200
cond9 = df1['growth_T_highest_Cel'] > 0

df2 = df1[cond1 & cond2 & cond3 & cond4 & cond5 & cond5a & cond6 & cond7 & cond8 & cond9] 

## Making one scatter plot per pair
#df2.plot(x='grain_size_micron', y='Q_score', kind='scatter', title='Grain size (micron) vs Q_score')


## Make a Grid of 2D scatter plots
fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(10,8))

# Pass the specific axis (ax) to each pandas plot
df2.plot(kind='scatter', x='grain_size_micron', y='Q_score', ax=axes[0, 0], color='blue', title='Grain size (micron) vs Q_score')
df2.plot(kind='scatter', x='PL_eV', y='Q_score', ax=axes[0, 1], color='green', title='PL Bandgap vs Q_score')
df2.plot(kind='scatter', x='del_MoS2_cmi', y='Q_score', ax=axes[0, 2], color='red', title='Raman peak diff. (cm^(-1)) vs Q_score')
df2.plot(kind='scatter', x='growth_time_mins', y='Q_score', ax=axes[1, 0], color='purple', title='Growth time (min.s) vs Q_score')
df2.plot(kind='scatter', x='Mo_precur_T_Cel', y='Q_score', ax=axes[1, 1], color='orange', title='Mo Prec. T (Celsius) vs Q_score')
df2.plot(kind='scatter', x='S_precur_T_Cel', y='Q_score', ax=axes[1, 2], color='black', title='S Prec. T (Celsius) vs Q_score')
df2.plot(kind='scatter', x='growth_T_highest_Cel', y='Q_score', ax=axes[2, 0], color='gray', title='Highest Growth T (Celsius) vs Q_score')
df2.plot(kind='scatter', x='growth_P_torr', y='Q_score', ax=axes[2, 1], color='magenta', title=' Growth Pressure (Torr) vs Q_score')
#df2.plot(kind='scatter', x='', y='Q_score', ax=axes[2, 2], color='pink', title='(Celsius) vs Q_score')
# Prevent overlapping titles and labels
plt.tight_layout()
plt.show()

## FIGURE 2: Your 2D Input-Variable Correlation Plots
fig2, axes2 = plt.subplots(nrows=2, ncols=3, figsize=(12, 7))
fig2.suptitle('Input Variable Correlations', fontsize=14)

df2.plot(kind='scatter', x='grain_size_micron', y='PL_eV', ax=axes2[0, 0], color='teal', title='Grain Size (μm) vs PL (eV)')
df2.plot(kind='scatter', x='Mo_precur_T_Cel', y='PL_eV', ax=axes2[0, 1], color='darkorange', title='Mo Prec. T (°C) vs PL (eV)')
df2.plot(kind='scatter', x='S_precur_T_Cel', y='PL_eV', ax=axes2[0, 2], color='brown', title='S Prec. T (°C) vs PL (eV)')
df2.plot(kind='scatter', x='Mo_precur_T_Cel', y='S_precur_T_Cel', ax=axes2[1, 0], color='navy', title='Mo Prec. T vs S Prec. T (°C)')
df2.plot(kind='scatter', x='growth_T_highest_Cel', y='PL_eV', ax=axes2[1, 1], color='crimson', title='Highest Growth T (°C) vs PL (eV)')
df2.plot(kind='scatter', x='grain_size_micron', y='del_MoS2_cmi', ax=axes2[1, 2], color='olive', title='Grain Size (μm) vs Raman Diff')

# Prevent overlapping titles and labels
plt.tight_layout()
plt.show()





'''
# 3. Split the data into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize the RandomForestRegressor
# n_estimators dictates how many individual decision trees to train
model = RandomForestRegressor(n_estimators=100, random_state=42)

# 5. Fit (train) the model on your training data
model.fit(X_train, y_train)

# 6. Predict continuous values on the test set
y_pred = model.predict(X_test)

# 7. Evaluate performance
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared Score (R2): {r2:.2f}")

# 8. Predict on brand new, unseen data row
#X =    df1[['Amplitude', 'Sonif_Duration', 'A1g_X', 'A1g_Y', 'E12g_X', 'E12g_Y', 'FWHM', 'UV_Vis_A', 'UV_Vis_B']]
#new_comb = [[ 0.25, 1, 409.73, 1387.02, 384.43, 1055.74, 6.41656, -1.0, -1.0 ]]
new_comb = [[0.5, 4, 409.2,  1599.36, 383.94, 1001.23, 6.04899, 672.24, 615.96 ]]
predicted_weight = model.predict(new_comb)
print(f"Predicted Weight for new combination: ${predicted_weight[0]:,.2f}")'''