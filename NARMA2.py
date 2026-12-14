import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import re

data = pd.read_excel('data.xlsx', sheet_name='Sheet1')  # Replace "data.xlsx" with your actual file path

#export current value read from the reservoir
columns = []
for col in data.columns:
    match1 = re.search(r'^(\d+)_', col) 
    if match1:
        columns.append(col)


###data export from whole sheet
output_data = data[columns].values  ##line for whole file

scalar = MinMaxScaler()
scaled_output_data= scalar.fit_transform(output_data)

# Load the target (ground truth) values
target_data = data['Target'].values

# Split the data into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(scaled_output_data, target_data, test_size=0.2,      shuffle= False)

# Define the number of readout nodes (output channels)
num_readout_nodes = len(output_data)
# Initialize an array to store predictions
predictions = np.zeros((scaled_output_data.shape[0], num_readout_nodes))

#use linear regression to train the model and calculate the MSE and NMSE values
linear_reg = LinearRegression()
linear_reg.fit(X_train, y_train)
predictions = linear_reg.predict(X_test)
mse = mean_squared_error(y_test, predictions)      
var_true = np.mean((predictions - np.mean(predictions))**2)
nmse = mse/var_true

predictions_df = pd.DataFrame({'Target': y_test, 'Predictions' : predictions})
predictions_df.to_excel('Predictions.xlsx', index = False)


print(f"Mean Squarred Error: {mse}")
print(f"NMSE : {nmse}")

#plotting ground truth and predicted values
plt.figure(figsize=(12, 6))
plt.plot(y_test, label='Target', marker='o')
plt.plot(predictions, label='Predicted', linestyle='--', marker='x')
plt.xlabel('Data Point')
plt.ylabel('Value')
plt.title('Output')
plt.legend()
plt.show()
