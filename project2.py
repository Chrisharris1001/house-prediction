import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv('dataset1/HousePricePrediction.csv')

# Display the first few rows of the dataframe
print(data.head())
print(data.info())
print(data.describe())

# Handle missing values in the dataset
# data.fillna(data.mean(), inplace=True)
data = data.apply(lambda x: x.fillna(x.mean()) if x.dtype.kind in 'biufc' else x.fillna(x.mode()[0]))

# Convert categorical features to numerical (if any)
data = pd.get_dummies(data)

# Split the data into features and target variable
X = data.drop(['SalePrice'], axis=1)
y = data['SalePrice']

# Save the column names for later use
joblib.dump(X.columns, 'X_columns.pkl')

# Split the data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the neural network model
nn_model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
nn_model.fit(X_train, y_train)

# Predict on the validation set
nn_preds = nn_model.predict(X_val)

# Evaluate the model
nn_mae = mean_absolute_error(y_val, nn_preds)
print(f'Neural Network Mean Absolute Error: {nn_mae}')

# Train on full dataset
final_nn_model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
final_nn_model.fit(X, y)

# Save the model
joblib.dump(final_nn_model, 'house_price_nn_model.pkl')

# Load the model
loaded_nn_model = joblib.load('house_price_nn_model.pkl')

# Prepare new data (replace 'new_data.csv' with your actual new data file)
new_data = pd.read_csv('dataset1/new_data.csv')
# new_data.fillna(new_data.mean(), inplace=True)
new_data = new_data.apply(lambda x: x.fillna(x.mean()) if x.dtype.kind in 'biufc' else x.fillna(x.mode()[0]))
new_data = pd.get_dummies(new_data)

# Ensure new_data has the same columns as the training data
X_columns = joblib.load('X_columns.pkl')
new_data = new_data.reindex(columns=X_columns, fill_value=0)

# Predict on new data
new_preds = loaded_nn_model.predict(new_data)

# Save predictions
output = pd.DataFrame({'Id': new_data.index, 'SalePrice': new_preds})
output.to_csv('new_nn_predictions.csv', index=False)

# Print the predictions
print(output)

# Visualize the actual vs predicted prices
plt.figure(figsize=(10, 6))
plt.scatter(output['Id'], output['SalePrice'], label='Predicted Sale Price', color='blue')
#plt.scatter(data.index, data['SalePrice'], label='Actual Sale Price', color='orange')
plt.xlabel('Id')
plt.ylabel('Sale Price')
plt.legend()
plt.show()

# Display the accuracy of the model
accuracy = final_nn_model.score(X, y)
print(f'Neural Network Model Accuracy: {accuracy}')

# Neural Network Mean Absolute Error: 25270.330775014263
# Neural Network Model Accuracy: 0.4577637954686937

# project2.py is good, but it can be improved by adding more layers to the neural network model.
