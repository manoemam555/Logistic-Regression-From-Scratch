# Import libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Use dark background theme
plt.style.use('dark_background')

# Load the dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split the data

X_train , X_test , y_train , y_test=train_test_split(
    X ,
    y ,
    test_size=0.2,
    random_state=42
)

# Standardize features

scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

X_train = X_train_scaled
X_test = X_test_scaled

#add bias feature to the data
bias_feature=np.ones(len(X_train))
X_train = np.column_stack([bias_feature , X_train])

bias_feature=np.ones(len(X_test))
X_test = np.column_stack([bias_feature , X_test])


#initialize Weights
np.random.seed(42)
weights=np.random.rand(X_train.shape[1])
eta = 0.01
epochs=5000
cost_history=np.zeros(epochs)

# sigmoid function

def sigmoid (z) :
    return 1 / (1+ np.exp(-z))

# training 

for i in range(epochs):
    z = X_train @ weights
    y_hat =sigmoid(z)
    error = y_hat - y_train
    weights = weights - eta * (X_train .T @ error) / len(X_train)
    cost_history [i] = -np.mean(   y_train * np.log(y_hat + 1e-10) + (1 - y_train) * np.log(1 - y_hat + 1e-10)  )
    if cost_history[i] < 1e-5 :
        print(f"we stopped after {i+1} epoch ")
        break

# Training accuracy

train_probs = sigmoid(X_train @ weights)
train_prediction = np.where(train_probs >= 0.5 , 1 , 0)
train_accuracy_logistic = np.mean(train_prediction == y_train) * 100
# Testing accuracy

test_probs = sigmoid(X_test @ weights)
test_prediction = np.where(test_probs >= 0.5 , 1 , 0)
test_accuracy_logistic = np.mean(test_prediction == y_test) * 100

print("="*60)
print("LOGISTIC REGRESSION RESULTS")
print("="*60)
print(f"Training Accuracy: {train_accuracy_logistic:.2f}%")
print(f"Testing Accuracy:  {test_accuracy_logistic:.2f}%")
print(f"\nFinal Cost (Cross-Entropy): {cost_history[i]:.6f}")
print("="*60)

# plot the error curve

plt.figure(figsize=(10,6))
plt.plot(cost_history[:i+1])
plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
plt.xlabel("Epoch" , fontsize=12)
plt.ylabel("Cross Entropy Loss" , fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.savefig("logistic_regression_result.png", dpi=300, bbox_inches="tight")
plt.show()