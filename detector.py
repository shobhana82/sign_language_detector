import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

print("Loading dataset...")

# Load CSV files
train_df = pd.read_csv("sign_mnist_train.csv")
test_df = pd.read_csv("sign_mnist_test.csv")

print("Preparing data...")

# Prepare data
x_train = train_df.drop("label", axis=1).values / 255.0
y_train = train_df["label"].values

x_test = test_df.drop("label", axis=1).values / 255.0
y_test = test_df["label"].values

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

lb = LabelBinarizer()
y_train = lb.fit_transform(y_train)
y_test = lb.transform(y_test)

print("Building model...")

# Build model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dense(24, activation='softmax')
])

# Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("Training model...")

# Train model
model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=10)

print("Saving model...")

# Save model to file
model.save("sign_language_model.h5")
print("✅ Model saved successfully as 'sign_language_model.h5'")

# Test prediction
sample_index = 0
plt.imshow(x_test[sample_index].reshape(28, 28), cmap="gray")
plt.title("True Label: " + str(lb.classes_[np.argmax(y_test[sample_index])]))
plt.show()

prediction = model.predict(x_test[sample_index].reshape(1, 28, 28, 1))
print("Predicted Label:", lb.classes_[np.argmax(prediction)])
