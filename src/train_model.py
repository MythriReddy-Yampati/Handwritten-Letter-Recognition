import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import confusion_matrix
import seaborn as sns

from preprocess import load_dataset


print("Preparing dataset...")

X_train,X_test,y_train,y_test = load_dataset(
    "dataset/A_Z Handwritten Data.csv",
    rows=60000
)


print("Building CNN model...")

model = Sequential()

model.add(Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D((2,2)))

model.add(Conv2D(128,(3,3),activation='relu'))

model.add(Flatten())

model.add(Dense(256,activation='relu'))
model.add(Dropout(0.4))

model.add(Dense(26,activation='softmax'))

model.compile(
    optimizer=Adam(),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


print("Training model...")

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_data=(X_test,y_test)
)


print("Evaluating model...")

loss,accuracy = model.evaluate(X_test,y_test)

print("Test Accuracy:",accuracy)


print("Saving model...")

model.save("models/handwritten_letter_model.h5")


print("Saving accuracy plot...")

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend(["Train","Validation"])

plt.savefig("results/accuracy_plot.png")


print("Generating confusion matrix...")

y_pred = model.predict(X_test)
y_pred = y_pred.argmax(axis=1)

cm = confusion_matrix(y_test,y_pred)

plt.figure(figsize=(10,8))
sns.heatmap(cm,cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("results/confusion_matrix.png")

print("Training completed.")