import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import random
base_dir = os.path.dirname(os.path.dirname(__file__))   # project root
train_dir = os.path.join(base_dir, "data", "training_set")
test_dir = os.path.join(base_dir, "data", "test_set")

IMG_SIZE = 64  

def load_image(img_path):
    try:
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        return img.flatten()
    except:
        return None

def load_data(folder_path):
    X, y = [], []
    with ThreadPoolExecutor() as executor:
        for label, folder in enumerate(["cats", "dogs"]):
            path = os.path.join(folder_path, folder)
            if not os.path.exists(path):
                print(f"⚠️ Folder not found: {path}")
                continue
            img_files = [os.path.join(path, f) for f in os.listdir(path)]
            results = list(executor.map(load_image, img_files))
            for result in results:
                if result is not None:
                    X.append(result)
                    y.append(label)
    return np.array(X), np.array(y)

print(" Loading training data...")
X_train, y_train = load_data(train_dir)

print("Loading test data...")
X_test, y_test = load_data(test_dir)

print(" Applying PCA...")
pca = PCA(n_components=100)  
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print(" Training Logistic Regression model...")
clf = LogisticRegression(max_iter=1000, solver='liblinear')
clf.fit(X_train_pca, y_train)

print(" Evaluating...")
y_pred = clf.predict(X_test_pca)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Test Accuracy: {accuracy * 100:.2f}%")

def prediction_samples(num_images=12):
    indices = random.sample(range(len(X_test)), num_images)
    plt.figure(figsize=(12, 6))
    for i, idx in enumerate(indices):
        plt.subplot(3, 4, i + 1)
        img = X_test[idx].reshape(IMG_SIZE, IMG_SIZE, 3).astype(np.uint8)

        pred_label = "Cat" if y_pred[idx] == 0 else "Dog"
        true_label = y_test[idx]
        color = "green" if y_pred[idx] == true_label else "red"

        plt.imshow(img)
        plt.axis("off")
        plt.title(f"Pred: {pred_label}", fontsize=10, color=color, fontweight="bold")

    plt.suptitle("Prediction Samples (Green=Correct, Red=Wrong)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

prediction_samples(num_images=12)

cm = confusion_matrix(y_test, y_pred)
cm_percent = cm.astype("float") / cm.sum() * 100

plt.figure(figsize=(6, 5))
sns.heatmap(cm_percent, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=["Cat", "Dog"], yticklabels=["Cat", "Dog"],
            cbar=False, annot_kws={"size": 12, "weight": "bold", "color": "white"})
plt.title("Confusion Matrix (%)", fontsize=14, fontweight="bold")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.show()

plt.figure(figsize=(8, 6))
plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train,
            cmap='coolwarm', edgecolors='k', alpha=0.7)
plt.title("PCA: Training Data (2D Projection)", fontsize=14, fontweight="bold")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.colorbar(label='Label (0=Cat, 1=Dog)')
plt.show()
