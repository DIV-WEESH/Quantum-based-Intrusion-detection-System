!pip install pennylane
!pip install torch
!pip install scikit-learn


import pandas as pd
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# ===============================
# 1 Load NSL-KDD dataset
# ===============================

columns = [
"duration","protocol_type","service","flag","src_bytes","dst_bytes",
"land","wrong_fragment","urgent","hot","num_failed_logins",
"logged_in","num_compromised","root_shell","su_attempted",
"num_root","num_file_creations","num_shells","num_access_files",
"num_outbound_cmds","is_host_login","is_guest_login",
"count","srv_count","serror_rate","srv_serror_rate",
"rerror_rate","srv_rerror_rate","same_srv_rate",
"diff_srv_rate","srv_diff_host_rate","dst_host_count",
"dst_host_srv_count","dst_host_same_srv_rate",
"dst_host_diff_srv_rate","dst_host_same_src_port_rate",
"dst_host_srv_diff_host_rate","dst_host_serror_rate",
"dst_host_srv_serror_rate","dst_host_rerror_rate",
"dst_host_srv_rerror_rate","label","difficulty"
]

url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B_20Percent.txt"

data = pd.read_csv(url, names=columns)

# ===============================
# 2 Clean Dataset
# ===============================

data = data.drop("difficulty", axis=1)

# Convert attack types to binary
data['label'] = data['label'].apply(lambda x: 0 if x == 'normal' else 1)

# ===============================
# 3 Balance Dataset
# ===============================

from sklearn.utils import resample

normal = data[data.label == 0]
attack = data[data.label == 1]

min_samples = min(len(normal), len(attack))

normal_balanced = resample(
    normal,
    replace=False,
    n_samples=min_samples,
    random_state=42
)

attack_balanced = resample(
    attack,
    replace=False,
    n_samples=min_samples,
    random_state=42
)

data = pd.concat([normal_balanced, attack_balanced])

# Shuffle dataset
data = data.sample(frac=1).reset_index(drop=True)
# ===============================
# 3 Encode categorical features
# ===============================

categorical = ["protocol_type","service","flag"]

for col in categorical:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# ===============================
# 4 Split features and labels
# ===============================

X = data.drop("label", axis=1)
y = data["label"]

# Random forest for 20 most important features

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)

rf.fit(X, y)

importance = rf.feature_importances_

# Select top 20 important features
indices = np.argsort(importance)[-20:]

X = X.iloc[:, indices]

# ===============================
# 5 Feature Scaling
# ===============================

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ===============================
# 6 Dimensionality Reduction
# ===============================

from sklearn.decomposition import PCA

pca = PCA(n_components=8)
X = pca.fit_transform(X)

# Keep 4 features for quantum circuit
X = X[:, :4]

# ===============================
# 7 Train Test Split
# ===============================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)

import torch

X_train = torch.tensor(X_train).float()
X_test = torch.tensor(X_test).float()

y_train = torch.tensor(y_train.values).long()
y_test = torch.tensor(y_test.values).long()

# ===============================
# 8 Quantum Circuit
# ===============================

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights1, weights2):

    qml.AngleEmbedding(inputs, wires=range(n_qubits))

    qml.StronglyEntanglingLayers(weights1, wires=range(n_qubits))
    qml.StronglyEntanglingLayers(weights2, wires=range(n_qubits))

    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

# Define the shapes for the trainable quantum weights
weight_shapes = {
    "weights1": (1, n_qubits, 3),  # 1 layer of StronglyEntanglingLayers
    "weights2": (1, n_qubits, 3)   # 1 layer of StronglyEntanglingLayers
}

# Create the TorchLayer for the quantum circuit
quantum_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

# ===============================
# 9 Hybrid QNN Model
# ===============================

class QNN_IDS(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(4,16)
        self.fc2 = nn.Linear(16,4)
        self.quantum = quantum_layer
        self.fc3 = nn.Linear(4,2)

    def forward(self,x):

        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.quantum(x)
        x = self.fc3(x)

        return x

model = QNN_IDS()

optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
loss_fn = nn.CrossEntropyLoss()

# ===============================
# 10 Training
# ===============================

epochs = 200

for epoch in range(epochs):

    optimizer.zero_grad()

    outputs = model(X_train)

    loss = loss_fn(outputs, y_train)

    loss.backward()

    optimizer.step()

    print("Epoch:", epoch, "Loss:", loss.item())

# ===============================
# 11 Testing Accuracy
# ===============================

with torch.no_grad():

    preds = model(X_test)
    predicted = torch.argmax(preds, axis=1)

accuracy = (predicted == y_test).float().mean()

print("Accuracy:", accuracy.item())


from sklearn.metrics import classification_report

print(classification_report(y_test.numpy(), predicted.numpy()))

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test.numpy(), predicted.numpy())

plt.imshow(cm)
plt.title("Confusion Matrix")
plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.show()

from sklearn.metrics import roc_curve, auc

probs = torch.softmax(preds, dim=1)[:,1].numpy()

fpr, tpr, _ = roc_curve(y_test.numpy(), probs)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr)
plt.title("ROC Curve (AUC = %0.2f)" % roc_auc)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

import seaborn as sns
import pandas as pd

# Convert your processed data back to DataFrame (important)
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
df['label'] = y.values

# Plot
df_sample = df.sample(500, random_state=42)

sns.pairplot(df_sample, hue='label')