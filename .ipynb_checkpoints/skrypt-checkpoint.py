import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# 1. Wczytaj dane
df = pd.read_csv("car_evaluation_encoded.csv")

# 2. Podziel na cechy i etykiety
X = df.drop("class", axis=1)
y = df["class"]

# 3. Podziel na dane treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Utwórz i wytrenuj drzewo
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 5. Zbadaj strukturę drzewa
n_nodes = clf.tree_.node_count
max_depth = clf.tree_.max_depth

# Oblicz długości ścieżek do każdego liścia
def get_leaf_paths(tree):
    from collections import deque
    paths = []
    queue = deque([(0, 1)])  # (node_id, depth)
    while queue:
        node_id, depth = queue.popleft()
        left = tree.children_left[node_id]
        right = tree.children_right[node_id]
        if left == -1 and right == -1:
            paths.append(depth)
        else:
            if left != -1:
                queue.append((left, depth + 1))
            if right != -1:
                queue.append((right, depth + 1))
    return paths

leaf_path_lengths = get_leaf_paths(clf.tree_)
max_path_length = max(leaf_path_lengths)
min_path_length = min(leaf_path_lengths)

# 6. Wyniki
print(f"Liczba węzłów: {n_nodes}")
print(f"Głębokość drzewa: {max_depth}")
print(f"Liczba ścieżek do liści: {len(leaf_path_lengths)}")
print(f"Najkrótsza ścieżka do liścia: {min_path_length}")
print(f"Najdłuższa ścieżka do liścia: {max_path_length}")
print(f"Średnia długość ścieżki: {sum(leaf_path_lengths) / len(leaf_path_lengths):.2f}")

# 7. (Opcjonalnie) wizualizacja drzewa
plt.figure(figsize=(20, 10))
plot_tree(clf, feature_names=X.columns, class_names=clf.classes_, filled=True, rounded=True)
plt.title("Drzewo decyzyjne – Car Evaluation")
plt.show()
