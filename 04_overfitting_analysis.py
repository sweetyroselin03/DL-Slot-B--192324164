from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=400, n_features=20, n_informative=5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

overfit_model = DecisionTreeClassifier(max_depth=None, random_state=42)
overfit_model.fit(X_train, y_train)
print("Unpruned Tree - Train Acc:", accuracy_score(y_train, overfit_model.predict(X_train)))
print("Unpruned Tree - Test Acc: ", accuracy_score(y_test, overfit_model.predict(X_test)))

regularized_model = DecisionTreeClassifier(max_depth=3, random_state=42)
regularized_model.fit(X_train, y_train)
print("Depth-3 Tree  - Train Acc:", accuracy_score(y_train, regularized_model.predict(X_train)))
print("Depth-3 Tree  - Test Acc: ", accuracy_score(y_test, regularized_model.predict(X_test)))
