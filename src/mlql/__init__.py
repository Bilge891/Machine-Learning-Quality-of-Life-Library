from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from .core import AutoModel

__version__ = "1.0.0"

lreg = AutoModel(LogisticRegression(max_iter=2000, class_weight='balanced'), task="clf")
rfc  = AutoModel(RandomForestClassifier(max_depth=5, min_samples_split=5), task="clf")
svc  = AutoModel(SVC(probability=True, kernel='rbf', C=1.0), task="clf")
knn  = AutoModel(KNeighborsClassifier(n_neighbors=5, weights='uniform'), task="clf")
gbc  = AutoModel(GradientBoostingClassifier(max_depth=3, n_estimators=100), task="clf")
dtree = AutoModel(DecisionTreeClassifier(max_depth=5, class_weight='balanced'), task="clf")

linreg = AutoModel(LinearRegression(), task="reg")
rfr    = AutoModel(RandomForestRegressor(max_depth=5, min_samples_split=5), task="reg")

from sklearn.naive_bayes import MultinomialNB
from sklearn.calibration import CalibratedClassifierCV

spam_nb = AutoModel(CalibratedClassifierCV(estimator=MultinomialNB(), method='sigmoid', cv=5), task="clf")