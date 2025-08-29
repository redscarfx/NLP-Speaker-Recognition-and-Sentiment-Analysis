import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn import metrics
from sklearn.model_selection import cross_validate

def gaussian_smoothing(pred, size):
    kernel = np.exp(-(np.linspace(-(size//2), size//2, size)**2) / (2.0 * (size/5.0)**2))
    kernel /= np.sum(kernel) 
    return np.convolve(pred, kernel, mode='same') 

def model_evaluation_movies(model, X, alllabsM=[], cv=5):
	X_train, X_test, y_train, y_test = train_test_split(X, alllabsM, test_size=0.2, random_state=42)
	model.fit(X_train, y_train)
	y_pred = model.predict(X_test)
	scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy', n_jobs=-1)
	print("Cross-validation scores: {}".format(scores))
	print("Average cross-validation score: {:.2f}".format(scores.mean()))
	print("Accuracy: {:.2f}".format(metrics.accuracy_score(y_test, y_pred)))
	print("Precision: {:.2f}".format(metrics.precision_score(y_test, y_pred)))
	print("Recall: {:.2f}".format(metrics.recall_score(y_test, y_pred)))
	print("F1-score: {:.2f}".format(metrics.f1_score(y_test, y_pred)))
	sns.heatmap(metrics.confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
	plt.show()
	print(metrics.classification_report(y_test, y_pred))
	return model


def model_evaluation_pres(model, X, alllabsM=[], cv=5, sigma=3, name=""):
    cv_results = cross_validate(model, X, alllabsM, cv=cv, scoring=['roc_auc','f1', 'average_precision'])
    f1 = np.mean(cv_results['test_f1'])
    auc = np.mean(cv_results['test_roc_auc'])
    average_precision = np.mean(cv_results['test_average_precision'])
    print(f"AUC: {auc:.2f}")
    print(f"F1: {f1:.2f}")
    print(f"Average Precision: {average_precision:.2f}")
    model.fit(X, alllabsM)
    y_pred = model.predict(X)
    y_pred = gaussian_smoothing(y_pred, sigma)
    y_pred_binary = np.where(y_pred >= 0, 1, -1)
    print("classification report: \n", metrics.classification_report(alllabsM, y_pred_binary, zero_division=0))
    cm = metrics.confusion_matrix(alllabsM, y_pred_binary)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_normalized[np.isnan(cm_normalized)] = 0  
    sns.heatmap(cm_normalized, annot=True, cmap="Blues")
    plt.xlabel('Predicted labels')
    plt.ylabel('True labels')    
    plt.title(f'Confusion matrix of the classifier {name}')
    plt.show()
    
    return model

	