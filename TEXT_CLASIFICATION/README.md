Loading dataset...
Loading dataset...
Loading dataset...
Total samples: 18846
Total classes: 20
Train size: 15076
Test size: 3770

Extracting features...
Feature extraction completed.

Training Linear SVM...

Linear SVM Performance:
Accuracy: 0.6830238726790451
Precision: 0.6798715938597237
Recall: 0.6724101123064495
F1 Score: 0.6732507298982274

Performing Grid Search for SVM (RBF + Linear)...
Best Parameters: {'C': 10, 'gamma': 'scale', 'kernel': 'rbf'}

Best SVM Performance:
Accuracy: 0.7084880636604775
Precision: 0.7164179547945932
Recall: 0.6985830369478515
F1 Score: 0.7021452111092965

Classification Report:

              precision    recall  f1-score   support

           0       0.53      0.53      0.53       160
           1       0.65      0.69      0.67       195
           2       0.73      0.69      0.71       197
           3       0.67      0.67      0.67       196
           4       0.77      0.66      0.71       193
           5       0.83      0.82      0.83       198
           6       0.79      0.72      0.76       195
           7       0.46      0.77      0.58       198
           8       0.68      0.67      0.68       199
           9       0.85      0.78      0.81       199
          10       0.93      0.84      0.88       200
          11       0.87      0.77      0.82       198
          12       0.61      0.72      0.66       197
          13       0.77      0.78      0.78       198
          14       0.75      0.73      0.74       197
          15       0.74      0.78      0.76       199
          16       0.63      0.66      0.65       182
          17       0.85      0.71      0.78       188
          18       0.62      0.64      0.63       155
          19       0.59      0.32      0.41       126

    accuracy                           0.71      3770
   macro avg       0.72      0.70      0.70      3770
weighted avg       0.72      0.71      0.71      3770


Training Random Forest...

Random Forest Performance:
Accuracy: 0.6320954907161803


Training Random Forest...


Random Forest Performance:
Accuracy: 0.6320954907161803
Precision: 0.6221032713801552
Recall: 0.6175666629436112

Training Random Forest...

Random Forest Performance:
Accuracy: 0.6320954907161803
Precision: 0.6221032713801552
Recall: 0.6175666629436112
F1 Score: 0.6134595155677689

Accuracy: 0.6320954907161803
Precision: 0.6221032713801552
Recall: 0.6175666629436112
F1 Score: 0.6134595155677689

F1 Score: 0.6134595155677689


================ FINAL COMPARISON ================
================ FINAL COMPARISON ================
Linear SVM Accuracy      : 0.6830
Best SVM Accuracy        : 0.7085
Random Forest Accuracy   : 0.6321
==================================================
==================================================


Execution completed successfully.
PS C:\Users\LIYAZ KHAN\Desktop\PE3PROJECT>