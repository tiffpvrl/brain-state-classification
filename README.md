README – Brain State Classification with PCA & SVM
STATSGR5293 Computer Vision HW3 Submitted by Tiffany Peverilla (tp2906)
========================================================================

---------
Overview:
---------
This project aims to first segment ROI on fMRI BOLD data containing brain activity corresponding to 
rest, finger movement, lip movement, and foot movement. Then, using the ROI, reduce dimensionality with PCA.
Afterwards, using an SVM classifier, classify which brain activity each image corresponds to. 

------------------------
Parameter Tuning Process
------------------------
During parameter tuning, I processed both ses-test and ses-retest on a combination of the following parameters:

1. Brain Mask Threshold
My masking method was to take the average voxel intensity across 184 timepoints for every (x,y,z) position and
mask it (include/exclude) based on a percentile threshold. For a threshold of 30th percentile, for example, the mask
only takes intensities above the 30th percentile as brain voxels, and the rest as background.

A higher threshold would suggest a higher contrast image, vs a lower threshold would suggest lower contrast.
The thresholds/percentiles I tuned on were [30, 40, 50, 60].

2. PCA Components
I also decided to reduce dimensionality with PCA. Since the shape of my masked_brain is (184, n_features),
the maximum # of components I could use is 184. Thus, I decided to test it out with [50, 100, 120] components.
For the most part, just using 100 components already explained >0.95 of the variance from the original data, so
I felt it was unnecessary to go above 120 for parameter tuning.

3. K-Folds
My K-Fold cross validation was done on k = [4, 8, 16, 30].
I decided to max out on 30 because the least populated class in y (labels) only has 30 members. If I had done
k=40, for example, the validation would have excluded at least one label in y due to lack of data.

4. SVM Parameters
- 'C': [0.01, 0.1, 1, 10, 100]
C is the regularization term for SVM. I made sure to include various orders of magnitude for the parameter tuning.
Less regularization -> The higher the C, the smaller the margins for SVM, the more it is focused on minimizing misclassifications.
More regularization -> The smaller the C, the bigger the margins for SVM, the more it is focused on reducing overfitting.

- 'kernel': ['linear', 'rbf']
Linear SVM works better on linearly separable data, while RBF SVM works on non-linear, more complex data.

- 'gamma': ['scale', 0.001, 0.01, 0.1]
This is only for the RBF SVM. The gamma parameter determines the influence radius.
Higher gamma values means more complex decision boundaries, while lower gamma values creates smoother boundaries.

--------------------------------
Final Parameters and CV Accuracy
--------------------------------
FOR SES-TEST
Best CV Accuracy was 0.8969
Parameters:
1. Threshold = 50
2. PCA components = 100
3. K-Folds = 30
4. SVM {'C':0.01, 'gamma': scale, 'kernel': linear}

FOR SES-retest
Best CV Accuracy was 0.8627
Parameters:
1. Threshold = 60
2. PCA components = 120
3. K-Folds = 30
4. SVM {'C':0.01, 'gamma': scale, 'kernel': linear}
