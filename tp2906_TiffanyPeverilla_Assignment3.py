import numpy as np
from scipy.io import loadmat
import nibabel as nib
from nilearn import masking
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# For reproducibility
np.random.seed(42)

# Loading labels
labels_data = loadmat('label.mat')
y = labels_data['label'].flatten()

filepaths = ["sub-01/ses-test/func/sub-01_ses-test_task-fingerfootlips_bold.nii",
             "sub-01/ses-retest/func/sub-01_ses-retest_task-fingerfootlips_bold.nii"]
# print(f"Original data shape: {data.shape}") # (x,y,z,timepoints) where xyz are voxel coords with BOLD intensity
# print(f"Brain mask shape: {brain_mask.shape}") # (x,y,z) binary with 0 being not included, 1 included
# print(f"Masked data shape: {masked_brain.shape}") # (timepoints, voxel_features) with voxel_features < x*y*z

for filepath in filepaths:
    best_overall_score = 0
    best_overall_params = {}

    print(f"{'='*60}")
    print(f"FOR FILEPATH: {filepath}")
    print(f"{'='*60}")
    # Try different brain mask thresholds
    thresholds = [30, 40, 50, 60]

    for threshold in thresholds:
        print(f"Testing threshold: {threshold}")
        # STEP 1: Preprocessing (Creating mask)
        img = nib.load(filepath)
        data = img.get_fdata()
        mean_img = np.mean(data, axis = 3)

        intensity_threshold = np.percentile(mean_img, threshold)
        brain_mask = mean_img > intensity_threshold

        brain_mask_img = nib.Nifti1Image(brain_mask.astype(np.float32), img.affine, img.header)

        # STEP 2: Feature Extraction
        # Apply mask to the data
        masked_brain = masking.apply_mask(filepath, brain_mask_img)

        # Optional: PCA for dimensionality reduction
        pca_components = [50, 100, 120] # max 184 (min(n_samples, n_features)) due to full svd_solver

        for n in pca_components:
            pca = PCA(n_components=n)
            X = pca.fit_transform(masked_brain)
            print(f"After PCA shape: {X.shape}")
            print(f"Explained variance: {np.sum(pca.explained_variance_ratio_):.3f}")

            # STEP 3-5: Classification and K-Fold CV, Parameter Tuning
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],           # Regularization (higher = less regularization)
                'kernel': ['linear', 'rbf'], # Different kernel types
                'gamma': ['scale', 0.001, 0.01, 0.1],  # For rbf kernels
            }

            k_values = [4, 8, 16, 30]

            for k in k_values:
                svm_model = SVC(random_state=42)
                grid_search = GridSearchCV(svm_model, param_grid, cv=k, scoring='accuracy', verbose=0, n_jobs=-1)
                grid_search.fit(X,y)

                print(f"K={k}: Best CV accuracy = {grid_search.best_score_:.4f}, Best params = {grid_search.best_params_}")
                
                # Track overall best
                if grid_search.best_score_ > best_overall_score:
                    best_overall_score = grid_search.best_score_
                    best_overall_params = {
                        'threshold': threshold,
                        'n_components': n,
                        'k_folds': k,
                        'svm_params': grid_search.best_params_
                    }

    # Final results
    print(f"\n{'='*60}")
    print(f"BEST OVERALL RESULTS")
    print(f"{'='*60}")
    print(f"Best CV Accuracy: {best_overall_score:.4f}")
    print(f"Best Parameters:")
    print(f"  Threshold: {best_overall_params['threshold']}")
    print(f"  PCA components: {best_overall_params['n_components']}")
    print(f"  K-folds: {best_overall_params['k_folds']}")
    print(f"  SVM params: {best_overall_params['svm_params']}")

