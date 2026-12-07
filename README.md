# PUSL3123 Assessment 1: Source Code

CIFAR-10 classification with an MLP and CNNs in PyTorch: baseline models, regularisation, and width/depth variations.

## Files
- Exercise1_MLP.ipynb: Multi-Layer Perceptron classifier
- Exercise2_CNN.ipynb: CNN and MLP vs CNN comparison (loads exercise1_mlp_results.json and exercise1_mlp.pt)
- Exercise3_Regularisation.ipynb: dropout and data augmentation
- Exercise4_WidthDepth.ipynb: width and depth variations (summary graphs load ex4_results.json)
- Results folder (results of exercises 1-4)

## Dependencies
Python 3.10+ with: torch, torchvision, numpy, matplotlib, scikit-learn
Install with: pip install -r requirements.txt
(Google Colab has all of these pre-installed.)

## How to run
1. Keep all files in one folder.
2. Results are inside a separate results folder. When running Exercise2_CNN.ipynb make sure to upload the exercise1_mlp_results.json to the notebook folder.
3. Recommended: Google Colab. Upload the notebooks and the files.
4. CIFAR-10 is downloaded automatically to ./data on the first run.
5. Run each notebook from top to bottom. Exercise 1 must have been run to create the saved results used by Exercise 2.

## Notes
- Random seed 42 and the same data split (45,000 train / 5,000 validation / 10,000 test) are used in all notebooks.
- Approximate run time on a Colab T4 GPU: Exercise 1 about 2 min, Exercise 2 about 3 min, Exercise 3 about 25-30 min, Exercise 4 about 15-25 min.
- GPU non-determinism means results can differ slightly between runs (typically under one percentage point). The reported values come from the runs saved in the submitted notebooks.
