# Biweekly Report

# Dhilan Amin

## Adversarial_DeepFool_Interpretability_CIFAR10.ipynb

In this file I test three papers from the lectures on a CIFAR-10 convolutional network in Keras: "Explaining and Harnessing Adversarial Examples" (Goodfellow et al., Session 11), "DeepFool" (Moosavi-Dezfooli et al., Session 12) and "Methods for Interpreting and Understanding Deep Neural Networks" (Montavon et al., Session 13). RandAugment (Session 10) is used as a comparison. I train the same network three ways (standard, RandAugment, FGSM adversarial training), with three seeds each.

**Adversarial examples.** On logistic regression, the smallest per-pixel change that flips an image shrank from 10.3/255 to 2.0/255 as the images went from 4 × 4 to 32 × 32. This is because ‖w‖₁/‖w‖₂ grew like √n, which is the paper's "linear in high dimensions" argument checked exactly. The standard network's validation accuracy fell from 69.3% to 44.4% under an FGSM change of just 1/255 per pixel, while random noise of 16/255 cost only 3 points. Adversarial training cost about 8 points of clean accuracy but kept 26% under FGSM at 8/255 (standard: 3%). RandAugment matched standard accuracy, overfit far less, and gave no adversarial robustness.

**Distance to the decision boundary.** DeepFool flipped every image with an average change of only 0.8% of the image's size (ρ_adv = 0.0080), 3 to 4 times closer than the networks in the paper. Adversarial training moved images 3.5× further (0.0279). The first linear step predicted the distance to within about 3.5% for the median image, but almost always slightly underestimated it. The nearest wrong class was usually a similar one (car ↔ truck, cat ↔ dog), and confidence ranked distance almost perfectly (rank correlation 0.979).

**Interpretation.** The adversarially trained network's activation-maximization prototypes look like airplanes, cars and horses; the standard network's are gray noise. Across five attribution methods, pixel-flipping and a sanity check against an untrained network showed that the most plausible-looking heatmap (LRP α=1, β=0) was worse than random and half determined by the image itself, while the noisy-looking gradient × input was the most faithful.

**Test set.** Clean accuracy 69.7% (standard), 69.2% (RandAugment), 61.3% (adversarial). Under FGSM at 8/255: 4.7%, 2.2% and 27.9%. ρ_adv: 0.0084, 0.0099 and 0.0299.

## Running it

1. Download the CIFAR-10 image folders from https://github.com/YoongiKim/CIFAR-10-images (Code → Download ZIP) and put the `train` and `test` folders in a folder named `Data` next to the notebook.
2. Install the requirements: `pip install tensorflow pandas matplotlib scikit-image lime jupyter`.
3. Run the notebook top to bottom. Training the 9 networks took about 1.5 hours on a 2-core CPU, and the analysis about another hour. Each network is saved to `results/` and loaded instead of retrained if it exists.

`Data/` and the saved weight files are left out of this repository because of their size.
