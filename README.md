# Oil spill detection with a convolutional neural network

[Original notebook](ML_Oil_Spill.ipynb) · [Course report](21BEC065_21BEC063_ML_REPORT.pdf) · [Metric audit](evaluate.py) · [New training script](train.py)

This project explores whether a CNN can distinguish images with and without oil spills. Its most useful finding is how easily class imbalance can hide a failed classifier.

## What the saved predictions show

The notebook's confusion matrix contains 235 samples. The model predicted class 0 for every image, matching the majority baseline at **95.74% accuracy**. It missed every class 1 example.

| Actual label | Predicted 0 | Predicted 1 | Recall |
| --- | ---: | ---: | ---: |
| Class 0 | 225 | 0 | 100% |
| Class 1 | 10 | 0 | 0% |

**Balanced accuracy was 50%**, the average of the two recall values. Class 1 precision is undefined because the model never predicted that class. The archived files do not establish which numeric label meant oil, so the matrix cannot establish spill recall.

To check the arithmetic from the saved counts, run these commands with Python 3. No dataset or third-party packages are required.

```sh
python evaluate.py
python -m unittest -v
```

## Original experiment

The notebook defines a CNN with 200 × 200 RGB inputs, three convolution and pooling stages, dropout and a 128-unit dense layer. It uses augmented training images and an 80/20 training and validation split. The saved evaluation references `X_test` and `y_test` without defining them. The original images, class mapping and trained weights are unavailable, so the independence of the 235 samples is unknown.

## Run a new experiment

The revised workflow keeps the convolutional architecture and uses a two-class softmax output. It weights classes by inverse frequency in the training split, selects weights using validation loss and pairs predictions with labels from the same test batch. These changes have yet to be evaluated on real spill images.

On Linux with Python 3.12, run the synthetic check first. It trains for one epoch on random pixels and verifies the output files and class counts.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

For real data, place labelled images in all six folders below. Keep images from the same scene, including crops and augmented copies, together in one split to prevent leakage.

| Split | Class 0 | Class 1 |
| --- | --- | --- |
| Training | `data/train/no_spill/` | `data/train/spill/` |
| Validation | `data/validation/no_spill/` | `data/validation/spill/` |
| Test | `data/test/no_spill/` | `data/test/spill/` |

This label order applies only to the new script. Reserve the test split for the final evaluation.

```sh
python train.py data --epochs 30 --output runs/experiment-01
```

Choose a fresh output directory for each run. It will contain the saved model (`model.keras`), loss history (`history.csv`) and test metrics (`test.json`). Check spill recall alongside precision to see how many spills were missed and how often a spill alert was correct.

## Original coursework

Markand Joshi and Rudra Malaviya, Electronics & Communication Department, Nirma University.
