# Oil spill detection with a convolutional neural network

[Training notebook](ML_Oil_Spill.ipynb) · [Course report](21BEC065_21BEC063_ML_REPORT.pdf)

This coursework explores binary image classification for oil spill detection. The notebook uses a Keras convolutional network on 200 × 200 images. The report discusses broader applications including infrared imagery. The code takes one image per sample.

## Inspect the experiment

- The directory loaders split the images into training and validation subsets using an 80/20 split.
- Convolution and max pooling extract image features. Dropout precedes the final dense classification layers.
- The notebook contains saved training output. The dataset, a separate test set and trained weights are not bundled.

## Reproduce the training workflow

Use a fresh Jupyter kernel with TensorFlow/Keras, NumPy, Pillow and Matplotlib. The later analysis cells also use pandas, scikit-learn and seaborn.

1. Prepare a local image directory with one subdirectory per class. Check the labels with `training_set.class_indices`.
2. Run the import cell. Skip the optional Layer logging, archive extraction and example image cells, which depend on the original environment.
3. Set `base_dir` to the image directory. Run the training and validation generators, model definition, compile and callback cells in order.
4. Use the first `model.fit` call once. Inspect `history.history` and use `model.evaluate(validation_set)` for validation. The later training and logging cells require additional variables.

## Evaluation limits

For a confusion matrix, set `shuffle=False` on the validation generator before creating it. Reset the iterator before predicting and compare predictions with `validation_set.classes` in the same order. Validation scores do not establish performance on independent scenes. The illustrative figures in the report are not verified test results.

## Authors

- **Markand Joshi** , Electronics & Communication Department, Nirma University
- **Rudra Malaviya** , Electronics & Communication Department, Nirma University
