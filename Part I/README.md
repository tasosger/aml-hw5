# Part I: ECG image classification

MLP and CNN experiments for five-class ECG heartbeat classification, including a BlurPool structural modification. The notebook includes the completed runs, comparisons, and accuracy plots; the report also includes the written exercises.

## Files

- `HW5.ipynb`: executed notebook with training, evaluation, and prediction code.
- `HW5_Report.pdf`: report with identifying details removed.
- `hw5_written.tex`: cover and written-answer source.
- `build_report.py`: rebuilds the report from the notebook and LaTeX source.
- `submission_final.csv`: 21,892 test predictions from the CNN selected by validation Macro-F1.
- `HW5_Code.zip`: packaged executed notebook under `hw5/`.
- `requirements.txt`: Python dependencies for the notebook and report build.

## Running the notebook

The notebook is configured for Google Colab with a GPU. Put `HW5_ECG_Data.zip` in Google Drive's top-level `MyDrive` folder, then run the cells in order. Training uses the supplied train/validation split and fixed seed 5785.

For the prediction section, join the `aml-homework-5` Kaggle competition and enable access to a Colab secret named `KAGGLE_API_TOKEN`. The competition download supplies the test data and sample submission. Dataset files, credentials, and model checkpoints are not included in this repository.

The completed outputs can be reviewed without rerunning training. The best validation CNN is the two-convolution model with dropout 0.5 and learning rate 0.1: validation Macro-F1 0.8597 after 10 epochs. Its public leaderboard score was 0.42241; an earlier submission scored 0.46160. The notebook reports the BlurPool result separately.

## Rebuilding the report

From this directory, install the Python dependencies and ensure Pandoc and XeLaTeX are available on your PATH:

```shell
python -m pip install -r requirements.txt
python build_report.py
```

The build uses saved notebook outputs and does not retrain models. Temporary files are written to `tmp/`, which Git ignores. The repository copy omits personal identification and the leaderboard screenshot; the experimental results are preserved.

## Reference

Zhang, R. (2019). [Making Convolutional Networks Shift-Invariant Again](https://proceedings.mlr.press/v97/zhang19a.html). ICML, PMLR 97, 7324-7334.
