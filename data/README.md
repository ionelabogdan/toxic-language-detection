# Input data (not redistributed)

Place the exact source CSV files in this directory:

- `labeled_data.csv`: Davidson et al., https://github.com/t-davidson/hate-speech-and-offensive-language
- `jigsaw-toxic-comment-train.csv`: Jigsaw Multilingual Toxic Comment Classification, https://www.kaggle.com/competitions/jigsaw-multilingual-toxic-comment-classification/data

Use the source file SHA-256 values in `../manifests/dataset_audit.json` to identify the exact inputs. Follow the respective data access and license terms. Davidson identifiers refer to zero-based row positions in the hashed source file; Jigsaw identifiers retain the original IDs.

`combined_balanced_50_50.csv` is optional and is needed only to repeat the historical audit of the earlier Combined dataset. The final Combined dataset is constructed from the two source datasets by `prepare_datasets.py`.
