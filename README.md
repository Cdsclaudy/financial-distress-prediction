# Financial Distress Prediction

An interpretable, portfolio-ready reimplementation of a team project that predicts corporate financial distress from company-level financial indicators.

> **Reproducibility note:** The submitted report's results below are historical results, not results from the cleaned notebook in this repository. The chat attachment contains one linear-SVR cell and its output, not the complete original notebook. The notebook here reconstructs the analysis from the submitted report, available output, and dataset schema; its company-separated evaluation is intentionally different from the original experiment.

## Project overview

Financial distress can precede bankruptcy and affect creditors, investors, employees, suppliers, and customers. This project explores whether prior-period company indicators can identify distress.

The source dataset is the [Financial Distress dataset on Kaggle](https://www.kaggle.com/datasets/shebrahimi/financial-distress). It contains **3,672 company-period records** for **422 companies** over as many as **14 periods**, with 86 columns: company and time identifiers, the `Financial Distress` score, and features `x1`–`x83`. `x80` is categorical.

The project materials define distress as a score **less than or equal to -0.50**. In the supplied data, this threshold identifies **136 distressed records** (from 136 companies) and 3,536 healthy records, so only 3.7% of records are distressed. The CSV has no missing or duplicate rows. The report identifies `x25`, `x48`, and `x81` as strongly correlated with the target. Feature names are anonymized, limiting domain interpretation.

## Exploratory analysis

The notebook checks dataset shape and types, missing values, score and class distributions, company/time coverage, outliers, and feature-to-target correlations. It keeps `Company` available for group splitting but excludes it, `Time`, and categorical `x80` from model features, matching the submitted preprocessing description.

## Methods

The submitted project compared Linear Regression, SVR, KNN, Decision Tree, Random Forest, MLP, Elastic Net, and a stacked ensemble. The reported stack used Linear Elastic Net, Random Forest, and a neural network. The attached notebook output is from a linear SVR run: **94.46% accuracy**, **R² 0.468**, **MSE 0.718**, and **maximum error 3.98** on 451 validation records. The split and evaluation details in the original run are incomplete, so this single output should not be compared directly with the final report.

The report's final comparison gives:

| Model | Reported accuracy |
|---|---:|
| Elastic Net | 93.34% |
| Random Forest | 95.34% |
| MLP Regressor | 93.34% |
| Stacked model | 96.87% |

These are **as reported by the team**, not independently reproduced. The report also warns that the small dataset and high dimensionality may have led to overfitting. Accuracy alone is especially limited for this imbalanced dataset.

The reconstructed notebook predicts the numeric distress score, converts predictions to distress labels at the documented threshold, and reports both regression metrics and class-sensitive metrics (precision, recall, F1, and balanced accuracy). Its holdout split keeps each company wholly in either train or test to reduce company-level leakage. It does not claim to reproduce the submission's resampling or reported scores.

## Literature survey

The team's survey notes point to several recurring findings:

| Study | Finding in the team's notes | Relevance |
|---|---|---|
| Altman, Iwanicz-Drozdowska, Laitinen & Suvas, *Financial Distress Prediction in an International Context: A Review and Empirical Analysis of Altman's Z-Score Model* | Re-estimating the Z''-Score and accounting for year, firm size, age, industry, and country risk can improve prediction. | Distress patterns and model performance depend on company and market context. |
| Sreedharan, Khedr & El Bannany, *A Comparative Analysis of Machine Learning Classifiers and Ensemble Techniques in Financial Distress Prediction* | Neural networks performed strongly against decision trees, SVM, and ensemble approaches in the study summarized by the team. | Supports comparing nonlinear models rather than relying on one conventional method. |
| Yan, Chi & Lai, *Financial Distress Prediction and Feature Selection in Multiple Periods by Lassoing Unconstrained Distributed Lag Non-linear Models* | Combining lagged financial/macroeconomic indicators with logistic regression or SVM can improve early-warning analysis. | Motivates preserving time structure; random row splits can obscure it. |
| Ruan & Liu, *Financial Distress Prediction Using GA-BP Neural Network Model* | Genetic-algorithm optimization improved the reported BP neural-network accuracy from 77.27% to 81.82%. | Highlights the potential and tuning sensitivity of neural models. |
| Zizi et al., *Financial Distress Prediction: A Comparative Study between Neural Networks and Logistic Regression* | The notes report neural-network accuracies of 93.33% two years and 95.00% one year before distress, using selected financial ratios. | Shows prediction horizon and feature selection matter. |
| Pavlicko, Durica & Mazanec, *Ensemble Model of the Financial Distress Prediction in Visegrad Group Countries* | A RobustBoost/CART/k-NN ensemble outperformed individual methods in a large Central-European company dataset. | Provides precedent for the submitted stacking/ensemble approach. |
| Ashraf, Félix & Serrasqueiro, *Do Traditional Financial Distress Prediction Models Predict the Early Warning Signs of Financial Distress?* | The notes emphasize that predictive performance changes with the distress horizon and market context. | Supports evaluating early-warning performance, not accuracy alone. |
| Chen & Shen, *Financial Distress Prediction Using Hybrid Machine Learning Techniques* | The study compares feature-selection methods with CART and Random Forest models. | Motivates feature selection for this high-dimensional dataset. |
| Durica, Frnda & Svabova, *Financial Distress Prediction in Slovakia: An Application of the CART Algorithm* | A country-specific CART model reportedly reached 87.3% accuracy two years ahead and 91.9% one year ahead. | Reinforces that local economic context and warning horizon matter. |
| Malakauskas & Lakstutiene, *Financial Distress Prediction for Small and Medium Enterprises Using Machine Learning Technique* | On Baltic SME data, adding time, sales/asset changes, and overdue-history features improved logistic-regression and Random-Forest results; Random Forest had the strongest AUC and lowest EER in the notes. | Supports using multi-period signals and evaluating more than accuracy. |
| Salehi & Abedini, *Financial Distress Prediction in Emerging Market: Empirical Evidences from Iran* | Accounting data reportedly predicted distress up to three years ahead, with predictive ability declining at longer horizons; the authors caution against broad generalization from a small, specific sample. | Highlights both the value and limits of accounting indicators. |
| Lanbouri & Achchab, *A Hybrid Deep Belief Network Approach for Financial Distress Prediction* | A Deep Belief Network plus SVM reportedly predicted about 78% of test cases correctly, compared with about 62% for an ANN baseline. | Shows the potential of hybrid nonlinear approaches. |

The broader takeaway is that no single model is universally best: country, period, class balance, feature selection, and prediction horizon all matter. The current dataset's anonymized features and short panel make external validity and causal interpretation out of scope.

## Run locally

1. Use Python 3.9 or newer.
2. Create and activate a virtual environment.
3. Install project dependencies and the local package:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   pip install -e .
   ```

4. Download the dataset from the Kaggle link above and place the extracted CSV at `data/raw/Financial Distress.csv`. For a ZIP, use `data/raw/Financial Distress.csv.zip`. Alternatively set `FINANCIAL_DISTRESS_DATA` to the file path.
5. Launch `jupyter lab`, open `notebooks/financial_distress_analysis.ipynb`, and run all cells.

The raw dataset is not committed: check its Kaggle license and terms before redistributing it.

## Repository layout

```text
data/       Dataset instructions (raw data is local and git-ignored)
notebooks/  EDA and model evaluation
src/        Reusable dataset loading and feature preparation
tests/      Focused checks for the data helpers
```

## Limitations and next steps

- Only 422 companies and 136 distressed examples are available; reported accuracy may not generalize.
- The feature names are anonymized, and the reported high correlations are not evidence of causation.
- The original report uses regressors for a distress-prediction task and does not provide enough detail to reproduce every split, tuning choice, or resampling step.
- A company-separated holdout is more conservative than a random row split, but temporal validation and external-company testing would be stronger.
- Future work: assess calibrated classification models, feature selection, time-aware validation, and larger datasets; report recall/precision and false-negative costs alongside accuracy.