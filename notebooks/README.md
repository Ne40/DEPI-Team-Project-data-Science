# Road Accident Risk Prediction — Organized Notebooks

These five notebooks are a readability-only reorganization of the uploaded project. The model settings, dataset paths, sampling, temporal splits, feature definitions and metrics have been retained. No training or data download was run during this reorganization.

## Run order
1. `01_Data_Integration.ipynb` — source loading, road matching, traffic, weather and integration.
2. `02_Integration_Validation.ipynb` — spatial checks, uncertainty quarantine and extended pilot.
3. `03_Experimental_Accident_Modeling.ipynb` — initial pilot experiment.
4. `04_Large_Scale_Experimental_Modeling.ipynb` — multi-year experiment.
5. `05_Advanced_Model_Optimization.ipynb` — historical features, model selection and experimental calibration.

Place the five notebooks in your existing Notebook directory, alongside the same project data. Keep the existing `data/Data+/integration_output` files. If you only need to read past results, open the notebooks in `original_notebooks/` rather than rerunning training. The organized notebooks have cleared outputs so old results are not incorrectly attached to newly split cells. The archive contains the exact uploaded files, with their saved outputs where present.

## Important limitations
- Notebook 01 supplied for this task is the earlier compact integration version. Its file discovery may need the previously discussed source overrides or duplicate-file correction if collision files are outside Data+ or duplicate shapefiles are present. This organization does not change its data discovery logic.
- Candidate negatives are provisional. Risk ranking is experimental; absolute accident probabilities are not independently validated.
- No new experiments or performance claims are made. The code was checked for Python syntax and AST equivalence to the original statements, not executed against local datasets.
- A few longer cells contain dependent loops that must execute together to preserve behavior.

## Code cell counts
| Notebook | Original | Organized | Longest original cell | Longest organized cell |
|---|---:|---:|---:|---:|
| 01_Data_Integration.ipynb | 10 | 26 | 52 | 59 |
| 02_Integration_Validation.ipynb | 7 | 20 | 54 | 61 |
| 03_Experimental_Accident_Modeling.ipynb | 7 | 15 | 25 | 27 |
| 04_Large_Scale_Experimental_Modeling.ipynb | 7 | 21 | 66 | 111 |
| 05_Advanced_Model_Optimization.ipynb | 8 | 25 | 222 | 61 |
