# NeuroFlow

A hackathon prototype that looks for changes in daily routine in **made-up** smart home data, as a possible sign of a change in mental health. It is not a medical tool.

<p align="center"><img src="docs/img/dashboard.webp" width="760" alt="Streamlit dashboard with a motion sensor chart, an error timeline below the threshold and zero anomalies detected"></p>
<sub>A real run on generated data. The dashboard reports 0 anomalies on the unusual week, see Limits.</sub>

## How it works

- [`data_generator.py`](data_generator.py) makes one normal and one "low activity" week of hourly sensor readings.
- [`model.py`](model.py) is an LSTM autoencoder: a small network that learns to copy normal days, so a large copying error marks something unusual.
- [`train_and_detect.py`](train_and_detect.py) trains it and sets the threshold.
- [`neuroflow_app.py`](neuroflow_app.py) is the Streamlit dashboard.

## Run it

Tested with Python 3.12. TensorFlow 2.22.1 failed to import with the newest NumPy, so pin it:

```bash
pip install -r requirements.txt "numpy<2.1"
python train_and_detect.py
streamlit run neuroflow_app.py
```

## Limits

- One training run gave precision 0.87 and recall 0.36 on the generated weeks. The "normal" week is the training data.
- The dashboard rescales the unusual week on its own range, which hides the difference: 0 of 146 windows flagged.
- Federated learning is not in the code any more, so `test_neuroflow.py` passes 3 of 5.
- The live monitor uses random numbers and a fixed rule, not the model.
- The privacy page's switches do nothing, and its encryption and HIPAA, GDPR and CCPA statements are not backed by any code.

[MIT licence](LICENSE)
