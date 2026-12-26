"""
BloomCare - Public Educational Demo
-----------------------------------

A simplified educational demo of the BloomCare
Breast Cancer Detection using Machine Learning project.

This version uses preloaded sample data only and does not
accept user uploads, manual feature entry, or personal data.

Required files:
- breast_cancer_svm_pipeline.joblib
- feature_names.json

Run locally:
    python public_demo_app.py

Deployment:
    python public_demo_app.py
"""

from pathlib import Path
import os
import tempfile

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "breast_cancer_svm_pipeline.joblib"

FEATURE_NAMES = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean compactness", "mean concavity",
    "mean concave points", "mean symmetry", "mean fractal dimension",
    "radius error", "texture error", "perimeter error", "area error",
    "smoothness error", "compactness error", "concavity error",
    "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area",
    "worst smoothness", "worst compactness", "worst concavity",
    "worst concave points", "worst symmetry", "worst fractal dimension",
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model file not found. Place breast_cancer_svm_pipeline.joblib "
        "in the same folder as public_demo_app.py."
    )

model = joblib.load(MODEL_PATH)

if not hasattr(model, "predict_proba"):
    raise TypeError("The saved model must support predict_proba().")

# These are fixed examples from the public Wisconsin Diagnostic dataset.
# Visitors can select examples, but cannot type or upload their own data.
dataset = load_breast_cancer()
sample_indices = [0, 19, 100]
sample_names = [
    "Example 1 — Dataset sample",
    "Example 2 — Dataset sample",
    "Example 3 — Dataset sample",
]
sample_frames = {
    name: pd.DataFrame(
        [dataset.data[index]],
        columns=FEATURE_NAMES
    )
    for name, index in zip(sample_names, sample_indices)
}

def get_sample_csv_path(sample_name):
    """Create a downloadable CSV containing only the selected public example."""
    frame = sample_frames[sample_name]
    download_path = Path(tempfile.gettempdir()) / "bloomcare_public_demo_sample.csv"
    frame.to_csv(download_path, index=False)
    return str(download_path)

def run_sample_prediction(sample_name):
    """Run the saved model on one of the fixed, preloaded dataset examples."""
    frame = sample_frames[sample_name]

    prediction = int(model.predict(frame)[0])
    probabilities = model.predict_proba(frame)[0]
    classes = list(model.classes_)
    score = float(probabilities[classes.index(prediction)]) * 100

    # The notebook explicitly converted the target:
    # 0 = Benign, 1 = Malignant.
    predicted_label = "Malignant" if prediction == 1 else "Benign"

    result_md = f"""
### Demonstration output

**Model classification:** {predicted_label}

**Model score for the predicted class:** {score:.2f}%

**Encoded output:** {prediction}

> This is the output of the trained model for a fixed sample from the
> Wisconsin Diagnostic Breast Cancer dataset. The score is a model output,
> not a medically established probability and not a diagnosis.
"""
    feature_table = frame.T.reset_index()
    feature_table.columns = ["Model feature", "Sample value"]
    feature_table["Sample value"] = feature_table["Sample value"].map(
        lambda value: f"{value:.6f}"
    )

    return result_md, feature_table, get_sample_csv_path(sample_name)

CUSTOM_CSS = """
.gradio-container {
    max-width: 1100px !important;
    margin: auto !important;
}
#hero {
    text-align: center;
    padding: 28px 18px;
    border-radius: 18px;
    background: linear-gradient(135deg, #fff1f5, #f3e8ff);
    margin-bottom: 16px;
}
#hero h1 {
    color: #6d285f;
    margin-bottom: 8px;
}

#notice {
    background: var(--block-background-fill);
    color: var(--body-text-color);
    border: 1px solid var(--border-color-primary);
    border-left: 5px solid var(--color-accent);
    border-radius: 12px;
    padding: 20px 24px;
    margin: 20px 0;
    line-height: 1.7;
}

#notice h3 {
    color: var(--body-text-color);
    font-size: 19px;
    margin-top: 0;
    margin-bottom: 14px;
}

#notice p,
#notice li {
    color: var(--body-text-color);
    font-size: 15px;
    line-height: 1.8;
}

#notice ul {
    padding-left: 24px;
}

#notice li {
    margin-bottom: 8px;
}

#notice b {
    color: var(--body-text-color);
}

"""

with gr.Blocks(
    title="BloomCare | Public Educational Demo",
) as demo:

    gr.HTML(
        """
        <div id="hero">
            <h1>🌸 BloomCare</h1>
            <h3>Where Data Meets Care, and Innovation Meets Hope.</h3>
            <p>A sample-only machine learning demonstration</p>
        </div>
        """
    )

    gr.Markdown(
        """
        ## Explore the machine learning workflow

        BloomCare demonstrates how a trained Support Vector Machine (SVM)
        pipeline processes 30 numerical features from the Wisconsin
        Diagnostic Breast Cancer dataset and produces a classification output.

        **This public demo uses preloaded examples only.** You can select a
        sample, inspect its feature values, run the model, and download that
        sample's CSV for learning. There is no facility to upload files or
        enter personal data.
        """
    )

    with gr.Group():
        sample_choice = gr.Dropdown(
            choices=sample_names,
            value=sample_names[0],
            label="Choose a preloaded dataset example",
            interactive=True,
        )
        run_button = gr.Button(
            "Run demonstration prediction",
            variant="primary",
        )

    with gr.Group():
        result_output = gr.Markdown(
            "Choose a sample and select **Run demonstration prediction**."
        )
        feature_output = gr.Dataframe(
            headers=["Model feature", "Sample value"],
            label="Feature values used for this sample",
            interactive=False,
            wrap=True,
        )
        csv_download = gr.File(
            label="Download this preloaded sample CSV",
            interactive=False,
        )

    run_button.click(
        fn=run_sample_prediction,
        inputs=sample_choice,
        outputs=[result_output, feature_output, csv_download],
    )

    gr.Markdown(
        """
        ## About the model

        - **Model:** Support Vector Machine (SVM) pipeline
        - **Input:** 30 numerical features describing cell-nucleus characteristics
        - **Dataset:** Wisconsin Diagnostic Breast Cancer dataset
        - **Target encoding used in this project:** 0 = Benign; 1 = Malignant

        The application demonstrates a machine learning workflow; it does not
        establish clinical validity or provide medical advice.
        """
    )

    gr.HTML(
        """
        <div id="notice">
            <h3>⚠️ Important educational and medical disclaimer</h3>
            <p><b>BloomCare is an educational machine learning project developed
            for academic and awareness purposes only.</b></p>
            <ul>
                <li>It is not a medical device and is not intended for diagnosis,
                screening, treatment decisions, or clinical use.</li>
                <li>Predictions are model outputs for preloaded public dataset
                examples. They are not confirmed medical results.</li>
                <li>Please do not submit personal medical records or confidential
                health information. This public demonstration does not need
                personal data.</li>
                <li>If you have a health concern, consult a qualified healthcare
                professional.</li>
            </ul>
        </div>
        """
    )

    gr.Markdown(
        """
        **Dataset acknowledgement:** Wisconsin Diagnostic Breast Cancer dataset,
        originally created by W. H. Wolberg, W. N. Street and O. L. Mangasarian
        and made available through the UCI Machine Learning Repository.

        *BloomCare — An academic machine learning demonstration.*
        """
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7861))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        theme=gr.themes.Soft(
            primary_hue="pink",
            secondary_hue="purple"
        ),
        css=CUSTOM_CSS
    )
