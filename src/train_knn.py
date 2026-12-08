
import json
import joblib
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from feature_extraction import ROOT, FEATURES, LABELS, WINDOW, extract


# Deployment model configuration
SELECTED_CONFIGURATION = "combined"
SELECTED_K = 3


def main():

    # Load training and validation datasets
    train = extract("train")
    val = extract("validation")

    candidates = []

    configurations = [
        ("combined", FEATURES),
        ("without_pitch", FEATURES[1:]),
        ("motor_only", FEATURES[1:5]),
        ("imu_only", [FEATURES[0]] + FEATURES[5:])
    ]

    print("\nEvaluating candidate KNN models...")
    print("-" * 50)

    # Train and evaluate candidate models
    for name, cols in configurations:

        for k in [1, 3, 5, 7, 9]:

            model = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(
                    n_neighbors=k,
                    algorithm="brute"
                )
            )

            model.fit(
                train[cols].to_numpy(),
                train.ClassID
            )

            predictions = model.predict(
                val[cols].to_numpy()
            )

            score = accuracy_score(
                val.ClassID,
                predictions
            )

            candidates.append(
                (score, k, name, cols, model)
            )

            print(
                f"{name:15s} | K={k} | "
                f"Accuracy={score:.2%}"
            )

    # Select combined model with K=3
    score, k, name, cols, model = next(
        candidate for candidate in candidates
        if candidate[2] == SELECTED_CONFIGURATION
        and candidate[1] == SELECTED_K
    )

    # Extract fitted normalization parameters
    scaler = model.steps[0][1]

    # Prepare model for onboard Pybricks deployment
    payload = dict(
        k=k,
        indices=[FEATURES.index(c) for c in cols],
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        points=scaler.transform(
            train[cols].to_numpy()
        ).tolist(),
        labels=train.ClassID.tolist(),
        window=WINDOW,
        names=LABELS
    )

    # Create model directory
    (ROOT / "models").mkdir(exist_ok=True)

    # Save trained scikit-learn model
    joblib.dump(
        dict(
            model=model,
            features=cols,
            k=k,
            configuration=name
        ),
        ROOT / "models" / "knn.joblib"
    )

    # Save portable model parameters
    (ROOT / "models" / "knn.json").write_text(
        json.dumps(payload)
    )

    # Load Pybricks deployment template
    template = (
        ROOT / "deployment" / "terrain_classifier.py"
    ).read_text()

    if "MODEL = None" not in template:
        raise RuntimeError(
            "MODEL placeholder missing from deployment template."
        )

    # Embed trained model into deployment program
    deployment_code = template.replace(
        "MODEL = None",
        "MODEL = " + repr(payload),
        1
    )

    # Remove LED output because hardware obstructs display
    deployment_code = deployment_code.replace(
        "print(MODEL['names'][cid]); hub.display.number(cid)",
        "print('Detected Terrain:', MODEL['names'][cid])"
    )

    # Generate updated deployment file
    (
        ROOT / "deployment" / "terrain_classifier_ready.py"
    ).write_text(deployment_code)

    # Display selected model information
    print("\n" + "=" * 50)
    print("MODEL TRAINING COMPLETE")
    print("=" * 50)

    print(f"Configuration:       {name}")
    print(f"K neighbors:         {k}")
    print(f"Number of features:  {len(cols)}")
    print(f"Training trials:     {len(train)}")
    print(f"Validation trials:   {len(val)}")
    print(f"Validation accuracy: {score:.2%}")

    print("\nSelected features:")

    for i, feature in enumerate(cols, start=1):
        print(f"{i}. {feature}")

    print("\nGenerated files:")
    print("models/knn.joblib")
    print("models/knn.json")
    print("deployment/terrain_classifier_ready.py")

    print("\nReady for Pybricks deployment.")


if __name__ == "__main__":
    main()
