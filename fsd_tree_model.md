This markdown file contains documentation for `fsd_tree_model.ipynb`.

**How I built this page**

* wrote the following prompt
* went to the Gemini site using my browser and pasted the prompt. I used the default, free Gemini model. 
* when the respond appeared clicked on the `Copy response` button at the bottom of the page and pasted the contents into this markdown file

I was pleasantly surprised to see that everything had been copied as well formatted markdown.
And I was amazed when the notebook ran everything without any problems.

# Prompt

Please write python code for a Jupyter notebook which builds a shape classifier model which uses Fourier shape descriptors as features.
The model should be invariant to scale, translation. and rotation. Mirror images should belong to the same class.
Please include code to tune hyperparameters.
Please use Python functions instead of python classes.
Input data is in the form of WKT polygons.

# Response

Here is a complete, function-based Python workflow for a Jupyter notebook that extracts **scale-, translation-, rotation-, and mirror-invariant Fourier shape descriptors** from **WKT polygons** and tunes a classifier with cross-validation.

### How Invariance Works Here

Given polygon boundary points $(x_m, y_m)$ resampled uniformly along the perimeter into $N$ complex points $z_m = x_m + i y_m$:

1. **Translation invariance:** Subtract the polygon centroid $(\bar{x}, \bar{y})$ so $z_m$ is centered at the origin (and omit the $k=0$ frequency).
2. **Rotation invariance:** A rotation by angle $\phi$ multiplies $z_m$ by $e^{i\phi}$, multiplying Fourier coefficient $c_k$ by $e^{i\phi}$. Taking magnitudes $\vert{}c_k\vert{}$ discards the rotation angle.
3. **Mirror (reflection) invariance:** Reflecting a 2D shape swaps clockwise and counterclockwise winding and conjugates $z_m \mapsto \bar{z}_m$, which maps $c_k \mapsto \overline{c_{-k}}$. If you only take $\vert{}c_k\vert{}$ for positive $k$, a mirrored shape has $\vert{}c_{-k}\vert{}$ instead of $\vert{}c_k\vert{}$. Pairing symmetric frequencies via **$\vert{}c_k\vert{} + \vert{}c_{-k}\vert{}$** and **$\vert{}c_k\vert{} \cdot \vert{}c_{-k}\vert{}$** (or sorting $\{\vert{}c_k\vert{}, \vert{}c_{-k}\vert{}\}$ per harmonic) makes the feature vector strictly invariant to mirror reflections as well.
4. **Scale invariance:** Divide the descriptor vector by its Euclidean ($L_2$) norm (or by perimeter length before resampling) so scaling the polygon leaves the normalized feature vector unchanged.

---

### Notebook Code (Functions Only)

```python
# Cell 1: Imports
import numpy as np
import pandas as pd
from shapely import wkt
from shapely.affinity import affine_transform, rotate, scale, translate
from shapely.geometry import LineString, Polygon
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

```

```python
# Cell 2: WKT Parsing & Uniform Perimeter Resampling
def parse_wkt_exterior_coords(wkt_string: str) -> np.ndarray:
    """Extract exterior (x, y) coordinates from a WKT POLYGON string."""
    geom = wkt.loads(wkt_string)
    if not isinstance(geom, Polygon) or geom.is_empty:
        raise ValueError("Input WKT must be a non-empty POLYGON.")
    coords = np.asarray(geom.exterior.coords, dtype=np.float64)
    # Remove duplicate closing point if present
    if len(coords) > 1 and np.allclose(coords[0], coords[-1]):
        coords = coords[:-1]
    if len(coords) < 3:
        raise ValueError("Polygon must have at least 3 distinct vertices.")
    return coords


def resample_polygon_uniformly(coords: np.ndarray, num_points: int = 128) -> np.ndarray:
    """Resample closed polygon boundary into `num_points` evenly spaced by arc length."""
    closed = np.vstack([coords, coords[0]])
    line = LineString(closed)
    total_length = line.length
    if total_length == 0.0:
        raise ValueError("Polygon has zero perimeter.")
    distances = np.linspace(0.0, total_length, num_points, endpoint=False)
    resampled = np.array([line.interpolate(d).coords[0] for d in distances], dtype=np.float64)
    return resampled

```

```python
# Cell 3: Scale, Translation, Rotation, and Mirror-Invariant Fourier Descriptors
def compute_fourier_descriptors(
    wkt_string: str,
    num_points: int = 128,
    num_harmonics: int = 12,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Compute a feature vector invariant to translation, scale, rotation, and mirror reflection.

    Uses positive (+k) and negative (-k) Fourier coefficients of centered complex boundary points:
      - Translation invariance: centroid subtraction
      - Rotation invariance: magnitudes |c_k| and |c_{-k}|
      - Mirror invariance: symmetric combinations (|c_k| + |c_{-k}|) and |c_k| * |c_{-k}|
      - Scale invariance: L2 normalization of the descriptor vector
    """
    coords = parse_wkt_exterior_coords(wkt_string)
    pts = resample_polygon_uniformly(coords, num_points=num_points)

    # Translation invariance: center at centroid
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    z = centered[:, 0] + 1j * centered[:, 1]

    # Discrete Fourier Transform (unshifted index k in [0, num_points - 1])
    fft_vals = np.fft.fft(z)

    features = []
    for k in range(1, num_harmonics + 1):
        mag_pos = np.abs(fft_vals[k])
        mag_neg = np.abs(fft_vals[-k])
        # Mirror-invariant symmetric features for harmonic k
        features.append(mag_pos + mag_neg)
        features.append(mag_pos * mag_neg)

    vec = np.asarray(features, dtype=np.float64)

    # Scale invariance: normalize by L2 norm
    norm = np.linalg.norm(vec)
    if norm < eps:
        raise ValueError("Descriptor norm is near zero; polygon may be degenerate.")
    return vec / norm


def build_feature_matrix(
    df: pd.DataFrame,
    wkt_col: str = "wkt",
    label_col: str = "label",
    num_points: int = 128,
    num_harmonics: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract Fourier descriptor matrix X and target vector y from a DataFrame of WKT polygons."""
    feature_rows = [
        compute_fourier_descriptors(
            wkt_str,
            num_points=num_points,
            num_harmonics=num_harmonics,
        )
        for wkt_str in df[wkt_col]
    ]
    X = np.vstack(feature_rows)
    y = df[label_col].to_numpy()
    return X, y

```

```python
# Cell 4: Synthetic WKT Dataset Generator (For Immediate Testing)
def make_regular_polygon_wkt(sides: int, radius: float = 1.0, center: tuple[float, float] = (0.0, 0.0)) -> str:
    """Create a WKT string for a regular polygon with `sides` vertices."""
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    cx, cy = center
    pts = [(cx + radius * np.cos(a), cy + radius * np.sin(a)) for a in angles]
    return Polygon(pts).wkt


def make_star_polygon_wkt(points: int, outer_r: float = 1.0, inner_r: float = 0.45) -> str:
    """Create a WKT string for a star polygon."""
    coords = []
    for i in range(points * 2):
        angle = i * np.pi / points
        r = outer_r if i % 2 == 0 else inner_r
        coords.append((r * np.cos(angle), r * np.sin(angle)))
    return Polygon(coords).wkt


def perturb_polygon_wkt(
    wkt_string: str,
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.2, 5.0),
    shift_range: tuple[float, float] = (-50.0, 50.0),
    mirror_prob: float = 0.5,
) -> str:
    """Apply random scale, translation, rotation, and optional mirror reflection to a WKT polygon."""
    poly = wkt.loads(wkt_string)
    s = rng.uniform(*scale_range)
    angle = rng.uniform(0.0, 360.0)
    dx = rng.uniform(*shift_range)
    dy = rng.uniform(*shift_range)

    poly = scale(poly, xfact=s, yfact=s, origin="centroid")
    poly = rotate(poly, angle=angle, origin="centroid")
    if rng.random() < mirror_prob:
        # Mirror across vertical axis through centroid
        poly = affine_transform(poly, [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    poly = translate(poly, xoff=dx, yoff=dy)
    return poly.wkt


def create_sample_wkt_dataset(samples_per_class: int = 40, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic labeled dataset of WKT polygons across 4 shape classes."""
    rng = np.random.default_rng(seed)
    base_shapes = {
        "triangle": make_regular_polygon_wkt(3, radius=2.0),
        "square": make_regular_polygon_wkt(4, radius=2.0),
        "hexagon": make_regular_polygon_wkt(6, radius=2.0),
        "star_5": make_star_polygon_wkt(5, outer_r=2.5, inner_r=1.0),
    }

    rows = []
    for label, base_wkt in base_shapes.items():
        for _ in range(samples_per_class):
            aug_wkt = perturb_polygon_wkt(base_wkt, rng=rng)
            rows.append({"wkt": aug_wkt, "label": label})

    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)

```

```python
# Cell 5: Hyperparameter Tuning & Evaluation Functions
def tune_shape_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[GridSearchCV, pd.DataFrame]:
    """Tune SVM and Random Forest pipelines using stratified cross-validation."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    svc_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", random_state=random_state)),
    ])
    svc_grid = {
        "clf__C": [0.1, 1.0, 10.0, 100.0],
        "clf__gamma": ["scale", "auto", 0.01, 0.1],
    }

    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(random_state=random_state)),
    ])
    rf_grid = {
        "clf__n_estimators": [100, 200, 400],
        "clf__max_depth": [None, 10, 20],
        "clf__min_samples_split": [2, 5],
    }

    best_overall = None
    best_score = -np.inf
    summary_rows = []

    for model_name, estimator, param_grid in [
        ("SVC_RBF", svc_pipe, svc_grid),
        ("RandomForest", rf_pipe, rf_grid),
    ]:
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        summary_rows.append({
            "model": model_name,
            "best_cv_accuracy": search.best_score_,
            "best_params": search.best_params_,
        })
        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_overall = search

    results_df = pd.DataFrame(summary_rows).sort_values("best_cv_accuracy", ascending=False)
    return best_overall, results_df


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> None:
    """Print test accuracy, classification report, and confusion matrix."""
    preds = model.predict(X_test)
    print(f"Test Accuracy: {accuracy_score(y_test, preds):.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))


def verify_invariance(
    wkt_string: str,
    num_points: int = 128,
    num_harmonics: int = 12,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Check max feature difference under scaling, translation, rotation, and mirroring."""
    base_vec = compute_fourier_descriptors(wkt_string, num_points=num_points, num_harmonics=num_harmonics)
    poly = wkt.loads(wkt_string)

    variants = {
        "scaled": scale(poly, xfact=7.5, yfact=7.5, origin="centroid").wkt,
        "translated": translate(poly, xoff=123.4, yoff=-89.1).wkt,
        "rotated": rotate(poly, angle=137.0, origin="centroid").wkt,
        "mirrored": affine_transform(poly, [-1.0, 0.0, 0.0, 1.0, 25.0, -10.0]).wkt,
    }

    diffs = {}
    for name, var_wkt in variants.items():
        var_vec = compute_fourier_descriptors(var_wkt, num_points=num_points, num_harmonics=num_harmonics)
        diffs[name] = float(np.max(np.abs(base_vec - var_vec)))
    return diffs

```

```python
# Cell 6: End-to-End Execution
def run_notebook_pipeline() -> None:
    """Run data loading, invariance check, feature extraction, tuning, and test evaluation."""
    # Replace create_sample_wkt_dataset() with pd.read_csv("your_polygons.csv")
    df = create_sample_wkt_dataset(samples_per_class=50, seed=42)

    # Sanity-check invariance on a single WKT polygon
    invariance_diffs = verify_invariance(df.iloc[0]["wkt"])
    print("Max descriptor difference across transforms:", invariance_diffs)

    X, y = build_feature_matrix(df, wkt_col="wkt", label_col="label", num_points=128, num_harmonics=12)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    best_search, tuning_summary = tune_shape_classifier(X_train, y_train, cv_splits=5, random_state=42)
    print("\nHyperparameter Tuning Summary:")
    print(tuning_summary.to_string(index=False))
    print("\nBest Model:", best_search.best_estimator_)

    print("\n--- Held-Out Test Evaluation ---")
    evaluate_model(best_search.best_estimator_, X_test, y_test)


run_notebook_pipeline()

```

### Practical Notes for Real WKT Data

* **Non-convex or self-intersecting polygons:** `resample_polygon_uniformly` operates on `geom.exterior.coords`. If your WKT data has interior holes (`POLYGON ((outer), (hole))`) and hole geometry matters for classification, extract `geom.interiors` or convert to a binary mask/contour first.
* **Number of harmonics (`num_harmonics`):** Low harmonics ($k = 1\dots 6$) capture coarse global proportions; higher harmonics ($k = 7\dots 20$) capture sharper corners or finer boundary detail. Tune `num_harmonics` via cross-validation if shapes have subtle boundary differences.
