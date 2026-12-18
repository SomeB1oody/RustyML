//! Integration tests for shared machine learning infrastructure.
//!
//! Checks a KMeans save/load round trip.
//! Shared tables check unfitted models, empty or non-finite input, and missing files.

use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array};
use rustyml::error::{Error, IoError};
use rustyml::machine_learning::DistanceCalculationMetric as Metric;
use rustyml::machine_learning::linear_model::LeastSquaresSolver;
use rustyml::machine_learning::{
    Algorithm, DBSCAN, DecisionTree, EigenSolver, Gamma, Init, IsolationForest, KMeans, KNN,
    KernelPCA, KernelType, LDA, LinearRegression, LinearSVC, LogisticRegression, MeanShift, PCA,
    SVC, SVDSolver, TSNE, TSNEMethod, WeightingStrategy,
};

/// Builds 3 tight, well-separated blobs centered at (0,0), (100,0), and (50,100) for the
/// KMeans save/load round-trip.
///
/// # Returns
///
/// - `Array2<f64>` - 15x2 matrix of points, 5 per blob
fn three_blob_data_for_round_trip() -> Array2<f64> {
    Array2::from_shape_vec(
        (15, 2),
        vec![
            // blob A around (0,0)
            -0.05, 0.03, 0.04, -0.02, 0.01, 0.05, -0.03, -0.04, 0.02, 0.01,
            // blob B around (100,0)
            99.95, 0.03, 100.04, -0.02, 100.01, 0.05, 99.97, -0.04, 100.02, 0.01,
            // blob C around (50,100)
            49.95, 100.03, 50.04, 99.98, 50.01, 100.05, 49.97, 99.96, 50.02, 100.01,
        ],
    )
    .unwrap()
}

/// KMeans reload preserves all hyperparameters
#[test]
fn kmeans_save_load_preserves_hyperparameters() {
    let data = three_blob_data_for_round_trip();

    let mut km = KMeans::new(3, 200, 1e-5).unwrap().with_random_state(7);
    km.fit(&data).unwrap();

    let path = "/tmp/rustyml_ml_infra_kmeans_hyperparams.bin";
    km.save_to_path(path).unwrap();
    let loaded = KMeans::load_from_path(path).unwrap();

    assert_eq!(loaded.get_n_clusters(), km.get_n_clusters());
    assert_eq!(loaded.get_max_iterations(), km.get_max_iterations());
    assert_abs_diff_eq!(loaded.get_tolerance(), km.get_tolerance(), epsilon = 1e-15);
    assert_eq!(loaded.get_random_state(), km.get_random_state());

    let _ = std::fs::remove_file(path);
}

/// Holds 1 instance of each estimator that keeps a fitted state.
///
/// `TSNE` has no fitted state, so only `fit_calls` uses it.
struct Models {
    /// DBSCAN model for shared validation and method checks.
    dbscan: DBSCAN,
    /// DecisionTree model for shared validation and method checks.
    decision_tree: DecisionTree,
    /// IsolationForest model for shared validation and method checks.
    isolation_forest: IsolationForest,
    /// KernelPCA model for shared validation and method checks.
    kernel_pca: KernelPCA,
    /// KMeans model for shared validation and method checks.
    kmeans: KMeans,
    /// KNN<i32> model for shared validation and method checks.
    knn: KNN<i32>,
    /// LDA model for shared validation and method checks.
    lda: LDA,
    /// LinearRegression model for shared validation and method checks.
    linear_regression: LinearRegression,
    /// LinearSVC model for shared validation and method checks.
    linear_svc: LinearSVC,
    /// LogisticRegression model for shared validation and method checks.
    logistic_regression: LogisticRegression,
    /// MeanShift model for shared validation and method checks.
    mean_shift: MeanShift,
    /// PCA model for shared validation and method checks.
    pca: PCA,
    /// SVC model for shared validation and method checks.
    svc: SVC,
}

/// Builds a `TSNE` with exact optimization, PCA initialization, and a fixed seed.
fn new_tsne() -> TSNE {
    TSNE::new(2, 2.0, 200.0, 100)
        .unwrap()
        .with_random_state(42)
        .with_init(Init::PCA)
        .with_method(TSNEMethod::Exact)
        .unwrap()
}

impl Models {
    /// Builds every estimator with valid hyperparameters and no fitted state.
    fn unfitted() -> Self {
        Self {
            dbscan: DBSCAN::new(1.0, 2).unwrap(),
            decision_tree: DecisionTree::new(Algorithm::CART, true).unwrap(),
            isolation_forest: IsolationForest::new(10, 32).unwrap().with_random_state(42),
            kernel_pca: KernelPCA::new(
                KernelType::RBF {
                    gamma: Gamma::Value(0.5),
                },
                2,
            )
            .unwrap()
            .with_eigen_solver(EigenSolver::Dense),
            kmeans: KMeans::new(2, 100, 1e-4).unwrap().with_random_state(42),
            knn: KNN::<i32>::new(1)
                .unwrap()
                .with_weighting_strategy(WeightingStrategy::Uniform)
                .with_metric(Metric::Euclidean)
                .unwrap(),
            lda: LDA::new(1).unwrap(),
            linear_regression: LinearRegression::new(true)
                .with_solver(LeastSquaresSolver::GradientDescent {
                    learning_rate: 0.01,
                    max_iter: 100,
                    tol: 1e-6,
                })
                .unwrap(),
            linear_svc: LinearSVC::default(),
            logistic_regression: LogisticRegression::default(),
            mean_shift: MeanShift::new(2.0).unwrap(),
            pca: PCA::new(2).unwrap().with_svd_solver(SVDSolver::Full),
            svc: SVC::new(KernelType::Linear, 1.0, 1e-3, 100)
                .unwrap()
                .with_random_state(42),
        }
    }

    /// Builds every estimator and fits it on `two_class_data`.
    fn fitted() -> Self {
        let (x, y) = two_class_data();
        let mut models = Self::unfitted();
        for (model, fit) in fit_calls() {
            if model != "TSNE" {
                fit(&mut models, &x, &y).unwrap_or_else(|e| panic!("{model}::fit: {e:?}"));
            }
        }
        models
    }
}

/// Builds 2 separated classes of 3 samples each, with 2 features.
///
/// # Returns
///
/// - `(Array2<f64>, Array1<f64>)` - the 6x2 features and the labels 0.0 and 1.0
fn two_class_data() -> (Array2<f64>, Array1<f64>) {
    let x = array![
        [0.0, 0.0],
        [0.4, 0.1],
        [0.1, 0.5],
        [5.0, 5.0],
        [5.3, 5.1],
        [5.1, 5.4],
    ];
    let y = array![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    (x, y)
}

/// Calls a fit method on 1 estimator in `Models` with the features and the `f64` labels.
type FitCall = fn(&mut Models, &Array2<f64>, &Array1<f64>) -> Result<(), Error>;

/// Calls a method on 1 estimator in `Models` and returns the number of output rows.
type MethodCall = fn(&Models, &Array2<f64>) -> Result<usize, Error>;

/// Calls a method on 1 estimator in `Models` with the features of 1 sample.
type SampleCall = fn(&Models, &[f64]) -> Result<(), Error>;

/// Lists the fit method of each estimator, with the model name.
///
/// `KNN` and `LDA` take `i32` labels, so their calls convert the labels.
fn fit_calls() -> Vec<(&'static str, FitCall)> {
    vec![
        ("DBSCAN", |m, x, _| m.dbscan.fit(x).map(|_| ())),
        ("DecisionTree", |m, x, y| {
            m.decision_tree.fit(x, y).map(|_| ())
        }),
        ("IsolationForest", |m, x, _| {
            m.isolation_forest.fit(x).map(|_| ())
        }),
        ("KernelPCA", |m, x, _| m.kernel_pca.fit(x).map(|_| ())),
        ("KMeans", |m, x, _| m.kmeans.fit(x).map(|_| ())),
        ("KNN", |m, x, y| {
            m.knn.fit(x, &y.mapv(|v| v as i32)).map(|_| ())
        }),
        ("LDA", |m, x, y| {
            m.lda.fit(x, &y.mapv(|v| v as i32)).map(|_| ())
        }),
        ("LinearRegression", |m, x, y| {
            m.linear_regression.fit(x, y).map(|_| ())
        }),
        ("LinearSVC", |m, x, y| m.linear_svc.fit(x, y).map(|_| ())),
        ("LogisticRegression", |m, x, y| {
            m.logistic_regression.fit(x, y).map(|_| ())
        }),
        ("MeanShift", |m, x, _| m.mean_shift.fit(x).map(|_| ())),
        ("PCA", |m, x, _| m.pca.fit(x).map(|_| ())),
        ("SVC", |m, x, y| m.svc.fit(x, y).map(|_| ())),
        ("TSNE", |_, x, _| new_tsne().fit_transform(x).map(|_| ())),
    ]
}

/// Lists each method that takes a feature matrix after fit, with the model and method names.
fn matrix_method_calls() -> Vec<(&'static str, &'static str, MethodCall)> {
    vec![
        ("DBSCAN", "predict", |m, x| {
            m.dbscan.predict(x).map(|p| p.len())
        }),
        ("DecisionTree", "predict", |m, x| {
            m.decision_tree.predict(x).map(|p| p.len())
        }),
        ("DecisionTree", "predict_proba", |m, x| {
            m.decision_tree.predict_proba(x).map(|p| p.nrows())
        }),
        ("IsolationForest", "predict", |m, x| {
            m.isolation_forest.predict(x).map(|p| p.len())
        }),
        ("IsolationForest", "score_samples", |m, x| {
            m.isolation_forest.score_samples(x).map(|p| p.len())
        }),
        ("IsolationForest", "decision_function", |m, x| {
            m.isolation_forest.decision_function(x).map(|p| p.len())
        }),
        ("KernelPCA", "transform", |m, x| {
            m.kernel_pca.transform(x).map(|p| p.nrows())
        }),
        ("KMeans", "predict", |m, x| {
            m.kmeans.predict(x).map(|p| p.len())
        }),
        ("KNN", "predict", |m, x| m.knn.predict(x).map(|p| p.len())),
        ("KNN", "predict_parallel", |m, x| {
            m.knn.predict_parallel(x).map(|p| p.len())
        }),
        ("LDA", "predict", |m, x| m.lda.predict(x).map(|p| p.len())),
        ("LDA", "transform", |m, x| {
            m.lda.transform(x).map(|p| p.nrows())
        }),
        ("LDA", "decision_function", |m, x| {
            m.lda.decision_function(x).map(|p| p.nrows())
        }),
        ("LDA", "predict_proba", |m, x| {
            m.lda.predict_proba(x).map(|p| p.nrows())
        }),
        ("LinearRegression", "predict", |m, x| {
            m.linear_regression.predict(x).map(|p| p.len())
        }),
        ("LinearRegression", "score", |m, x| {
            m.linear_regression
                .score(x, &Array1::zeros(x.nrows()))
                .map(|_| 1)
        }),
        ("LinearSVC", "predict", |m, x| {
            m.linear_svc.predict(x).map(|p| p.len())
        }),
        ("LinearSVC", "decision_function", |m, x| {
            m.linear_svc.decision_function(x).map(|p| p.len())
        }),
        ("LogisticRegression", "predict", |m, x| {
            m.logistic_regression.predict(x).map(|p| p.len())
        }),
        ("LogisticRegression", "predict_proba", |m, x| {
            m.logistic_regression.predict_proba(x).map(|p| p.len())
        }),
        ("MeanShift", "predict", |m, x| {
            m.mean_shift.predict(x).map(|p| p.len())
        }),
        ("PCA", "transform", |m, x| {
            m.pca.transform(x).map(|p| p.nrows())
        }),
        ("PCA", "inverse_transform", |m, x| {
            m.pca.inverse_transform(x).map(|p| p.nrows())
        }),
        ("SVC", "predict", |m, x| m.svc.predict(x).map(|p| p.len())),
        ("SVC", "decision_function", |m, x| {
            m.svc.decision_function(x).map(|p| p.len())
        }),
    ]
}

/// Lists each method that takes the features of 1 sample, with the model and method names.
fn sample_method_calls() -> Vec<(&'static str, &'static str, SampleCall)> {
    vec![
        ("DecisionTree", "predict_one", |m, x| {
            m.decision_tree.predict_one(x).map(|_| ())
        }),
        ("DecisionTree", "predict_proba_one", |m, x| {
            m.decision_tree.predict_proba_one(x).map(|_| ())
        }),
        ("IsolationForest", "score_sample", |m, x| {
            m.isolation_forest.score_sample(x).map(|_| ())
        }),
    ]
}

/// Records the result of 1 call in a form that `assert_eq!` can compare.
#[derive(Debug, PartialEq)]
enum Outcome {
    /// The call succeeded with this number of output rows
    Rows(
        /// Number of output rows.
        usize,
    ),
    /// `Error::NotFitted` with this model name
    NotFitted(
        /// Name of the estimator that lacks fitted state.
        &'static str,
    ),
    /// `Error::EmptyInput`
    EmptyInput,
    /// `Error::NonFinite`
    NonFinite,
    /// A different error, kept as its debug text
    Other(
        /// Debug text for an error outside the shared cases.
        String,
    ),
}

impl From<Result<usize, Error>> for Outcome {
    fn from(result: Result<usize, Error>) -> Self {
        match result {
            Ok(rows) => Outcome::Rows(rows),
            Err(Error::NotFitted(model)) => Outcome::NotFitted(model),
            Err(Error::EmptyInput(_)) => Outcome::EmptyInput,
            Err(Error::NonFinite(_)) => Outcome::NonFinite,
            Err(other) => Outcome::Other(format!("{other:?}")),
        }
    }
}

/// Every method that needs a fitted model returns `NotFitted` with its own model name
/// before fit.
#[test]
fn methods_before_fit_return_not_fitted() {
    let models = Models::unfitted();
    let x = array![[1.0, 2.0]];
    let row = [1.0, 2.0];

    let mut calls: Vec<(&str, &str, Result<usize, Error>)> = matrix_method_calls()
        .into_iter()
        .map(|(model, method, call)| (model, method, call(&models, &x)))
        .collect();
    calls.extend(
        sample_method_calls()
            .into_iter()
            .map(|(model, method, call)| (model, method, call(&models, &row).map(|_| 1))),
    );
    calls.push((
        "DecisionTree",
        "generate_tree_structure",
        models.decision_tree.generate_tree_structure().map(|_| 1),
    ));

    for (model, method, result) in calls {
        assert_eq!(
            Outcome::from(result),
            Outcome::NotFitted(model),
            "{model}::{method} before fit"
        );
    }
}

/// Every fit method returns `EmptyInput` for a matrix with 0 rows.
#[test]
fn fit_on_empty_input_returns_empty_input() {
    let x: Array2<f64> = Array2::zeros((0, 2));
    let y: Array1<f64> = Array1::zeros(0);
    for (model, fit) in fit_calls() {
        let mut models = Models::unfitted();
        let result = fit(&mut models, &x, &y).map(|_| 0);
        assert_eq!(
            Outcome::from(result),
            Outcome::EmptyInput,
            "{model}::fit on a 0-row matrix"
        );
    }
}

/// Every fit method returns `NonFinite` when the features contain NaN, +inf, or -inf.
#[test]
fn fit_on_non_finite_input_returns_non_finite() {
    let (clean_x, y) = two_class_data();
    for sentinel in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x = clean_x.clone();
        x[[0, 1]] = sentinel;
        for (model, fit) in fit_calls() {
            let mut models = Models::unfitted();
            let result = fit(&mut models, &x, &y).map(|_| 0);
            assert_eq!(
                Outcome::from(result),
                Outcome::NonFinite,
                "{model}::fit with {sentinel:?} in the features"
            );
        }
    }
}

/// After fit, each method returns `EmptyInput` for a matrix with 0 rows.
#[test]
fn fitted_methods_on_empty_input_return_empty_input() {
    let models = Models::fitted();
    let x: Array2<f64> = Array2::zeros((0, 2));
    for (model, method, call) in matrix_method_calls() {
        assert_eq!(
            Outcome::from(call(&models, &x)),
            Outcome::EmptyInput,
            "{model}::{method} on a 0-row matrix"
        );
    }
}

/// After fit, each method returns `NonFinite` when the input contains NaN, +inf, or -inf.
#[test]
fn fitted_methods_on_non_finite_input_return_non_finite() {
    let models = Models::fitted();
    for sentinel in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let x = array![[sentinel, 1.0], [2.0, 3.0]];
        for (model, method, call) in matrix_method_calls() {
            assert_eq!(
                Outcome::from(call(&models, &x)),
                Outcome::NonFinite,
                "{model}::{method} with {sentinel:?} in the input"
            );
        }
    }
}

/// After fit, each single-sample method returns `NonFinite` when the sample contains NaN, +inf,
/// or -inf.
///
/// The test puts the value at each feature position. A tree routes the sample by 1 feature at
/// each node, so a check of 1 position alone could pass by chance.
#[test]
fn fitted_sample_methods_on_non_finite_input_return_non_finite() {
    let models = Models::fitted();
    for sentinel in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for position in 0..2 {
            let mut sample = [1.0, 2.0];
            sample[position] = sentinel;
            for (model, method, call) in sample_method_calls() {
                assert_eq!(
                    Outcome::from(call(&models, &sample).map(|_| 1)),
                    Outcome::NonFinite,
                    "{model}::{method} with {sentinel:?} at feature {position}"
                );
            }
        }
    }
}

/// `load_from_path` on a missing file returns `Error::Io` with the `NotFound` kind.
///
/// The `model_save_and_load_methods!` macro gives each estimator this method.
#[test]
fn load_from_nonexistent_path_returns_io_not_found() {
    type LoadCall = fn(&str) -> Result<(), Error>;
    let loads: [(&str, LoadCall); 13] = [
        ("DBSCAN", |p| DBSCAN::load_from_path(p).map(|_| ())),
        ("DecisionTree", |p| {
            DecisionTree::load_from_path(p).map(|_| ())
        }),
        ("IsolationForest", |p| {
            IsolationForest::load_from_path(p).map(|_| ())
        }),
        ("KernelPCA", |p| KernelPCA::load_from_path(p).map(|_| ())),
        ("KMeans", |p| KMeans::load_from_path(p).map(|_| ())),
        ("KNN", |p| KNN::<i32>::load_from_path(p).map(|_| ())),
        ("LDA", |p| LDA::load_from_path(p).map(|_| ())),
        ("LinearRegression", |p| {
            LinearRegression::load_from_path(p).map(|_| ())
        }),
        ("LinearSVC", |p| LinearSVC::load_from_path(p).map(|_| ())),
        ("LogisticRegression", |p| {
            LogisticRegression::load_from_path(p).map(|_| ())
        }),
        ("MeanShift", |p| MeanShift::load_from_path(p).map(|_| ())),
        ("PCA", |p| PCA::load_from_path(p).map(|_| ())),
        ("SVC", |p| SVC::load_from_path(p).map(|_| ())),
    ];
    let path = "/tmp/rustyml_ml_infra_no_such_file.bin";
    for (model, load) in loads {
        let result = load(path);
        assert!(
            matches!(
                &result,
                Err(Error::Io(IoError::Std(e))) if e.kind() == std::io::ErrorKind::NotFound
            ),
            "{model}::load_from_path on a missing file: got {result:?}"
        );
    }
}

/// Every supervised estimator accepts an owned feature matrix paired with a borrowed label
/// view, and the reverse pairing of storage types also compiles.
#[test]
fn supervised_fit_accepts_mixed_storage_for_x_and_y() {
    let x = array![
        [-3.0, -2.0],
        [-2.0, -3.0],
        [-2.0, -2.0],
        [2.0, 3.0],
        [3.0, 2.0],
        [2.0, 2.0],
    ];
    let y = array![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];

    // S1 = OwnedRepr (x), S2 = ViewRepr (y)
    LinearRegression::default()
        .fit(&x, &y.view())
        .expect("LinearRegression: owned x + view y");
    DecisionTree::new(Algorithm::CART, true)
        .unwrap()
        .fit(&x, &y.view())
        .expect("DecisionTree: owned x + view y");
    LinearSVC::default()
        .fit(&x, &y.view())
        .expect("LinearSVC: owned x + view y");
    SVC::new(KernelType::Linear, 1.0, 1e-3, 200)
        .unwrap()
        .with_random_state(42)
        .fit(&x, &y.view())
        .expect("SVC: owned x + view y");

    // S1 = ViewRepr (x), S2 = OwnedRepr (y)
    LinearRegression::default()
        .fit(&x.view(), &y)
        .expect("LinearRegression: view x + owned y");
    DecisionTree::new(Algorithm::CART, true)
        .unwrap()
        .fit(&x.view(), &y)
        .expect("DecisionTree: view x + owned y");
    LinearSVC::default()
        .fit(&x.view(), &y)
        .expect("LinearSVC: view x + owned y");
    SVC::new(KernelType::Linear, 1.0, 1e-3, 200)
        .unwrap()
        .with_random_state(42)
        .fit(&x.view(), &y)
        .expect("SVC: view x + owned y");
}

/// `LinearRegression::score` takes its targets independently of the feature matrix's storage
#[test]
fn linear_regression_score_accepts_mixed_storage() {
    let x = array![[1.0], [2.0], [3.0], [4.0]];
    let y = array![2.0, 4.0, 6.0, 8.0];

    let mut model = LinearRegression::default();
    model.fit(&x, &y).expect("fit should succeed");

    let r2 = model
        .score(&x, &y.view())
        .expect("score with a view target");
    assert!(r2.is_finite(), "R^2 should be finite, got {r2}");
}

/// `DecisionTree::predict` and `predict_proba` both accept any storage type that only
/// implements `Data<Elem = f64>`, with no `Send + Sync` bound.
#[test]
fn decision_tree_predict_accepts_plain_data_storage() {
    fn predict_via_plain_bound<S>(tree: &DecisionTree, x: &ndarray::ArrayBase<S, ndarray::Ix2>)
    where
        S: ndarray::Data<Elem = f64>,
    {
        let preds = tree.predict(x).expect("predict should succeed");
        assert_eq!(preds.len(), x.nrows());
    }

    let x = array![[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]];
    let y = array![0.0, 1.0, 0.0, 1.0];

    let mut tree = DecisionTree::new(Algorithm::CART, true).unwrap();
    tree.fit(&x, &y).expect("fit should succeed");

    // Callable from a context that only promises `Data<Elem = f64>`
    predict_via_plain_bound(&tree, &x);
}
