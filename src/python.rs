// src/python.rs
use crate::{DynaPruneEngine, PruneConfig, VertexGroup};
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyclass(name = "VertexGroup", get_all, set_all, from_py_object)]
#[derive(Clone)]
pub struct PyVertexGroup {
    pub name: String,
    pub indices: Vec<usize>,
    pub weight: f32,
    pub threshold_override: Option<f32>,
}

#[pymethods]
impl PyVertexGroup {
    #[new]
    #[pyo3(signature = (name, indices, weight=1.0, threshold_override=None))]
    fn new(
        name: String,
        indices: Vec<usize>,
        weight: f32,
        threshold_override: Option<f32>,
    ) -> Self {
        Self {
            name,
            indices,
            weight,
            threshold_override,
        }
    }
}

#[pyclass(name = "PruneDecision", get_all, skip_from_py_object)]
#[derive(Clone)]
pub struct PyPruneDecision {
    pub keep: bool,
    pub global_score: f32,
    pub group_scores: Vec<f32>,
    pub triggered_by_group: Option<usize>,
}

#[pyclass(name = "DynaPrune")]
pub struct PyDynaPrune {
    inner: DynaPruneEngine,
}

#[pymethods]
impl PyDynaPrune {
    #[new]
    #[pyo3(signature = (
        num_vertices=75,
        channels=4,
        threshold=0.05,
        min_confidence=0.3,
        scale_anchor_pair=None,
        groups=None,
        max_consecutive_drops=15
    ))]
    fn new(
        num_vertices: usize,
        channels: usize,
        threshold: f32,
        min_confidence: f32,
        scale_anchor_pair: Option<(usize, usize)>,
        groups: Option<Vec<PyVertexGroup>>,
        max_consecutive_drops: usize,
    ) -> PyResult<Self> {
        let rust_groups = groups
            .unwrap_or_default()
            .into_iter()
            .map(|g| VertexGroup {
                name: g.name,
                indices: g.indices,
                weight: g.weight,
                threshold_override: g.threshold_override,
            })
            .collect();

        let engine = DynaPruneEngine::new(PruneConfig {
            num_vertices,
            channels,
            threshold,
            min_confidence,
            scale_anchor_pair,
            groups: rust_groups,
            max_consecutive_drops,
        })
        .map_err(PyValueError::new_err)?;

        Ok(Self { inner: engine })
    }

    /// Zero-copy evaluation of a C-contiguous (V, C) float32 NumPy array.
    fn evaluate(&mut self, landmarks: PyReadonlyArray2<'_, f32>) -> PyResult<PyPruneDecision> {
        let slice = landmarks
            .as_slice()
            .map_err(|_| PyValueError::new_err("Input array must be C-contiguous float32"))?;

        let decision = self.inner.evaluate(slice).map_err(PyValueError::new_err)?;

        Ok(PyPruneDecision {
            keep: decision.keep,
            global_score: decision.global_score,
            group_scores: decision.group_scores,
            triggered_by_group: decision.triggered_by_group,
        })
    }

    fn set_threshold(&mut self, threshold: f32) {
        self.inner.set_threshold(threshold);
    }

    #[getter]
    fn threshold(&self) -> f32 {
        self.inner.threshold()
    }

    fn drop_ratio(&self) -> f32 {
        self.inner.drop_ratio()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pymodule]
fn dynaprune(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyVertexGroup>()?;
    m.add_class::<PyPruneDecision>()?;
    m.add_class::<PyDynaPrune>()?;
    Ok(())
}
