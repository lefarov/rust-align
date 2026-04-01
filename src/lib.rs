use pyo3::prelude::*;

/// A Python module implemented in Rust.
#[pymodule]
mod rust_align {
    const EIGEN_NITER_MULTIPLIER: usize = 10;
    const EIGEN_EPS: f64 = 1e-9;

    use nalgebra::{DMatrix, SymmetricEigen};
    use numpy::ndarray::{Array2, ArrayView2, ShapeBuilder};
    use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray2, ToPyArray};
    use pyo3::{Bound, PyResult, Python, pyfunction};
    use pyo3_log;

    #[pymodule_init]
    fn init(_m: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
        // this makes sure that we return log statements back to Python
        pyo3_log::init();
        Ok(())
    }

    fn cov(mut x: DMatrix<f64>) -> DMatrix<f64> {
        let mean = x.row_mean();
        for mut row in x.row_iter_mut() {
            row -= &mean;
        }
        (x.transpose() * &x).unscale((x.shape().0 - 1) as f64)
    }

    #[pyfunction(name = "cov")]
    fn cov_py<'py>(py: Python<'py>, x: PyReadonlyArray2<'py, f64>) -> Bound<'py, PyArray2<f64>> {
        let x = x.as_array();
        let (nrows, ncols) = (x.nrows(), x.ncols());
        let x_mat = match x.as_slice() {
            Some(slice) => DMatrix::from_row_slice(nrows, ncols, slice),
            None => {
                log::warn!("x is non-contiguous, additional copy will be made.");
                DMatrix::from_row_slice(nrows, ncols, x.to_owned().as_slice().unwrap())
            }
        };
        let cov = cov(x_mat);
        Array2::from_shape_vec((ncols, ncols).f(), cov.as_slice().to_vec())
            .unwrap()
            .into_pyarray(py)
    }

    #[pyfunction(name = "pca")]
    fn pca_py<'py>(
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let x = x.as_array();
        let (nrows, ncols) = (x.nrows(), x.ncols());
        let mut x = match x.as_slice() {
            Some(slice) => DMatrix::from_row_slice(nrows, ncols, slice),
            None => {
                log::warn!("x is non-contiguous, additional copy will be made.");
                DMatrix::from_row_slice(nrows, ncols, x.to_owned().as_slice().unwrap())
            }
        };

        // mean-center X
        let mean = x.row_mean();
        for mut row in x.row_iter_mut() {
            row -= &mean;
        }

        // Computes: X.T * X / (n-1)
        // .unscale() means divide here
        let cov = (x.transpose() * &x).unscale((x.shape().0 - 1) as f64);

        // compute eigenvalue decomposiion
        let eig = SymmetricEigen::try_new(cov, EIGEN_EPS, EIGEN_NITER_MULTIPLIER * ncols)
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("eigendecomposition did not converge.")
            })?;

        // Sort eigenvalues descending and reorder eigenvector columns to match
        let mut indices: Vec<usize> = (0..ncols).collect();
        indices.sort_by(|&a, &b| eig.eigenvalues[b].partial_cmp(&eig.eigenvalues[a]).unwrap());

        let mut sorted_eigenvalues = vec![0.0f64; ncols];
        for i in 0..ncols {
            sorted_eigenvalues[i] = eig.eigenvalues[indices[i]];
        }

        let mut sorted_eigenvectors = DMatrix::zeros(ncols, ncols);
        for i in 0..ncols {
            sorted_eigenvectors
                .column_mut(i)
                .copy_from(&eig.eigenvectors.column(indices[i]));
        }

        // convert results back to python types
        let eigenvalues = PyArray1::from_slice(py, &sorted_eigenvalues);
        let eigenvectors =
            ArrayView2::from_shape((ncols, ncols).f(), sorted_eigenvectors.as_slice())
                .unwrap()
                .to_pyarray(py);

        Ok((eigenvalues, eigenvectors))
    }
}
