use pyo3::prelude::*;

/// A Python module implemented in Rust.
#[pymodule]
mod rust_align {
    const EIGEN_NITER_MULTIPLIER: usize = 10;
    const EIGEN_EPS: f64 = 1e-9;

    use nalgebra::{DMatrix, SymmetricEigen};
    use numpy::ndarray::{ArrayView2, ShapeBuilder};
    use numpy::{PyArray2, PyReadonlyArray2, ToPyArray};
    use pyo3::{Bound, PyResult, Python, pyfunction};
    use pyo3_log;

    #[pymodule_init]
    fn init(_m: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
        // this makes sure that we return log statements back to Python
        pyo3_log::init();
        Ok(())
    }

    #[pyfunction(name = "pca")]
    fn pca_py<'py>(
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        d: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        // .ias_array() gives you an ArrayView2 which is used for three things:
        //   1. .nrows() / .ncols() — dimensions
        //   2. .as_slice() — checks if memory is contiguous (returns None if not)
        //   3. .to_owned() — makes a contiguous copy in the fallback case
        let x = x.as_array();
        let (nrows, ncols) = (x.nrows(), x.ncols());
        let mut x = match x.as_slice() {
            Some(slice) => DMatrix::from_row_slice(nrows, ncols, slice),
            None => {
                log::warn!("x is non-contiguous, additional copy will be made.");
                DMatrix::from_row_slice(nrows, ncols, x.to_owned().as_slice().unwrap())
            }
        };

        // x - x.mean(axis=0)
        let mean = x.row_mean();
        for mut row in x.row_iter_mut() {
            row -= &mean;
        }

        // x.T * x / (n-1)
        let cov = (x.transpose() * &x).unscale((x.shape().0 - 1) as f64);

        // compute eigenvalue decomposiion
        let eig = SymmetricEigen::try_new(cov, EIGEN_EPS, EIGEN_NITER_MULTIPLIER * ncols)
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("eigendecomposition did not converge.")
            })?;

        // sort eigenvalues descending and reorder eigenvector columns to match
        let mut indices: Vec<usize> = (0..ncols).collect();
        indices.sort_by(|&a, &b| eig.eigenvalues[b].partial_cmp(&eig.eigenvalues[a]).unwrap());

        let mut sorted_eigenvectors = DMatrix::zeros(ncols, d);
        // this is not the most ideomatic way of doing it, but the easiest to understand for me :)
        for i in 0..d {
            sorted_eigenvectors
                .column_mut(i)
                .copy_from(&eig.eigenvectors.column(indices[i]));
        }

        // project x using sorted eigenvector matrix
        let x_proj = &x * sorted_eigenvectors.columns(0, d);

        // return projected x back to Python
        let x_proj = ArrayView2::from_shape((nrows, d).f(), x_proj.as_slice())
            .unwrap()
            .to_pyarray(py);

        Ok(x_proj)
    }
}
