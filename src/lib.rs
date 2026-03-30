use pyo3::prelude::*;

/// A Python module implemented in Rust.
#[pymodule]
mod rust_align {
    const EIGEN_NITER_MULTIPLIER: usize = 10;
    const EIGEN_EPS: f64 = 1e-9;

    use nalgebra::{DMatrix, SymmetricEigen};
    use numpy::ndarray::{Array1, Array2, ShapeBuilder};
    use numpy::{
        IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray0,
        PyReadonlyArray2, PyReadonlyArrayDyn,
    };
    use pyo3::{Bound, PyResult, Python, pyfunction};
    use pyo3_log;

    #[pymodule_init]
    fn init(m: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
        pyo3_log::init();
        Ok(())
    }

    /// Formats the sum of two numbers as string.
    #[pyfunction]
    fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
        Ok((a + b).to_string())
    }

    // example using immutable borrows producing a new array
    #[pyfunction(name = "axpy")]
    fn axpy_py<'py>(
        py: Python<'py>,
        a: f64,
        x: PyReadonlyArrayDyn<'py, f64>,
        y: PyReadonlyArrayDyn<'py, f64>,
    ) -> Bound<'py, PyArrayDyn<f64>> {
        let x = x.as_array();
        let y = y.as_array();
        let z = a * &x + &y;
        z.into_pyarray(py)
    }

    #[pyfunction(name = "mult")]
    fn mult_py<'py>(a: f64, x: &Bound<'py, PyArrayDyn<f64>>) {
        let mut x = unsafe { x.as_array_mut() };
        x *= a;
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

    #[pyfunction(name = "coveigen")]
    fn coveigen_py<'py>(
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let x = x.as_array();
        let (nrows, ncols) = (x.nrows(), x.ncols());
        let x_mat = match x.as_slice() {
            Some(slice) => DMatrix::from_row_slice(nrows, ncols, slice),
            None => {
                log::warn!("x is non-contiguous, additional copy will be made.");
                DMatrix::from_row_slice(nrows, ncols, x.to_owned().as_slice().unwrap())
            }
        };

        // compute cov
        let cov = cov(x_mat);

        // compute eigenvalue decomposiion
        let eig = SymmetricEigen::try_new(cov, EIGEN_EPS, EIGEN_NITER_MULTIPLIER * ncols)
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err("eigendecomposition did not converge")
            })?;
        let eigenvalues = Array1::from_vec(eig.eigenvalues.as_slice().to_vec());
        let eigenvectors =
            Array2::from_shape_vec((ncols, ncols).f(), eig.eigenvectors.as_slice().to_vec())
                .unwrap();

        Ok((eigenvalues.into_pyarray(py), eigenvectors.into_pyarray(py)))
    }
}
