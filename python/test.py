import numpy as np
import rust_align


if __name__ == "__main__":
  a = np.ones(5)
  # rust_align.mult(2, a)
  rust_align.axpy(2, a, np.ones(4))
  print(a)