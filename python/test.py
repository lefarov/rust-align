import numpy as np
import rust_align

if __name__ == "__main__":
    x = np.random.rand(1000, 10)
    x = rust_align.pca(x, 5)
    print(f"X refuced dim: {x.shape[1]}")
