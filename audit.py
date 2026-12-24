from media15 import Path
import hashlib
import numpy as np

a = np.loadtxt("validation.csv", delimiter=",")
print(len(a), 10 * np.log10(255**2 / a[:, 2:6].mean(0)), (a[:, 4:6] < a[:, 2:4]).sum(0))
for file in ["detail14.pt", "validation.csv"]:
    print(file, hashlib.sha256(Path(file).read_bytes()).hexdigest())
