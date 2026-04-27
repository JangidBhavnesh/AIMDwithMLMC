from setuptools import setup, find_packages

setup(
    name="casesm",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.8",
    install_requires=["numpy", "scipy", "scikit-learn", "ase"],
    extras_require={
        "gnn":   ["torch", "torch_geometric", "schnetpack"],
        "qchem": ["pyscf"],
    },
)
