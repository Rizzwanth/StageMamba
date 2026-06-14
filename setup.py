from setuptools import setup, find_packages

setup(
    name="stagemamba",
    version="1.0.0",
    description="StageMamba: Stage-Aware Multi-Level Feature Fusion with Mamba Blocks for Multi-Class Eye Disease Diagnosis",
    author="Panigrahi Srikanth, Harsh Agarwal",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "timm>=0.9.0",
        "einops>=0.6.0",
        "scikit-learn>=1.3.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "PyYAML>=6.0",
        "Pillow>=9.5.0",
    ],
)
