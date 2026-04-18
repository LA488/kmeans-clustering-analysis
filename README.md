# K-means Clustering Analysis

A professional implementation of the K-means clustering algorithm featuring advanced cluster selection metrics, modular components, and both Jupyter and CLI interfaces.

## Project Structure
- `kmeans_analysis.ipynb`: Comprehensive notebook with theory, metrics, and visualization.
- `main.py`: Command-line tool for quick clustering analysis.
- `clustering_utils.py`: Reusable utility functions for scaling, metrics, and plotting.
- `requirements.txt`: Project dependencies.

## Key Features
- **Feature Scaling**: Uses `StandardScaler` to ensure robust distance calculations.
- **Optimal K Detection**: Implements both the **Elbow Method** and **Silhouette Analysis**.
- **Metrics**: Calculates Silhouette and Calinski-Harabasz scores.
- **Modular Code**: Logic is decoupled from the notebook for easy integration into other projects.

## Installation

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Using Jupyter Notebook
Open `kmeans_analysis.ipynb` in your preferred editor (VS Code, JupyterLab, etc.) and run the cells sequentially to see the step-by-step analysis.

### Using the CLI
Run the analysis from your terminal:
```bash
python main.py --clusters 4 --samples 500 --plot
```

**Arguments:**
- `--clusters`: Number of clusters (k) to fit (default: 4).
- `--samples`: Total data points to generate (default: 300).
- `--std`: Cluster standard deviation (default: 0.6).
- `--plot`: Flag to display visualization plots.

## Example Output
```text
--- K-means Analysis Configuration ---
Samples: 500
Centers (expected): 4
Standard Deviation: 0.6
K-clusters to fit: 4
---------------------------------------

Final Silhouette Score for k=4: 0.7421
WCSS (Inertia): 124.50
```
