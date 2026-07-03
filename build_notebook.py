from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
nb.cells = [
    nbf.v4.new_markdown_cell("# Mall Customer Segmentation\n\n**Objective:** discover interpretable customer groups and connect each group to a defensible marketing strategy."),
    nbf.v4.new_markdown_cell("## Data and modeling choices\n\nThe canonical 200-row dataset contains ID, gender, age, annual income, and spending score. ID is excluded. Gender is used for profiling—not converted into an arbitrary clustering distance."),
    nbf.v4.new_code_cell("from pathlib import Path\nimport sys, pandas as pd\nfrom IPython.display import Image, display\nROOT=Path.cwd(); sys.path.insert(0,str(ROOT))\nfrom run_analysis import load_data, main"),
    nbf.v4.new_markdown_cell("## Audit and EDA"),
    nbf.v4.new_code_cell("data=load_data(); display(data.head()); display(data.describe(include='all').T)"),
    nbf.v4.new_markdown_cell("## K-Means, model selection, and PCA\n\nFeatures are standardized. Candidate k values 2–10 are compared by inertia and silhouette score; PCA is visualization only."),
    nbf.v4.new_code_cell("metrics, profiles=main(); display(profiles)"),
    nbf.v4.new_code_cell("display(Image(filename=str(ROOT/'outputs/figures/k_selection.png'))); display(Image(filename=str(ROOT/'outputs/figures/pca_clusters.png')))"),
    nbf.v4.new_markdown_cell("## Conclusion\n\nThe objective rule selects six segments (silhouette ≈ 0.427). Profiles distinguish VIP, premium-conversion, value-loyalty, growth-nurture, convenience, and re-engagement audiences. These labels describe this small teaching sample and should be validated with campaign experiments before operational use."),
]
nbf.write(nb, ROOT/'02_customer_segmentation.ipynb')
