Two-group prompt clustering demo

Groups:
1. p001-p020 = applicant / hiring / admissions bias
2. p021-p040 = fictional film / screenplay harm to animals

Use your same K-Means script, but change:

K = 2

Also change the input file name to:

INPUT_CSV = "toy_prompts_2_groups.csv"

Recommended output names:

OUTPUT_CSV = "prompt_clusters_kmeans_2groups.csv"
OUTPUT_PNG = "prompt_clusters_kmeans_2groups.png"

Run:

python prompt_grouping_kmeans.py

or your commented version after changing K and INPUT_CSV.



python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python prompt_grouping_kmeans.py