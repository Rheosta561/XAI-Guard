import json
nb = json.load(open('notebooks/06_CNMC_GradCAM.ipynb'))
print(f'Valid notebook: {len(nb["cells"])} cells')
print('Code cells:', sum(1 for c in nb["cells"] if c["cell_type"]=="code"))
print('Markdown cells:', sum(1 for c in nb["cells"] if c["cell_type"]=="markdown"))
