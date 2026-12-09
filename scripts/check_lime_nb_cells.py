import json
nb = json.load(open('notebooks/07_CNMC_LIME.ipynb'))
for i, c in enumerate(nb['cells']):
    src = c['source']
    first_line = src[0].strip() if src else '(empty)'
    ct = c['cell_type']
    print('Cell %2d [%8s]: %s' % (i, ct, first_line[:80]))
