import sys
import nbclient
import nbformat

nb_path = sys.argv[1] if len(sys.argv) > 1 else "notebooks/06_CNMC_GradCAM.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

client = nbclient.NotebookClient(
    nb,
    timeout=600,
    startup_timeout=120,
    resources={"metadata": {"path": "."}},
)
client.execute()

# Save the executed notebook (with outputs).
with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Executed and saved: {nb_path}")
print(f"Total cells: {len(nb.cells)}")
for i, c in enumerate(nb.cells):
    if c.cell_type == "code":
        n_out = len(c.get("outputs", []))
        has_error = any(o.get("output_type") == "error" for o in c.get("outputs", []))
        status = "ERROR" if has_error else f"{n_out} outputs"
        print(f"  Code cell {i}: {status}")
