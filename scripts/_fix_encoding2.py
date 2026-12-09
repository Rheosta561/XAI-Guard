with open('scripts/generate_lime_notebook.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace all replacement characters with hyphen
content = content.replace('\ufffd', '-')

# Also fix any remaining R-2 patterns that might have R followed by something weird
# Replace "R-" with "R^2" where it was originally R²
content = content.replace('R-', 'R^2')

with open('scripts/generate_lime_notebook.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Encoding fix done. Remaining replacement chars:", content.count('\ufffd'))
