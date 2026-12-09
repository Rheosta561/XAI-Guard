with open('scripts/generate_lime_notebook.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace the replacement character (U+FFFD) with a hyphen
content = content.replace('\ufffd', '-')

with open('scripts/generate_lime_notebook.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Replacement done.")
