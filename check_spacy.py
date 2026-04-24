import spacy
import sys
print(f"spaCy version: {spacy.__version__}")
print("Available models:")
import subprocess
result = subprocess.run([sys.executable, "-m", "spacy", "info"], capture_output=True, text=True)
print(result.stdout)
print(result.stderr)