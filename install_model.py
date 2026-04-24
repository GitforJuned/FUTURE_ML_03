import subprocess
import sys

# Install the spaCy model
result = subprocess.run(
    [sys.executable, "-m", "pip", "install", 
     "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
     "--force-reinstall"],
    capture_output=True,
    text=True
)
print("STDOUT:", result.stdout)
print("STDERR:", result.stderr)
print("Return code:", result.returncode)

# Try to load it
import spacy
try:
    nlp = spacy.load('en_core_web_sm')
    print("SUCCESS: spaCy model loaded!")
except Exception as e:
    print(f"ERROR loading model: {e}")