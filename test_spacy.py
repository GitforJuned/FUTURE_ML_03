import spacy
try:
    nlp = spacy.load('en_core_web_sm')
    print('spaCy model loaded successfully')
except:
    print('Downloading spaCy model...')
    import os
    os.system('python -m spacy download en_core_web_sm')
    nlp = spacy.load('en_core_web_sm')
    print('spaCy model loaded successfully')