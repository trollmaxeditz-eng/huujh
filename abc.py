import spacy 
from nltk import ngrams 
#.
nlp=spacy.load("en_core_web_sm")
sentence=""" life is like ridining, bicycle."""
doc=nlp(sentence)
unigrams=ngrams(doc,1)
print(list(unigrams))
bigrams=ngrams(doc,2)
print("\n \n biggrams\n",list(bigrams))
trigrams=ngrams(doc,3)
print("\n \n triggrams\n",list(trigrams))