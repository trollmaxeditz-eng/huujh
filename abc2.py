import nltk
from nltk.tokenize import sent_tokenize
nltk.download('punkt_tab')
text="life is beautiful"
print(sent_tokenize(text))
#.
from nltk.tokenize import word_tokenize
print(word_tokenize(text))
#.
from nltk.corpus import stopwords
nltk.download('stopwords')
words=['life','is','beautiful']
stop_words=set(stopwords.words('english'))
filtered_words=[w for w in words if w.lower() not in stop_words]
print(filtered_words)
#.
from nltk.stem import PorterStemmer
ps=PorterStemmer()
stemmed_words=[ps.stem(w)for w in filtered_words]
print(stemmed_words)
#.
from nltk.stem import WordNetLemmatizer
lemmatizer=WordNetLemmatizer()
lemmatized_words=[lemmatizer.lemmatize(w)for w in filtered_words]
print(lemmatized_words)