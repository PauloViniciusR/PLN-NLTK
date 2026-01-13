# ===============================
# 1. IMPORTS
# ===============================
import pandas as pd
import re
import nltk
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag


# ===============================
# 2. DOWNLOAD DOS RECURSOS NLTK
# ===============================
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')  # <<< ESSENCIAL


# ===============================
# 3. DADOS (EXEMPLO)
# ===============================
tweets = [
    {"text": "I love studying Natural Language Processing! NLP is amazing and powerful."},
    {"text": "This is a short tweet."},
    {"text": "Machine learning and deep learning are transforming the world. Artificial intelligence is everywhere now, from healthcare to finance, and even education."},
    {"text": "NLTK provides tools for tokenization, tagging, parsing, and semantic reasoning."}
]

tdf = pd.DataFrame(tweets)


# ===============================
# 4. LIMPEZA DE TEXTO
# ===============================
clean_regex = r'((?:\@|https?\://)\S+)|(\b(?:(?:https?|ftp)://)?\w[\w-]*(?:\.[\w-]+)+\S*(?<![.,]))'

def clean_text(text):
    text = re.sub(clean_regex, '', text)
    text = text.replace('\n', ' ').replace('\t', ' ').replace('\r', ' ')
    return text.strip()

tdf['text'] = tdf['text'].apply(clean_text)


# ===============================
# 5. TOKENIZAÇÃO
# ===============================
tdf['word_tokens'] = tdf['text'].apply(word_tokenize)


# ===============================
# 6. STOPWORDS
# ===============================
stop_words = stopwords.words("english") + list(string.punctuation)

def remove_stopwords(words):
    return [w for w in words if w.lower() not in stop_words]

tdf['word_tokens'] = tdf['word_tokens'].apply(remove_stopwords)


# ===============================
# 7. POS TAGGING (AGORA FUNCIONA)
# ===============================
tdf['POS_Tag'] = tdf['word_tokens'].apply(
    lambda tokens: pos_tag(tokens, lang='eng')
)


# ===============================
# 8. CONTAGEM
# ===============================
tdf['number_of_words'] = tdf['word_tokens'].apply(len)


# ===============================
# 9. FILTRO
# ===============================
tdf_filtered = tdf[tdf['number_of_words'] > 10]


# ===============================
# 10. OUTPUT
# ===============================
print("\n===== DATAFRAME COMPLETO =====\n")
print(tdf)

print("\n===== TEXTOS LONGOS =====\n")
print(tdf_filtered)
