# ========================================
# 1. IMPORTS
# ========================================

import pandas as pd
import nltk

from nltk.tokenize import word_tokenize
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer


# ========================================
# 2. DOWNLOADS NLTK (RODAR UMA VEZ)
# ========================================

nltk.download('punkt')
nltk.download('vader_lexicon')
nltk.download('stopwords')


# ========================================
# 3. DATAFRAME DE EXEMPLO
# ========================================

tdf = pd.DataFrame({
    'username': ['iris', 'iris', 'joao', 'maria', 'joao'],
    'text': [
        'I love studying Natural Language Processing',
        'This is amazing and exciting',
        'I hate waiting in traffic',
        'Today is a normal day',
        'This is terrible'
    ]
})


# ========================================
# 4. TOKENIZAÇÃO
# ========================================

tdf['word_tokens'] = tdf['text'].apply(lambda x: word_tokenize(x.lower()))
tdf['number_of_words'] = tdf['word_tokens'].apply(len)


# ========================================
# 5. ANÁLISE DE SENTIMENTOS (VADER)
# ========================================

sia = SentimentIntensityAnalyzer()

tdf['sentiment_polarity'] = tdf['word_tokens'].apply(
    lambda x: sia.polarity_scores(" ".join(x))['compound']
)


# ========================================
# 6. AGREGAÇÃO POR USUÁRIO
# ========================================

grouped_df = (
    tdf
    .groupby('username')
    .agg(
        number_of_words_count=('number_of_words', 'count'),
        sentiment_mean=('sentiment_polarity', 'mean'),
        sentiment_min=('sentiment_polarity', 'min'),
        sentiment_max=('sentiment_polarity', 'max')
    )
    .reset_index()
)

filtered_df = grouped_df.query("number_of_words_count > 1")


# ========================================
# 7. STOPWORDS
# ========================================

stop_words = stopwords.words('english')


# ========================================
# 8. TF-IDF
# ========================================

def tf_idfer(token_series):
    """
    Recebe uma Series de listas de tokens
    Retorna matriz TF-IDF e o modelo treinado
    """
    texts = [" ".join(tokens) for tokens in token_series]

    tfidf = TfidfVectorizer(
        tokenizer=word_tokenize,
        stop_words=stop_words
    )

    X = tfidf.fit_transform(texts)
    return X, tfidf


X_tfidf, tfidf_model = tf_idfer(tdf['word_tokens'])


# ========================================
# 9. RESULTADOS
# ========================================

print("DataFrame com sentimento:")
print(tdf, "\n")

print("Métricas por usuário:")
print(grouped_df, "\n")

print("Usuários com mais de um texto:")
print(filtered_df, "\n")

print("Vocabulário TF-IDF:")
print(tfidf_model.get_feature_names_out())

print("\nDimensão da matriz TF-IDF:")
print(X_tfidf.shape)
