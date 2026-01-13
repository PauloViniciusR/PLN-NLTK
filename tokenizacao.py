# ========================================
# 1. IMPORTS E DOWNLOADS NLTK
# ========================================

import nltk

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords, mac_morpho


# Downloads necessários (rodar uma vez)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('mac_morpho')


# ========================================
# 2. STOPWORDS EM PORTUGUÊS
# ========================================

stop_words = set(stopwords.words("portuguese"))


# ========================================
# 3. TOKENIZAÇÃO DE SENTENÇAS
# ========================================

def sentence_tokenization(text):
    """
    Divide um texto em sentenças
    """
    try:
        return sent_tokenize(text, language='portuguese')
    except Exception as e:
        print("Sent Tokenization Error:", e)
        return []


# ========================================
# 4. TOKENIZAÇÃO DE PALAVRAS
# ========================================

def word_tokenization(text):
    """
    Divide o texto em palavras removendo stopwords
    """
    try:
        return [
            token.lower()
            for token in word_tokenize(text, language='portuguese')
            if token.lower() not in stop_words and token.isalpha()
        ]
    except Exception as e:
        print("Word Tokenization Error:", e)
        return []


# ========================================
# 5. PREPARAÇÃO DO CORPUS MAC_MORPHO
# ========================================

def simplify_tag(tag):
    """
    Simplifica a etiqueta morfológica
    Ex: 'N+PROP' -> 'PROP'
    """
    if "+" in tag:
        return tag.split("+")[-1]
    return tag


# Sentenças etiquetadas
tsents = mac_morpho.tagged_sents()

# Normalização: lowercase + simplificação da tag
tsents = [
    [(word.lower(), simplify_tag(tag)) for word, tag in sent]
    for sent in tsents if sent
]

# Separação treino / teste
train = tsents[100:]
test = tsents[:100]


# ========================================
# 6. TREINAMENTO DOS TAGGERS (POS TAGGING)
# ========================================

# Tagger padrão (fallback)
tagger0 = nltk.DefaultTagger('n')

# Unigram Tagger
tagger1 = nltk.UnigramTagger(train, backoff=tagger0)

# Bigram Tagger (opcional, mais avançado)
tagger2 = nltk.BigramTagger(train, backoff=tagger1)


# ========================================
# 7. FUNÇÃO DE POS TAGGING
# ========================================

def word_pos_tag(word_tokens):
    """
    Recebe lista de tokens e retorna (palavra, classe gramatical)
    """
    return tagger1.tag(word_tokens)


# ========================================
# 8. TESTE DO SISTEMA
# ========================================

if __name__ == "__main__":

    texto = "O processamento de linguagem natural é muito interessante."

    print("\nTexto original:")
    print(texto)

    print("\nSentenças:")
    print(sentence_tokenization(texto))

    print("\nTokens:")
    tokens = word_tokenization(texto)
    print(tokens)

    print("\nPOS Tagging:")
    print(word_pos_tag(tokens))



