import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import unicodedata
import re
import importlib
import subprocess
import sys

# ===============================
# 1. Listas de palavras-chave (motivos bons e ruins das avaliações)
# ===============================
motivos_ruins = {
    "atraso_entrega": ["demorou", "atrasou", "nao chegou", "entrega atrasada", "fora do prazo"],
    "produto_quebrado": ["quebrado", "danificado", "estragado", "defeituoso"],
    "produto_errado": ["produto errado", "pedido errado", "cor errada", "tamanho errado"],
    "mau_atendimento": ["atendimento ruim", "mal atendido", "sem resposta", "atendimento pessimo"],
    "preco_ruim": ["muito caro", "preco alto", "valor absurdo"],
    "produto_ruim": ["ruim", "péssimo", "horrível", "decepcionante", "lixo"],
    "quantidade_errada": ["faltando produto", "faltou item", "quantidade errada"],
    "prazo_nao_cumprido": ["prazo nao cumprido", "fora do prazo", "nao entregaram no prazo"],
    "produto_incompleto": ["incompleto", "peca faltando", "item faltando"],
    "demora_reembolso": ["reembolso atrasado", "demora no reembolso", "nao recebi o reembolso"],
}

motivos_bons = {
    "entrega_rapida": ["chegou antes", "entrega rápida", "antes do prazo"],
    "produto_bom": ["ótimo", "excelente", "bom", "maravilhoso", "recomendo"],
    "bom_atendimento": ["bom atendimento", "foram atenciosos", "educados", "atendimento perfeito"],
    "preco_bom": ["bom preço", "barato", "preço justo", "vale a pena"],
    "embalagem_boa": ["bem embalado", "embalagem boa", "veio protegido"],
    "facilidade_uso": ["fácil de usar", "funciona perfeitamente", "intuitivo"],
    "confianca_loja": ["confiável", "loja segura", "compra segura"],
    "prazo_cumprido": ["entregue no prazo", "entrega dentro do prazo", "prazo cumprido"],
}

# ===============================
# 2. Função para instalar pacotes faltantes
# ===============================
def instalar(pacote, nome_import=None): #função para instalar pacotes
    try:
        if nome_import:
            importlib.import_module(nome_import)
        else:
            importlib.import_module(pacote)
    except ImportError:
        print(f"📦 Instalando {pacote}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pacote])

# Pacotes necessários
pacotes = {"pandas": "pandas", "scikit-learn": "sklearn", "nltk": "nltk"}
for pacote, nome_import in pacotes.items(): #verifica e instala os pacotes
    instalar(pacote, nome_import)

# ===============================
# 3. Pré-processamento de dados
# ===============================
# Lê o dataset de reviews
reviews = pd.read_csv(r"database\olist_order_reviews_dataset.csv")

# Classifica a review em positiva, negativa ou neutra com base na nota
def review_rotulo(avaliacao):
    if avaliacao <= 2:
        return "negativa"
    elif avaliacao >= 4:
        return "positiva"
    else:
        return "neutra"
reviews["target"] = reviews["review_score"].apply(review_rotulo)

# Limpeza de texto: remove acentos, pontuação e deixa minúsculo
def processamento_texto(texto):
    if not isinstance(texto, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", texto)
    texto_sem_acento = "".join([c for c in nfkd if not unicodedata.combining(c)])
    texto_sem_pontuacao = re.sub(r"[^\w\s]", "", texto_sem_acento)
    return texto_sem_pontuacao.lower()

reviews["texto_limpo"] = reviews["review_comment_message"].apply(processamento_texto)

# ===============================
# 4. Classificação automática do sentimento (usando TF-IDF + Regressão Logística)
# ===============================
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Baixa stopwords se não tiver
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

stop_words = set(stopwords.words("portuguese"))

# Vetorização de texto (frequência de termos)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
x = vectorizer.fit_transform(reviews["texto_limpo"])
y = reviews["target"]

# Split treino/teste
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# Modelo de Regressão Logística
model = LogisticRegression(max_iter=5000)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

# Relatório do desempenho do modelo
print("\n=== Desempenho do Modelo ===")
print(classification_report(y_test, y_pred))

# ===============================
# 5. Extração de n-gramas mais comuns
# ===============================
def custom_analyzer(text): #função para extrair n-gramas
    tokens = text.lower().split()
    ngrams = []
    n = 4
    for i in range(len(tokens) - n + 1):
        ngram = tokens[i:i+n]
        if (ngram[0] not in stop_words and ngram[-1] not in stop_words):
            ngrams.append(" ".join(ngram))
    return ngrams

positivas = reviews[reviews["target"] == "positiva"]["texto_limpo"].tolist() #lista de reviews positivas
negativas = reviews[reviews["target"] == "negativa"]["texto_limpo"].tolist() #lista de reviews negativas

cv_pos = CountVectorizer(analyzer=custom_analyzer) #vetorizador para n-gramas
cv_neg = CountVectorizer(analyzer=custom_analyzer) #vetorizador para n-gramas

pos_counts = cv_pos.fit_transform(positivas) #matriz de contagem de n-gramas positivos
neg_counts = cv_neg.fit_transform(negativas) #matriz de contagem de n-gramas negativos

pos_top = sorted([(word, int(pos_counts.sum(axis=0)[0, idx])) for word, idx in cv_pos.vocabulary_.items()], #lista dos n-gramas mais comuns positivos
                 key=lambda x: x[1], reverse=True)[:5]
neg_top = sorted([(word, int(neg_counts.sum(axis=0)[0, idx])) for word, idx in cv_neg.vocabulary_.items()], #lista dos n-gramas mais comuns negativos
                 key=lambda x: x[1], reverse=True)[:5]

print("\n=== Top N-gramas Positivos ===")
print(pd.DataFrame(pos_top, columns=["N-grama", "Frequência"]))

print("\n=== Top N-gramas Negativos ===")
print(pd.DataFrame(neg_top, columns=["N-grama", "Frequência"]))

# ===============================
# 6. Identificação de motivos bons e ruins
# ===============================
def identificar_motivo(texto, motivos): #função para identificar o motivo
    texto = processamento_texto(texto).lower() #processa o texto
    if not texto.strip(): #verifica se o texto é vazio
        return ""
    for motivo, palavras in motivos.items(): #percorre o dicionário de motivos
        for palavra in palavras:
            palavra_proc = processamento_texto(palavra).lower() #processa a palavra
            if all(p in texto for p in palavra_proc.split()): #verifica se todas as palavras da frase estão no texto
                return motivo
    return "outro"

reviews["motivo_ruim"] = reviews.apply( #aplica a função para identificar o motivo
    lambda row: identificar_motivo(row["texto_limpo"], motivos_ruins) if row["target"] == "negativa" else "", axis=1
)
reviews["motivo_bom"] = reviews.apply( #aplica a função para identificar o motivo
    lambda row: identificar_motivo(row["texto_limpo"], motivos_bons) if row["target"] == "positiva" else "", axis=1
)

# ===============================
# 7. Estatísticas finais
# ===============================

pd.set_option("display.max_colwidth", None) # Mostra o texto completo das reviews

print("\n=== Exemplos de 'produto bom' ===")
print(reviews[(reviews["target"] == "positiva") & (reviews["motivo_bom"] == "produto_bom")]["review_comment_message"].head(5).to_string(index=False))

print("\n=== Exemplos de 'produto ruim' ===")
print(reviews[(reviews["target"] == "negativa") & (reviews["motivo_ruim"] == "produto_ruim")]["review_comment_message"].head(5).to_string(index=False))


# Identifica motivos (ignora strings vazias)
reviews["motivo_ruim"] = reviews.apply(
    lambda r: identificar_motivo(r["texto_limpo"], motivos_ruins) if r["target"] == "negativa" else None, axis=1 
)
reviews["motivo_bom"] = reviews.apply(
    lambda r: identificar_motivo(r["texto_limpo"], motivos_bons) if r["target"] == "positiva" else None, axis=1
)

# Conta só os que realmente tem valor (ignora None e "")
motivos_ruins_contagem = reviews["motivo_ruim"].dropna()
motivos_ruins_contagem = motivos_ruins_contagem[motivos_ruins_contagem != ""].value_counts().head(5)

motivos_bons_contagem = reviews["motivo_bom"].dropna()
motivos_bons_contagem = motivos_bons_contagem[motivos_bons_contagem != ""].value_counts().head(5)


print("\n=== Top 5 Motivos Positivos ===")
for motivo, qtd in reviews["motivo_bom"].value_counts().head(5).items():
    if motivo and qtd > 0:  # só mostra se motivo não for vazio
        print(f"- {motivo}: {qtd} comentários")

print("\n=== Top 5 Motivos Negativos ===")
for motivo, qtd in reviews["motivo_ruim"].value_counts().head(5).items():
    if motivo and qtd > 0:  # só mostra se motivo não for vazio
        print(f"- {motivo}: {qtd} comentários")
