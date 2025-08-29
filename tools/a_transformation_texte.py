import re # pour supprimer les mots avec regular expressions
import string # pour récupérer les ponctuations
import unicodedata # pour transformer le texte en minuscule
from collections import Counter # pour avoir un compteur par mot
from scipy.sparse import coo_matrix # pour avoir la matrice de compteurs de mots
from wordcloud import WordCloud
from functools import partial # pour partiellement passer en argument

# Stop words
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer # Différence ?
from nltk.util import ngrams 
import nltk

# Stemming
from nltk.stem import PorterStemmer # Différence ?
from nltk.stem.snowball import FrenchStemmer
from nltk.tokenize import word_tokenize
from functools import reduce

# Vectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import TfidfTransformer

# Les modèles
import sklearn.naive_bayes as nb 
from sklearn import svm
from sklearn import linear_model as lin
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# Les analyses de modèles
from sklearn import metrics
from sklearn.model_selection import cross_val_score, train_test_split, KFold


def affiche_liste(liste) :
    """ 
    Permet un affichage de la liste complète
    """
    for el in liste :
        print(el)
        
stopwordsEn = set(stopwords.words("english"))
stopwordsFr = set(stopwords.words("french")+["les", "a", "cette", "cela", "celle", "celles", "ceux", "cet", "cette", "ce", "ça", "y", "en", "là", "ici", "là-bas", "là-haut", "là-dessus", "là-dessous", "là-dedans", "là-devant", "là-derrière", "là-bas", "là-haut", "être"])

print(stopwordsEn)
print(stopwordsFr)

def delete_stopwords(text, stopwords_list):
    """
    Permet de supprimer les mots vides du texte
    """
    for stopword in list(stopwords_list) :
        pattern = r'\b{}\b'.format(re.escape(stopword))
        text = re.sub(pattern, '', text)
    return text
        
def stemming(text, stemmer=PorterStemmer()):
    """
    Permet de transformer le texte de base en texte dans lesquels
    les mots sont lemmatizés
    """
    words = text.split()
    stemmed_sentence = reduce(lambda x, y: x + " " + stemmer.stem(y), words, "")
    return stemmed_sentence   

def preprocess_punc(text):
    """
    Transforms text to remove unwanted bits.
    """
    punc = string.punctuation + '\n\r\t'
    reg = "\b[^\W]\b" #matches word with characters
    return text.translate(str.maketrans(punc, ' ' * len(punc))) # remove every punctuation

regex_dict_FR = {
    "heure" : [r'\b\d{1,2}(:|h)\d{2}\b', '<heure>'],
    "annee" : [r'\b(1|2)\d{3}\b', '<annee>'],
    "stats" : [r'\b\d+\b', '<stats>'],
    "nb_ord" : [r'\b(\d+)èmes?\b', '<ord>'],
    "nb_ord_s" : [r'\b(\d+)e\b', '<ord>'], 
    "nb_ord_1" : [r'\b1(er|ère)\b', '<ord>'], 
    "maj" : [r'\b[A-Z]+\b', '<maj>'],
    "route" : [r'\bA\d+\b', '<route>']
}

regex_dict_EN = {
    "time" : [r'\b\d{1,2}(:|h)\d{2}\b', '<time>'],
    "unit" : [r'\b\d+[a-zA-Z]+\b', '<unit>'],
    "year" : [r'\b(1|2)\d{3}\b', '<year>'],
    "stats" : [r'\b\d+\b', '<stats>'],
    "maj" : [r'\b[A-Z]+\b', '<maj>'],
    "spam" : [r'\b\w*(\w)\1{3,}\w*\b', '<spam>']
}

def preprocess_marqueurs(text, regex_dict):
    """
    Transforms text from every regex_dict's transformation
    """
    for r in regex_dict :
        pattern = re.compile(regex_dict[r][0])
        text = pattern.sub(regex_dict[r][1], text)
    return text

def preprocess_lower(text):
    """
    Transforms text to remove unwanted bits.
    """
    punc = string.punctuation + '\n\r\t'
    reg = "\b[^\W]\b" #matches word with characters
    return text.translate(str.maketrans(punc, ' ' * len(punc))).lower() # remove every punctuation
import unicodedata

def remove_accents(text: str) -> str:
    normalized_text = unicodedata.normalize('NFD', text)
    text_without_accents = ''.join([char for char in normalized_text if not unicodedata.combining(char)])
    return text_without_accents



def preprocess_all(text, preprocess_list = []) :
    """ 
    Permet d'effectuer un pré-traitement sur tous les prétraitements
    de la liste preprocess_list
    """
    resultat = []
    for phrase in text:
        x = phrase
        for preprocess in preprocess_list:
            x = preprocess(x)
        resultat.append(x)
    return resultat






    
def vectorize_data(data, preprocess_list = []) :
    """
    Permet d'obtenir le nombre de features et X depuis les données.
    On peut également spécifier la liste des pré-traitements dans preprocess_list.
    """
    vectorizer = CountVectorizer(preprocessor = partial(preprocess_all, preprocess_list=preprocess_list), lowercase = False)
    X = vectorizer.fit_transform(data)
    features_names = vectorizer.get_feature_names_out()
    return vectorizer,features_names, X


def tokenize(text):
        trans_table = {ord(c): None for c in string.punctuation + string.digits}    
        stemmer = PorterStemmer()
        tokens = [word for word in nltk.word_tokenize(text.translate(trans_table)) if len(word) > 1] 
        stems = [stemmer.stem(item) for item in tokens]
        return stems