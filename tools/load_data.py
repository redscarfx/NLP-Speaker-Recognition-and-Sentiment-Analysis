import codecs
import re
import os.path

# Chargement des données:
def load_pres(fname = "dataset rital/AFDpresidentutf8/corpus.tache1.learn.utf8.txt"):
    alltxts = []
    alllabs = []
    s=codecs.open(fname, 'r','utf-8') # pour régler le codage
    while True:
        txt = s.readline()
        if(len(txt))<5:
            break
        #
        lab = re.sub(r"<[0-9]*:[0-9]*:(.)>.*","\\1",txt)
        txt = re.sub(r"<[0-9]*:[0-9]*:.>(.*)","\\1",txt)
        if lab.count('M') >0:
            alllabs.append(-1)
        else: 
            alllabs.append(1)
        alltxts.append(txt)
    return alltxts,alllabs

def load_movies(path2data="dataset rital/movies1000/"): # 1 classe par répertoire
    alltxts = [] # init vide
    labs = []
    cpt = 0
    for cl in os.listdir(path2data): # parcours des fichiers d'un répertoire
        for f in os.listdir(path2data+cl):
            txt = open(path2data+cl+'/'+f).read()
            alltxts.append(txt)
            labs.append(cpt)
        cpt+=1 # chg répertoire = cht classe
        
    return alltxts,labs

""""""""""""""""""""""""""""""""""""""""""""""""
# partie facultative

# Chargement des données:
def load_pres_test(fname="dataset rital/pres_test.txt"):
    alltxts = []
    s=codecs.open(fname, 'r','utf-8') # pour régler le codage
    while True:
        txt = s.readline()
        if(len(txt))<5:
            break
        txt = re.sub(r"<[0-9]*:[0-9]*> (.*)","\\1",txt).replace('\n', '')
        alltxts.append(txt)
    return alltxts


def load_movies_test(path2data="dataset rital/testSentiment.txt"):
    alltxts = [] # init vide
    with open(path2data, 'r', encoding='utf-8') as file : # parcours des fichiers d'un répertoire
        for line in file.readlines() :
            alltxts.append(line.replace('\n', ''))
    return alltxts


""""""""""""""""""""""""""""""""""""""""""""""""

import random

def shuffle_lists(txts, labels):
    combined = list(zip(txts, labels))
    random.shuffle(combined)
    return zip(*combined)