import matplotlib.pyplot as plt
from wordcloud import WordCloud



def gen_word_cloud_from_counter(counter) :
    """
    Permet de générer un word_cloud à partir d'un compteur
    """
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(counter)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.show()




