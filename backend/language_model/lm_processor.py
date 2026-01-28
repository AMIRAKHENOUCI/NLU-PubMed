import collections
import nltk
from nltk.corpus import stopwords
import string



try:
   nltk.download('stopwords')
   nltk.download('punkt')
except:
   pass


def calculate_stats(file_path):
   all_words = []
   stop_words = set(stopwords.words('english'))
   punctuation = set(string.punctuation)


   with open(file_path, "r", encoding="utf-8") as f:
       for line in f:
           words = nltk.word_tokenize(line.lower())
           
           filtered_words = [w for w in words if w not in stop_words and w not in punctuation and len(w) > 2]
           all_words.extend(filtered_words)
  
   word_freq = collections.Counter(all_words)
   bigrams = list(nltk.bigrams(all_words))
   bigram_freq = collections.Counter(bigrams)
  
   return len(all_words), len(set(all_words)), word_freq.most_common(10), bigram_freq.most_common(10), word_freq, bigram_freq


def calculate_sentence_probability(sentence, word_freq, bigram_freq):
    stop_words = set(stopwords.words('english'))
    punctuation = set(string.punctuation)

    words = nltk.word_tokenize(sentence.lower())
    words = [w for w in words if w not in stop_words and w not in punctuation and len(w) > 2]

    if len(words) < 2:
        return 0.0

    prob = 1.0
    V = len(word_freq)

    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i+1]
        count_w1_w2 = bigram_freq.get((w1, w2), 0)
        count_w1 = word_freq.get(w1, 0)

        prob *= (count_w1_w2 + 1) / (count_w1 + V)

    return round(prob * (10**10), 6)
 

def number_of_possible_generations(vocab_size, sentence_length):
    
    return vocab_size ** sentence_length
