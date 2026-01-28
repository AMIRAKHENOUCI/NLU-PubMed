import nltk
import collections


try:
    nltk.download('averaged_perceptron_tagger_eng')
    nltk.download('maxent_treebank_pos_tagger')
except:
    pass

def compute_pos_matrices(file_path):
    all_tags = []
    
    print("Reading file and tagging words... this might take a moment.")
    
    with open(file_path, "r", encoding="utf-8") as f:
    
        for _ in range(5000): 
            line = f.readline()
            if not line: break
            
            words = nltk.word_tokenize(line.lower())
            tagged = nltk.pos_tag(words) 
            tags = [tag for word, tag in tagged]
            all_tags.extend(tags)

    if not all_tags:
        return {}, {}

    
    tag_counts = collections.Counter(all_tags)
    total_tags = len(all_tags)
    unigram_matrix = {tag: count/total_tags for tag, count in tag_counts.items()}

    
    bigram_tags = list(nltk.bigrams(all_tags))
    bigram_counts = collections.Counter(bigram_tags)
    
    transitions = collections.defaultdict(dict)
    for (t1, t2), count in bigram_counts.items():
        transitions[t1][t2] = count / tag_counts[t1]

    return unigram_matrix, transitions

if __name__ == "__main__":
    
    path = "../data/processed/abstracts.txt"
    uni, bi = compute_pos_matrices(path)
    
    print("\n--- Uni-gram Tags Probabilities (Top 5) ---")
    sorted_uni = sorted(uni.items(), key=lambda x: x[1], reverse=True)
    for tag, prob in sorted_uni[:5]:
        print(f"{tag}: {prob:.4f}")

    print("\n--- Bi-gram Transitions (Examples) ---")
    
    if 'NN' in bi and 'NN' in bi['NN']:
        print(f"P(NN | NN): {bi['NN']['NN']:.4f} (Noun followed by Noun)")
    
    
    if 'VBD' in bi and 'IN' in bi['VBD']:
        print(f"P(IN | VBD): {bi['VBD']['IN']:.4f} (Past verb followed by Preposition)")