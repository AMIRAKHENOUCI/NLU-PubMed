import spacy
import collections
import os

nlp = spacy.load("en_core_web_sm")
def map_spacy_to_bio(ent_label):
    
    mapping = {
        "CHEMICAL": "CHEMICAL",
        "DISEASE": "DISEASE",
        "ORG": "ORGANIZATION",
        "DATE": "DATE",
        "PERSON": "PERSON"
    }
    return mapping.get(ent_label, "O")

def compute_ner_matrices(file_path, num_sentences=1000):
    all_ner_tags = []
    
    print(f"Processing {num_sentences} sentences for NER...")
    
    with open(file_path, "r", encoding="utf-8") as f:
        for i in range(num_sentences):
            line = f.readline()
            if not line: break
            
            doc = nlp(line)
            tokens = doc
            bio_tags = []

            for token in doc:
             tag = "O"
             for ent in doc.ents:
              bio_label = map_spacy_to_bio(ent.label_)
              if bio_label != "O":
                if token.i == ent.start:
                 tag = "B-" + bio_label
                elif ent.start < token.i < ent.end:
                  tag = "I-" + bio_label
             bio_tags.append(tag)


            all_ner_tags.extend(bio_tags)

    if not all_ner_tags:
        return {}, {}

    tag_counts = collections.Counter(all_ner_tags)
    total = len(all_ner_tags)
    unigram_matrix = {tag: count/total for tag, count in tag_counts.items()}
    bigram_tags = list(zip(all_ner_tags, all_ner_tags[1:]))
    bigram_counts = collections.Counter(bigram_tags)
    
    transitions = collections.defaultdict(dict)
    for (t1, t2), count in bigram_counts.items():
        transitions[t1][t2] = count / tag_counts[t1]

    return unigram_matrix, transitions

if __name__== "__main__":
    path = "../data/processed/abstracts.txt"
    
    if os.path.exists(path):
        uni, bi = compute_ner_matrices(path)
        
        print("\n--- NER Uni-gram Matrix (Top 5) ---")
        for tag, prob in sorted(uni.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"{tag}: {prob:.4f}")

        print("\n--- NER Bi-gram Transition Example ---")
        if 'DATE' in bi and 'ORG' in bi['DATE']:
            print(f"P(ORG | DATE): {bi['DATE']['ORG']:.4f}")
    else:
        print("File not found! Please check the path.")