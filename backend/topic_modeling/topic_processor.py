from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
import os

def get_top_topics(file_path, mode='entire', num_topics=3):
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if mode == '1_abstract':
        data = lines[:1]
    elif mode == '10_abstracts':
        data = lines[:10]
    else:
        data = lines[:1000]

    vectorizer = CountVectorizer(
        stop_words='english',
        max_df=0.95,
        min_df=2
    )

    X = vectorizer.fit_transform(data)

    lda = LatentDirichletAllocation(
        n_components=num_topics,
        random_state=42
    )
    lda.fit(X)

    words = vectorizer.get_feature_names_out()
    topics = []

    for topic in lda.components_:
        top_words = [words[i] for i in topic.argsort()[-5:]]
        topics.append(", ".join(top_words))

    return topics
