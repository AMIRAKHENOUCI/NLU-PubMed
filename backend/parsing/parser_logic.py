import nltk
from nltk import CFG


def generate_parsing_tree(sentence):
   
   grammar = CFG.fromstring("""
S -> NP VP
S -> PP NP VP
S -> NP VP PP

VP -> V
VP -> V NP
VP -> V PP
VP -> AUX V
VP -> AUX V PP
VP -> V NP PP

NP -> DT NN
NP -> DT JJ NN
NP -> JJ NN
NP -> NN
NP -> NNS
NP -> DT NNS
NP -> NP PP
NP -> CD NN
NP -> CD NNS
NP -> NN NN

PP -> P NP

DT -> 'the' | 'a' | 'an' | 'these'
NN -> 'monographs' | 'chemicals' | 'cancer' | 'research' | 'carcinogens' | 'evidence' | 'data' | 'risk' | 'evaluation'
NNS -> 'studies' | 'processes'
JJ -> 'human' | 'international' | 'industrial'
V -> 'met' | 'published' | 'are' | 'evaluated' | 'considered'
AUX -> 'were' | 'are'
P -> 'of' | 'for' | 'in' | 'on' | 'from'
CD -> '18' | '54'
""")


  
   parser = nltk.ChartParser(grammar)
   
   words = [w.lower() for w in nltk.word_tokenize(sentence) if w.isalnum()]
  
   try:
       trees = list(parser.parse(words))
       return trees[0] if trees else None
   except Exception:
       return None


if __name__ == "__main__":
   test_sent = "the patient took the medication"
   tree = generate_parsing_tree(test_sent)
   if isinstance(tree, nltk.Tree):
       tree.pretty_print()
   else:
       print(tree)