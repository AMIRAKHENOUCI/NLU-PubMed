import os
import sys



sys.path.append(os.path.dirname(os.path.abspath(__file__)))



from language_model.lm_processor import calculate_stats
from pos_tagging.pos_processor import compute_pos_matrices
from ner.ner_processor import compute_ner_matrices
from topic_modeling.topic_processor import get_top_topics
from parsing.parser_logic import generate_parsing_tree
from language_model.lm_processor import number_of_possible_generations

def executer_analyse_complete(chemin_fichier):
  
  
   if not os.path.exists(chemin_fichier):
       return {"erreur": "Le fichier de données est introuvable."}


   print("\n--- [START] Analyse NLU en cours... ---")
   total, unique, top_w, top_b, w_freq, b_freq = calculate_stats(chemin_fichier)
   uni_pos, bi_pos = compute_pos_matrices(chemin_fichier)
   uni_ner, bi_ner = compute_ner_matrices(chemin_fichier)
   topics = get_top_topics(chemin_fichier, mode='entire')
   avg_sentence_length = 5  
   possible_gen = number_of_possible_generations(
    vocab_size=unique,
    sentence_length=avg_sentence_length
    )

   
   resultats = {
       "stats_globale": {
           "total_mots": total,
           "mots_uniques": unique,
           "frequence_mots": top_w,
           "word_freq_raw": w_freq, 
           "bigram_freq_raw": b_freq 
       },
       "pos_matrices": {
           "unigram": uni_pos,
           "bigram": bi_pos
       },
       "ner_matrices": {
           "unigram": uni_ner,
           "bigram": bi_ner
       },
       "language_model": {
         "possible_generations": possible_gen
     },
       "topics_extraits": topics
       
   }
  
   return resultats


if __name__ == "__main__":
  
   data_path = "./data/processed/abstracts.txt"
   final_results = executer_analyse_complete(data_path)
  
   if "erreur" in final_results:
       print(f"Erreur: {final_results['erreur']}")
   else:
       print("\n Analyse terminée avec succès !")
       print(f"Principaux Sujets (Topics): {final_results['topics_extraits']}")
       print(f" Nombre total de mots traités: {final_results['stats_globale']['total_mots']}")